#!/usr/bin/env python3

import rospy
import numpy as np
from tf.transformations import euler_from_quaternion
from sensor_msgs import point_cloud2 as pc2
from scan_buffer import ScanBuffer
from pose_manager_node import PoseManagerClass
from dead_reckoning_full_core import DeadReckoningFullCore
from icp_node import ICP

class SLAM(PoseManagerClass,ICP):
    def __init__(self, max_poses=11):
        self.max_poses = max_poses
        self.scan_buffer = ScanBuffer(max_scans=max_poses)
        self.dr_core = DeadReckoningFullCore()

        self.state_vector = None
        self.state_cov = None
        self.latest_pose = None
        self.latest_cov = None
        self.initialized = False

        self.state_size_log = []
        self.time_log = []

        self.registration_thresh =0.7
        

    def update_latest_pose(self, msg):
        self.latest_pose = msg.pose.pose
        cov = np.array(msg.pose.covariance).reshape(6, 6)
        self.latest_cov = cov[np.ix_([0, 1, 5], [0, 1, 5])]

        if not self.initialized:
            self.initialize_state()

    def initialize_state(self):
        x, y = self.latest_pose.position.x, self.latest_pose.position.y
        _, _, theta = euler_from_quaternion([
            self.latest_pose.orientation.x,
            self.latest_pose.orientation.y,
            self.latest_pose.orientation.z,
            self.latest_pose.orientation.w])
        self.state_vector = np.array([[x], [y], [theta]])
        self.state_cov = self.latest_cov.copy()
        self.initialized = True
 
    def augment_scan(self, msg): #Augument state vector, Save/trim scans
        scan_np = np.array([p[:3] for p in pc2.read_points(msg, field_names=["x", "y", "z"], skip_nans=True)])
        if len(scan_np) == 0:
            return False

        pose_vec, cov = self.get_current_pose_n_cov()
        self.scan_buffer.add(scan_np, pose_vec)
        self.augment_state(pose_vec, cov)

        self.state_size_log.append(self.state_vector.shape[0])
        self.time_log.append(rospy.Time.now().to_sec())

        rospy.loginfo(f"[State Tracker] Current State Size: {self.state_vector.shape[0]} x {self.state_vector.shape[1]}")

        x,y,theta = pose_vec.flatten() 
        self.trim_state_if_needed()
        rospy.loginfo(f"Augmented State Vector,xk.Shape:{np.shape(self.state_vector)}, Pk_Shape: {np.shape(self.state_cov)}")
        return len(self.scan_buffer.scans) > 1, [x, y, theta, cov]
    # def get_pose_vec(self):
    #     x = self.latest_pose.position.x
    #     y = self.latest_pose.position.y
    #     _, _, theta = euler_from_quaternion([
    #         self.latest_pose.orientation.x,
    #         self.latest_pose.orientation.y,
    #         self.latest_pose.orientation.z,
    #         self.latest_pose.orientation.w])
    #     return np.array([[x], [y], [theta]])

    def trim_state_if_needed(self):
        if len(self.scan_buffer.scans) > self.max_poses:
            self.scan_buffer.pop_oldest()
            self.state_vector = np.delete(self.state_vector, [3, 4, 5], axis=0)
            self.state_cov = np.delete(self.state_cov, [3, 4, 5], axis=0)
            self.state_cov = np.delete(self.state_cov, [3, 4, 5], axis=1)

    def get_scan_pair(self):
        curr_idx = len(self.scan_buffer.scans) - 1
        prev_idx = curr_idx - 1
        prev = self.scan_buffer.get(prev_idx)[0]
        curr = self.scan_buffer.get(curr_idx)[0]
        return prev, curr

    def process_icp_result(self, msg):
        curr_idx = len(self.scan_buffer.scans) - 1
        prev_idx = curr_idx - 1

        delta = np.array(msg.data[:3]).reshape(3, 1)
        Rk_vals = msg.data[3:]
        Rk = np.diag(Rk_vals)

        z_hat = self.relative_pose(
            self.scan_buffer.get(prev_idx)[1],
            self.scan_buffer.get(curr_idx)[1]
        )
        innovation = delta - z_hat

        H = self.compute_obs_jacobian(curr_idx, prev_idx)
        D, S = self.compute_mahalanobis_distance(innovation, H, Rk)

        if D > 5.991:
            rospy.loginfo("ICP rejected by Mahalanobis gating (D=%.3f)", D)
            return False, None

        self.apply_kalman_update(innovation, H, S)
        corrected_pose = self.state_vector[-3:, 0]
        return True, corrected_pose

    def predict(self, joint_state_msg, imu_yaw_msg=None):
        self.dr_core.process_joint_state(joint_state_msg)
        if imu_yaw_msg is not None:
            self.dr_core.process_imu_yaw(imu_yaw_msg)

        x, y, theta, P = self.dr_core.update_internal_state(mode='full')

        if not self.initialized:
            self.state_vector = np.array([[x], [y], [theta]])
            self.state_cov = P.copy()
            self.initialized = True
        else:
            self.state_vector[-3:, 0] = np.array([x, y, theta])
            self.state_cov[-3:, -3:] = P

        return np.array([[x], [y], [theta]]), P

    def update_with_imu(self, imu_yaw):
        if not self.initialized:
            rospy.logwarn("IMU update skipped: state not initialized")
            return False

        idx = self.get_latest_pose_index()
        theta_est = self.state_vector[3 * idx + 2, 0]

        z = np.array([[imu_yaw]])
        z_hat = np.array([[theta_est]])

        innovation = z - z_hat
        innovation[0, 0] = np.arctan2(np.sin(innovation[0, 0]), np.cos(innovation[0, 0]))

        H = np.zeros((1, self.state_vector.shape[0]))
        H[0, 3 * idx + 2] = 1.0
        R = np.array([[0.01]])

        D, S = self.compute_mahalanobis_distance(innovation, H, R)

        if D > 3.84:
            rospy.loginfo("IMU update rejected by Mahalanobis gating (D=%.3f)", D)
            return False

        self.apply_kalman_update(innovation, H, S)
        rospy.loginfo("IMU update accepted. Yaw corrected by %.4f rad", innovation[0, 0])
        return True

    def compute_obs_jacobian(self, i, j):
        n = int(self.state_vector.shape[0] / 3)
        H = np.zeros((3, 3 * n))
        H[:, 3 * j:3 * j + 3] = -np.eye(3)
        H[:, 3 * i:3 * i + 3] = np.eye(3)
        return H

    def relative_pose(self, p1, p2):
        dx = p2[0, 0] - p1[0, 0]
        dy = p2[1, 0] - p1[1, 0]
        dtheta = p2[2, 0] - p1[2, 0]
        return np.array([[dx], [dy], [dtheta]])

    def compute_mahalanobis_distance(self, innovation, H, R):
        S = H @ self.state_cov @ H.T + R
        D = innovation.T @ np.linalg.inv(S) @ innovation
        return D.item(), S

    def apply_kalman_update(self, innovation, H, S):
        K = self.state_cov @ H.T @ np.linalg.inv(S)
        self.state_vector += K @ innovation
        I = np.eye(self.state_cov.shape[0])
        self.state_cov = (I - K @ H) @ self.state_cov

    def get_latest_pose_index(self):
        return int(self.state_vector.shape[0] / 3) - 1
