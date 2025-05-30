#!/usr/bin/env python3

import rospy
import numpy as np
from tf.transformations import euler_from_quaternion
from sensor_msgs import point_cloud2 as pc2
from scan_buffer import ScanBuffer
from pose_manager_node import PoseManagerClass
from dead_reckoning_full_core import DeadReckoningFullCore
from icp_node import ICP

import tf2_ros
from geometry_msgs.msg import TransformStamped
from geometry_msgs.msg import PoseWithCovarianceStamped
from nav_msgs.msg import Odometry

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
        self.Rk = np.diag([0.05,0.05,1.0])
        self.Vk = np.eye(3)

        self.pose_pub = rospy.Publisher("/current_pose_cov", PoseWithCovarianceStamped, queue_size=1)
        self.tf_pub = tf2_ros.TransformBroadcaster()
        self.odom_pub = rospy.Publisher("/slam/pose_corrected", Odometry, queue_size=1)


    def update_latest_pose(self, msg):
        self.latest_pose = msg.pose.pose
        cov = np.array(msg.pose.covariance).reshape(6, 6)
        self.latest_cov = cov[np.ix_([0, 1, 5], [0, 1, 5])]

        # if not self.initialized:
        #     self.initialize_state()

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
 
    def augment_scan(self, scan_np): #Augument state vector, Save/trim scans
        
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

    def ObservationMatrix(self, xk_prev_scan, xk_curr_scan):
        """
        Constructs the observation vector, noise covariance, and Jacobians for scan update.
        """
        zk = self.ObservationEq(xk_prev_scan, xk_curr_scan)  # predicted measurement in local frame
         # idx_i = self.get_latest_pose_index() - 1  # previous scan index
        # idx_j = self.get_latest_pose_index()      # current scan index

        Hk = self.compute_obs_jacobian(xk_prev_scan, xk_curr_scan)  # ∂z/∂x

          # ∂z/∂v assumed identity

        return zk, Hk

    def ObservationEq(self, xk_prev_scan, xk_curr_scan):
        """
        Transforms global relative pose into robot's local frame.
        """
        rel_pose_global = self.relative_pose(xk_curr_scan,xk_prev_scan)  # ∆x, ∆y, ∆θ in global frame

        dx, dy, dtheta = rel_pose_global.flatten()
        theta = xk_curr_scan[2, 0]

        rot_T = np.array([
            [np.cos(theta), np.sin(theta)],
            [-np.sin(theta), np.cos(theta)]
        ])

        rel_pos = rot_T @ np.array([[dx], [dy]])
        rel_theta = np.arctan2(np.sin(dtheta), np.cos(dtheta))  # normalize angle

        return np.vstack((rel_pos, [[rel_theta]]))
    
    def scan_update(self, zp):
        if len(self.scan_buffer.scans) < 2:
            rospy.logwarn("Not enough scans in buffer for scan update.")
            return False, None

        curr_idx = len(self.scan_buffer.scans) - 1
        prev_idx = curr_idx - 1

        xk_prev_scan = self.scan_buffer.get(prev_idx)[1]  # previous pose
        xk_curr_scan = self.scan_buffer.get(curr_idx)[1]   # current pose

        delta = np.array(zp).reshape(3, 1)

        # Step 1: Observation model
        zk,H = self.ObservationMatrix(xk_prev_scan, xk_curr_scan)

        # Step 2: Innovation
        innovation = delta - zk

        # Normalize angle
        innovation[2, 0] = np.arctan2(np.sin(innovation[2, 0]), np.cos(innovation[2, 0]))

        # Step 3: Mahalanobis test
        D, S = self.compute_mahalanobis_distance(innovation, H)
        if D > 5.991:
            rospy.loginfo("ICP rejected by Mahalanobis gating (D=%.3f)", D)
            return False, None

        # Step 4: Kalman update
        self.apply_kalman_update(innovation, H, S)

        corrected_pose = self.state_vector[-3:, 0]
        corrected_cov = self.state_cov[-3:,-3:]
        return corrected_pose,corrected_cov

    # def predict(self, joint_state_msg, imu_yaw_msg=None):
    #     self.dr_core.process_joint_state(joint_state_msg)
    #     if imu_yaw_msg is not None:
    #         self.dr_core.process_imu_yaw(imu_yaw_msg)

    #     x, y, theta, P = self.dr_core.update_internal_state(mode='simple')

    #     if not self.initialized:
    #         self.state_vector = np.array([[x], [y], [theta]])
    #         self.state_cov = P.copy()
    #         self.initialized = True
    #     else:
    #         self.state_vector[-3:, 0] = np.array([x, y, theta])
    #         self.state_cov[-3:, -3:] = P

    #     return np.array([[x], [y], [theta]]), P


    def try_loop_closure(self, current_scan, current_pose):
        best_score = 0
        best_idx = -1
        for i, (past_scan, past_pose) in enumerate(self.scan_buffer.get_all()):
            T_init = self.relative_pose(past_pose, current_pose)
            aligned, score = self.icp.align(current_scan, past_scan, T_init)
            if score > best_score:
                best_score = score
                best_idx = i

        if best_score > 0.8:  # Set threshold
            matched_scan, matched_pose = self.scan_buffer.get_all()[best_idx]
            zp = self.relative_pose(matched_pose, current_pose)
            NxK, NPk = self.scan_update(zp)
            return NxK, NPk, best_score

        return None, None, best_score

    def relative_pose(self, ref_pose, target_pose):
        dx = target_pose[0, 0] - ref_pose[0, 0]
        dy = target_pose[1, 0] - ref_pose[1, 0]
        dtheta = target_pose[2, 0] - ref_pose[2, 0]
        return np.array([dx, dy, dtheta])


    def predict_computation(self, joint_state_msg, imu_yaw_msg=None):
        self.dr_core.process_joint_state(joint_state_msg)
        if imu_yaw_msg is not None:
            self.dr_core.process_imu_yaw(imu_yaw_msg)

        x, y, theta, P = self.dr_core.update_internal_state(mode='simple')
        ##Wrapping
        theta = self.wrap_angle(theta)
        x, y = x, y

        pose_vec = np.array([[x], [y], [theta]])
        cov3 = P

        if not self.initialized:
            self.state_vector = pose_vec
            self.state_cov = cov3.copy()
            self.initialized = True
        else:
            self.state_vector[-3:, 0] = pose_vec.flatten()
            # self.state_cov[-3:, -3:] = cov3

        return pose_vec, cov3

    
    def wrap_angle(self, angle):
        """
        Wraps an angle to the interval [-pi, pi].
        """
        return (angle + np.pi) % (2 * np.pi) - np.pi


    def update_with_imu(self, yaw_measurement):
        """
        Updates EKF state using IMU yaw measurement.
        """
        num_poses = self.state_vector.shape[0] // 3
        H = np.zeros((1, 3 * num_poses))
        H[0, -1] = 1  # Observe the theta component of the last pose

        predicted_meas = H @ self.state_vector
        innovation = self.wrap_angle(yaw_measurement - predicted_meas.item())

        # Observation noise model
        Vk = np.array([[1]])
        Rk = np.array([[0.01]])
        S = H @ self.state_cov @ H.T + Vk @ Rk @ Vk.T
        D_squared = innovation**2 / S[0, 0]

        if D_squared > 3.84:  # 95% chi-squared threshold, dof=1
            rospy.loginfo("IMU update rejected (D² = %.3f)", D_squared)
            return False

        # Kalman gain
        K = self.state_cov @ H.T @ np.linalg.inv(S)

        # State and covariance update
        self.state_vector = self.state_vector + K * innovation
        I = np.eye(self.state_cov.shape[0])
        self.state_cov = (I - K @ H) @ self.state_cov @ (I - K @ H).T

        # Log diagnostic info
        rospy.loginfo("IMU update accepted")
        rospy.loginfo("Yaw prediction: %.3f", predicted_meas.item())
        rospy.loginfo("Yaw measurement: %.3f", yaw_measurement)
        rospy.loginfo("Innovation: %.3f", innovation)
        rospy.loginfo("D²: %.3f", D_squared)

        return True
    
    def pose_to_transform_matrix(self, x, y, theta):
        """
        Returns a 4x4 homogeneous transform matrix from (x, y, theta)
        """
        T = np.eye(4)
        T[0, 0] = np.cos(theta)
        T[0, 1] = -np.sin(theta)
        T[1, 0] = np.sin(theta)
        T[1, 1] = np.cos(theta)
        T[0, 3] = x
        T[1, 3] = y
        return T

    def transform_point_cloud(self, pc_np, T):
        """
        Transforms a Nx3 point cloud using a 4x4 homogeneous transformation matrix.

        Args:
            pc_np: (N, 3) numpy array
            T: (4, 4) numpy array homogeneous transformation matrix

        Returns:
            Transformed (N, 3) numpy array
        """
        assert pc_np.shape[1] == 3
        N = pc_np.shape[0]
        homog_pc = np.hstack((pc_np, np.ones((N, 1))))  # (N, 4)
        transformed_pc = (T @ homog_pc.T).T[:, :3]       # (N, 3)
        return transformed_pc


    # def update_with_imu(self, imu_yaw):
    #     if not self.initialized:
    #         rospy.logwarn("IMU update skipped: state not initialized")
    #         return False

    #     idx = self.get_latest_pose_index()
    #     theta_est = self.state_vector[3 * idx + 2, 0]

    #     z = np.array([[imu_yaw]])
    #     z_hat = np.array([[theta_est]])

    #     innovation = z - z_hat
    #     innovation[0, 0] = np.arctan2(np.sin(innovation[0, 0]), np.cos(innovation[0, 0]))

    #     H = np.zeros((1, self.state_vector.shape[0]))
    #     H[0, 3 * idx + 2] = 1.0
         

    #     D, S = self.compute_mahalanobis_distance(innovation, H, self.Rk)

    #     if D > 3.84:
    #         rospy.loginfo("IMU update rejected by Mahalanobis gating (D=%.3f)", D)
    #         return False

    #     self.apply_kalman_update(innovation, H, S)
    #     rospy.loginfo("IMU update accepted. Yaw corrected by %.4f rad", innovation[0, 0])
    #     return True

    # def compute_obs_jacobian(self, xk_prev_scan, xk_curr_scan):
    #     # n = int(self.state_vector.shape[0] / 3)
    #     H = np.zeros((3, 6))
    #     H[:,3:]= self.J_1oplus(self.ominus(xk_curr_scan),xk_prev_scan)@self.J_ominus(xk_curr_scan)
    #     H[:,0:3] = self.J_2oplus(xk_curr_scan) # H is not dynamic will always be 3x6
        
    #     return H

    def compute_obs_jacobian(self, xk_prev, xk_curr):
        n_poses = self.state_vector.shape[0] // 3
        H = np.zeros((3, 3 * n_poses))

        H[:, -6:-3] = self.J_2oplus(xk_curr)
        H[:, -3:] = self.J_1oplus(self.ominus(xk_curr), xk_prev) @ self.J_ominus(xk_curr)

        return H

    def relative_pose(self, p1, p2):
        dx = p2[0, 0] - p1[0, 0]
        dy = p2[1, 0] - p1[1, 0]
        dtheta = p2[2, 0] - p1[2, 0]
        return np.array([[dx], [dy], [dtheta]])

    def compute_mahalanobis_distance(self, innovation, H):
        S = H @ self.state_cov @ H.T + self.Vk@self.Rk@self.Vk.T
        D = innovation.T @ np.linalg.inv(S) @ innovation
        return D.item(), S

    def apply_kalman_update(self, innovation, H, S):
        K = self.state_cov @ H.T @ np.linalg.inv(S)
        self.state_vector += K @ innovation
        I = np.eye(self.state_cov.shape[0])
        self.state_cov = (I - K @ H) @ self.state_cov

    def get_latest_pose_index(self):
        return int(self.state_vector.shape[0] / 3) - 1
   
    def J_1oplus(self,AxB, BxC):
        """
        Jacobian of the pose compounding operation (eq. :eq:`eq-oplus3dof`) with respect to the first pose:

        .. math::
            J_{1\\oplus}=\\frac{\\partial  ^Ax_B \\oplus ^Bx_C}{\\partial ^Ax_B} =
            \\begin{bmatrix}
                1 & 0 &  -^Bx_C \\sin(^A\\psi_B) - ^By_C \\cos(^A\\psi_B) \\\\
                0 & 1 &  ^Bx_C \\cos(^A\\psi_B) - ^By_C \\sin(^A\\psi_B) \\\\
                0 & 0 & 1
            \\end{bmatrix}
            :label: eq-J1oplus3dof

        The method returns a numerical matrix containing the evaluation of the Jacobian for the pose *AxB* (the self object) and the :math:`2^{nd}` posepose *BxC*.

        :param BxC: 2nd pose
        :returns: Evaluation of the :math:`J_{1\\oplus}` Jacobian of the pose compounding operation with respect to the first pose (eq. :eq:`eq-J1oplus3dof`)
        """
        # TODO: To be completed by the student
        J1 = np.array([[1,0,*(-BxC[0]*np.sin(AxB[2])-BxC[1]*np.cos(AxB[2]))],
                      [0,1, *(BxC[0]*np.cos(AxB[2])-BxC[1]*np.sin(AxB[2]))],
                      [0,0,1]])
        return J1
    
    def J_2oplus(self,AxB):
        """
        Jacobian of the pose compounding operation (:eq:`eq-oplus3dof`) with respect to the second pose:

        .. math::
            J_{2\\oplus}=\\frac{\\partial  ^Ax_B \\oplus ^Bx_C}{\\partial ^Bx_C} =
            \\begin{bmatrix}
                \\cos(^A\\psi_B) & -\\sin(^A\\psi_B) & 0  \\\\
                \\sin(^A\\psi_B) & \\cos(^A\\psi_B) & 0  \\\\
                0 & 0 & 1
            \\end{bmatrix}
            :label: eq-J2oplus3dof

        The method returns a numerical matrix containing the evaluation of the Jacobian for the :math:`1^{st} posepose *AxB* (the self object).

        :returns: Evaluation of the :math:`J_{2\\oplus}` Jacobian of the pose compounding operation with respect to the second pose (eq. :eq:`eq-J2oplus3dof`)
        """
        # TODO: To be completed by the student
        J2 = np.array([[*(np.cos(AxB[2])),*(-np.sin(AxB[2])),0],
                      [*(np.sin(AxB[2])),*(np.cos(AxB[2])),0],
                      [0,0,1]])
        return J2
    
    def J_ominus(self,AxB):
        """
        Jacobian of the inverse pose compounding operation (:eq:`eq-oplus3dof`) with respect the pose *AxB* (the self object):

        .. math::
            J_{\\ominus}=\\frac{\\partial  \\ominus ^Ax_B}{\\partial ^Ax_B} =
            \\begin{bmatrix}
                -\\cos(^A\\psi_B) & -\\sin(^A\\psi_B) &  ^Ax_B \\sin(^A\\psi_B) - ^Ay_B \\cos(^A\\psi_B) \\\\
                \\sin(^A\\psi_B) & -\\cos(^A\\psi_B) &  ^Ax_B \\cos(^A\\psi_B) + ^Ay_B \\sin(^A\\psi_B) \\\\
                0 & 0 & -1
            \\end{bmatrix}
            :label: eq-Jominus3dof

        Returns the numerical matrix containing the evaluation of the Jacobian for the pose *AxB* (the self object).

        :returns: Evaluation of the :math:`J_{\\ominus}` Jacobian of the inverse pose compounding operation with respect to the pose (eq. :eq:`eq-Jominus3dof`)
        """
        # TODO: To be completed by the student
        J = np.array([[-np.cos(AxB[2]),-np.sin(AxB[2]), AxB[0]*np.sin(AxB[2])-AxB[1]*np.cos(AxB[2])],
                     [np.sin(AxB[2]),-np.cos(AxB[2]),AxB[0]*np.cos(AxB[2])+AxB[1]*np.sin(AxB[2])],
                     [[0],[0],[-1]]])
         
        return np.squeeze(J)
    
    def ominus(self,AxB):
        """
        Inverse pose compounding of the *AxB* pose (the self objetc):

        .. math::
            ^Bx_A = \\ominus ^Ax_B =
            \\begin{bmatrix}
                -^Ax_B \\cos(^A\\psi_B) - ^Ay_B \\sin(^A\\psi_B) \\\\
                ^Ax_B \\sin(^A\\psi_B) - ^Ay_B \\cos(^A\\psi_B) \\\\
                -^A\\psi_B
            \\end{bmatrix}
            :label: eq-ominus3dof

        :returns: A-Frame pose expressed in B-Frame coordinates (eq. :eq:`eq-ominus3dof`)
        """

        # TODO: to be completed by the student
        # R = -np.linalg.inv([[np.cos(AxB[2]), np.sin(-AxB[2])],[np.sin(AxB[2]), np.cos(AxB[2])]])
        # BxA= np.dot(R,AxB[0:2])
        # return np.array([*BxA,-AxB[2]])
        AxB = np.asarray(AxB).flatten()  # Convert to 1D flat array if not already
        t = AxB[0:2]                     # Now t is shape (2,)
        theta = AxB[2]

        R = np.array([
            [np.cos(theta), -np.sin(theta)],
            [np.sin(theta),  np.cos(theta)]
        ])

        t_inv = -R.T @ t  # Result is shape (2,)
        theta_inv = -theta

        return np.array([t_inv[0], t_inv[1], theta_inv]).reshape(3,1)
