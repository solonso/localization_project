#!/usr/bin/env python3

import rospy
import numpy as np
from sensor_msgs.msg import PointCloud2
from geometry_msgs.msg import PoseWithCovarianceStamped
from geometry_msgs.msg import PoseArray
from std_msgs.msg import Float32MultiArray
from sensor_msgs import point_cloud2 as pc2
from tf.transformations import euler_from_quaternion, quaternion_from_euler
from nav_msgs.msg import Odometry
from std_msgs.msg import Header
from sensor_msgs.msg import PointField
from scan_buffer import ScanBuffer
from plot import plot_np_pc, plot_pc  # Assuming this plots the point cloud

class SLAMNode:
    def __init__(self):
        rospy.init_node("slam_node")

        self.state_vector = None
        self.state_cov = None
        self.latest_pose = None
        self.latest_cov = None

        # self.scan_map = []
        # self.pose_map = []
        self.max_poses = rospy.get_param("~max_poses", 11)
        self.scan_buffer = ScanBuffer(max_scans=self.max_poses)
        self.initialized = False

        rospy.Subscriber("/slam/cloned_pose_cov", PoseWithCovarianceStamped, self.pose_cb)
        rospy.Subscriber("/final_scan", PointCloud2, self.cloud_cb)
        rospy.Subscriber("/slam/icp_result", Float32MultiArray, self.icp_result_cb)
        self.scan_pub_prev = rospy.Publisher("/slam/scan_prev", PointCloud2, queue_size=1)
        self.scan_pub_curr = rospy.Publisher("/slam/scan_curr", PointCloud2, queue_size=1)

    def pose_cb(self, msg):
        self.latest_pose = msg.pose.pose
        cov = np.array(msg.pose.covariance).reshape(6, 6)
        self.latest_cov = cov[np.ix_([0, 1, 5], [0, 1, 5])]

        if not self.initialized:
            x, y = self.latest_pose.position.x, self.latest_pose.position.y
            _, _, theta = euler_from_quaternion([self.latest_pose.orientation.x,
                                                 self.latest_pose.orientation.y,
                                                 self.latest_pose.orientation.z,
                                                 self.latest_pose.orientation.w])
            self.state_vector = np.array([[x], [y], [theta]])
            self.state_cov = self.latest_cov.copy()
            self.initialized = True

    def cloud_cb(self, msg):
        if not self.initialized:
            return
        # plot_pc(msg, "pc.png")
        scan_np = np.array([p[:3] for p in pc2.read_points(msg, field_names=["x", "y", "z"], skip_nans=True)])
        if len(scan_np) == 0:
            return

        x = self.latest_pose.position.x
        y = self.latest_pose.position.y
        _, _, theta = euler_from_quaternion([self.latest_pose.orientation.x,
                                             self.latest_pose.orientation.y,
                                             self.latest_pose.orientation.z,
                                             self.latest_pose.orientation.w])
        pose_vec = np.array([[x], [y], [theta]])

        # self.pose_map.append(pose_vec)
        # self.scan_map.append(scan_np)
        # plot_np_pc(scan_np, "np.png")
        self.scan_buffer.add(scan_np, pose_vec)


        if self.state_vector.shape[0] == 3:
            self.state_vector = pose_vec
            self.state_cov = self.latest_cov
        else:
            self.state_vector = np.vstack((self.state_vector, pose_vec))
            self.state_cov = np.block([
                [self.state_cov, np.zeros((self.state_cov.shape[0], 3))],
                [np.zeros((3, self.state_cov.shape[1])), self.latest_cov]
            ])


        if len(self.scan_buffer.scans) > self.max_poses:
            self.scan_buffer.pop_oldest()

            self.state_vector = np.delete(self.state_vector, [3, 4, 5], axis=0)
            self.state_cov = np.delete(self.state_cov, [3, 4, 5], axis=0)
            self.state_cov = np.delete(self.state_cov, [3, 4, 5], axis=1)

        # self.curr_idx = len(self.pose_map) - 1
        self.curr_idx = len(self.scan_buffer.scans) - 1
        # for j in range(self.curr_idx):
            # self.publish_scans(self.scan_map[j], self.scan_map[self.curr_idx])
        if len(self.scan_buffer.scans) >1:
            self.match_idx = self.curr_idx-1
            prev, curr = self.scan_buffer.get(self.curr_idx-1), self.scan_buffer.get(self.curr_idx)
            self.publish_scans(prev[0], curr[0])

            # break  # Only one match per scan

    def icp_result_cb(self, msg):
        print(msg.data)
        pass

        if self.curr_idx is None or self.match_idx is None:
            return

        delta = np.array(msg.data[:3]).reshape(3, 1)
        Rk_vals = msg.data[3:]
        Rk = np.diag(Rk_vals)

        z_hat = self.relative_pose(self.scan_buffer.get(self.match_idx)[1], self.scan_buffer.get(self.curr_idx)[1])
        innovation = delta - z_hat

        H = self.compute_obs_jacobian(self.curr_idx, self.match_idx)
        S = H @ self.state_cov @ H.T + Rk
        D = innovation.T @ np.linalg.inv(S) @ innovation
        if D > 5.991:
            rospy.loginfo("ICP rejected by Mahalanobis gating (D=%.3f)", D.item())
            return
        else:
            rospy.loginfo("ICP accepted (D=%.3f)", D.item())

        K = self.state_cov @ H.T @ np.linalg.inv(S)
        self.state_vector += K @ innovation
        I = np.eye(self.state_cov.shape[0])
        self.state_cov = (I - K @ H) @ self.state_cov

        self.publish_corrected_pose()

    def relative_pose(self, p1, p2):
        dx = p2[0, 0] - p1[0, 0]
        dy = p2[1, 0] - p1[1, 0]
        dtheta = p2[2, 0] - p1[2, 0]
        return np.array([[dx], [dy], [dtheta]])

    def compute_obs_jacobian(self, i, j):
        n = int(self.state_vector.shape[0] / 3)
        H = np.zeros((3, 3 * n))
        H[:, 3 * j:3 * j + 3] = -np.eye(3)
        H[:, 3 * i:3 * i + 3] = np.eye(3)
        return H

    def publish_scans(self, scan1, scan2, frame="world_ned"):
        def make_cloud(data):
            header = Header()
            header.stamp = rospy.Time.now()
            header.frame_id = frame
            fields = [
                PointField('x', 0, PointField.FLOAT32, 1),
                PointField('y', 4, PointField.FLOAT32, 1),
                PointField('z', 8, PointField.FLOAT32, 1)
            ]
            return pc2.create_cloud(header, fields, data)

        self.scan_pub_prev.publish(make_cloud(scan1.tolist()))
        self.scan_pub_curr.publish(make_cloud(scan2.tolist())) #do icp also

    def publish_corrected_pose(self):
        pose_msg = Odometry()
        pose_msg.header = Header()
        pose_msg.header.stamp = rospy.Time.now()
        pose_msg.header.frame_id = "world_ned"
        pose_msg.child_frame_id = "turtlebot/base_link"
        pose_msg.pose.pose.position.x = self.state_vector[-3, 0]
        pose_msg.pose.pose.position.y = self.state_vector[-2, 0]
        pose_msg.pose.pose.position.z = 0.0
        q = quaternion_from_euler(0, 0, self.state_vector[-1, 0])
        pose_msg.pose.pose.orientation.x = q[0]
        pose_msg.pose.pose.orientation.y = q[1]
        pose_msg.pose.pose.orientation.z = q[2]
        pose_msg.pose.pose.orientation.w = q[3]
        self.corrected_pose_pub.publish(pose_msg)


if __name__ == '__main__':
    SLAMNode()
    rospy.spin()