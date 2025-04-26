## === Corrected SLAM_core.py ===

import rospy
import numpy as np
from tf.transformations import euler_from_quaternion
from sensor_msgs import point_cloud2 as pc2
from scan_buffer import ScanBuffer
from std_msgs.msg import Float64


class SLAM:
    def __init__(self, max_poses=11):
        self.max_poses = max_poses
        self.scan_buffer = ScanBuffer(max_scans=max_poses)

        self.state_vector = None
        self.state_cov = None
        self.latest_pose = None
        self.latest_cov = None
        self.initialized = False

        self.use_imu = rospy.get_param("~use_imu", True)
        self.imu_theta = 0.0
        rospy.Subscriber("/imu_yaw", Float64, self.imu_callback)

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

    def handle_scan(self, msg):
        if not self.initialized:
            return False

        scan_np = np.array([p[:3] for p in pc2.read_points(msg, field_names=["x", "y", "z"], skip_nans=True)])
        if len(scan_np) == 0:
            return False

        pose_vec = self.get_pose_vec()
        self.scan_buffer.add(scan_np, pose_vec)
        self.augment_state(pose_vec, self.latest_cov)
        self.trim_state_if_needed()
        return len(self.scan_buffer.scans) > 1

    def get_pose_vec(self):
        x = self.latest_pose.position.x
        y = self.latest_pose.position.y
        _, _, theta = euler_from_quaternion([
            self.latest_pose.orientation.x,
            self.latest_pose.orientation.y,
            self.latest_pose.orientation.z,
            self.latest_pose.orientation.w])
        return np.array([[x], [y], [theta]])

    def augment_state(self, pose_vec, cov):
        if self.state_vector.shape[0] == 3:
            self.state_vector = pose_vec
            self.state_cov = cov
        else:
            self.state_vector = np.vstack((self.state_vector, pose_vec))
            self.state_cov = np.block([
                [self.state_cov, np.zeros((self.state_cov.shape[0], 3))],
                [np.zeros((3, self.state_cov.shape[1])), cov]
            ])

    def trim_state_if_needed(self):
        if len(self.scan_buffer.scans) > self.max_poses:
            self.scan_buffer.pop_oldest()
            self.state_vector = np.delete(self.state_vector, [3, 4, 5], axis=0)
            self.state_cov = np.delete(self.state_cov, [3, 4, 5], axis=0)
            self.state_cov = np.delete(self.state_cov, [3, 4, 5], axis=1)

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
        S = H @ self.state_cov @ H.T + Rk
        D = innovation.T @ np.linalg.inv(S) @ innovation

        if D > 5.991:
            rospy.loginfo("ICP rejected by Mahalanobis gating (D=%.3f)", D.item())
            return False, None

        K = self.state_cov @ H.T @ np.linalg.inv(S)
        self.state_vector += K @ innovation
        I = np.eye(self.state_cov.shape[0])
        self.state_cov = (I - K @ H) @ self.state_cov

        corrected_pose = self.state_vector[-3:, 0]
        return True, corrected_pose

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

    def imu_callback(self, msg):
        self.imu_theta = msg.data

    def predict(self, wl, wr, t_l, t_r):
        now = max(t_l, t_r)
        dt = abs(now - getattr(self, 'last_timestamp', now))
        self.last_timestamp = now

        if not hasattr(self, 'robot_state'):
            self.robot_state = np.zeros((3, 1))
            self.state_vector = self.robot_state.copy()
            self.state_cov = np.eye(3) * 0.1

        x_prev = self.state_vector
        P_prev = self.state_cov
        Q = np.diag([0.01**2, 0.01**2])

        if self.use_imu:
            theta = self.imu_theta
        else:
            theta = x_prev[-1, 0]

        v = (0.035 / 2.0) * (wl + wr)
        omega = (0.035 / 0.230) * (wl - wr)

        dx = v * np.cos(theta) * dt
        dy = v * np.sin(theta) * dt
        dtheta = omega * dt

        x_robot = x_prev[-3:, :] + np.array([[dx], [dy], [dtheta]])
        if self.use_imu:
            x_robot[2, 0] = self.imu_theta

        x_pred = x_prev.copy()
        x_pred[-3:, :] = x_robot

        n = x_prev.shape[0] // 3
        F1 = np.eye(3 * n)
        F1[-3:, -3:] = np.array([
            [1, 0, -v * np.sin(theta) * dt],
            [0, 1,  v * np.cos(theta) * dt],
            [0, 0, 1]
        ])

        F2 = np.zeros((3 * n, 2))
        F2[-3:, :] = np.array([
            [0.035 * np.cos(theta) * dt / 2, 0.035 * np.cos(theta) * dt / 2],
            [0.035 * np.sin(theta) * dt / 2, 0.035 * np.sin(theta) * dt / 2],
            [0.035 * dt / 0.230, -0.035 * dt / 0.230]
        ])

        P_pred = F1 @ P_prev @ F1.T + F2 @ Q @ F2.T

        self.state_vector = x_pred
        self.state_cov = P_pred
        self.robot_state = x_robot
        self.robot_cov = P_pred[-3:, -3:]

        return x_robot, self.robot_cov


# import rospy
# import numpy as np
# from tf.transformations import euler_from_quaternion
# from sensor_msgs import point_cloud2 as pc2
# from scan_buffer import ScanBuffer
# from std_msgs.msg import Float32

# class SLAM:
#     def __init__(self, max_poses=11):
#         self.max_poses = max_poses
#         self.scan_buffer = ScanBuffer(max_scans=max_poses)

#         self.state_vector = None
#         self.state_cov = None
#         self.latest_pose = None
#         self.latest_cov = None
#         self.initialized = False

#         self.use_imu = rospy.get_param("~use_imu", True)
#         self.imu_theta = 0.0
#         rospy.Subscriber("/imu_yaw", Float32, self.imu_callback)


#     def update_latest_pose(self, msg):
#         self.latest_pose = msg.pose.pose
#         cov = np.array(msg.pose.covariance).reshape(6, 6)
#         self.latest_cov = cov[np.ix_([0, 1, 5], [0, 1, 5])]

#         if not self.initialized:
#             self.initialize_state()

#     def initialize_state(self):
#         x, y = self.latest_pose.position.x, self.latest_pose.position.y
#         _, _, theta = euler_from_quaternion([
#             self.latest_pose.orientation.x,
#             self.latest_pose.orientation.y,
#             self.latest_pose.orientation.z,
#             self.latest_pose.orientation.w])
#         self.state_vector = np.array([[x], [y], [theta]])
#         self.state_cov = self.latest_cov.copy()
#         self.initialized = True

#     def handle_scan(self, msg):
#         if not self.initialized:
#             return False

#         scan_np = np.array([p[:3] for p in pc2.read_points(msg, field_names=["x", "y", "z"], skip_nans=True)])
#         if len(scan_np) == 0:
#             return False

#         pose_vec = self.get_pose_vec()
#         self.scan_buffer.add(scan_np, pose_vec)
#         self.augment_state(pose_vec, self.latest_cov)
#         self.trim_state_if_needed()
#         return len(self.scan_buffer.scans) > 1

#     def get_pose_vec(self):
#         x = self.latest_pose.position.x
#         y = self.latest_pose.position.y
#         _, _, theta = euler_from_quaternion([
#             self.latest_pose.orientation.x,
#             self.latest_pose.orientation.y,
#             self.latest_pose.orientation.z,
#             self.latest_pose.orientation.w])
#         return np.array([[x], [y], [theta]])

#     def augment_state(self, pose_vec, cov):
#         if self.state_vector.shape[0] == 3:
#             self.state_vector = pose_vec
#             self.state_cov = cov
#         else:
#             self.state_vector = np.vstack((self.state_vector, pose_vec))
#             self.state_cov = np.block([
#                 [self.state_cov, np.zeros((self.state_cov.shape[0], 3))],
#                 [np.zeros((3, self.state_cov.shape[1])), cov]
#             ])

#     def trim_state_if_needed(self):
#         if len(self.scan_buffer.scans) > self.max_poses:
#             self.scan_buffer.pop_oldest()
#             self.state_vector = np.delete(self.state_vector, [3, 4, 5], axis=0)
#             self.state_cov = np.delete(self.state_cov, [3, 4, 5], axis=0)
#             self.state_cov = np.delete(self.state_cov, [3, 4, 5], axis=1)

#     def get_scan_pair(self):
#         curr_idx = len(self.scan_buffer.scans) - 1
#         prev_idx = curr_idx - 1
#         prev = self.scan_buffer.get(prev_idx)[0]
#         curr = self.scan_buffer.get(curr_idx)[0]
#         return prev, curr

#     def process_icp_result(self, msg):
#         curr_idx = len(self.scan_buffer.scans) - 1
#         prev_idx = curr_idx - 1

#         delta = np.array(msg.data[:3]).reshape(3, 1)
#         Rk_vals = msg.data[3:]
#         Rk = np.diag(Rk_vals)

#         z_hat = self.relative_pose(
#             self.scan_buffer.get(prev_idx)[1],
#             self.scan_buffer.get(curr_idx)[1]
#         )
#         innovation = delta - z_hat
#         H = self.compute_obs_jacobian(curr_idx, prev_idx)
#         S = H @ self.state_cov @ H.T + Rk
#         D = innovation.T @ np.linalg.inv(S) @ innovation

#         if D > 5.991:
#             rospy.loginfo("ICP rejected by Mahalanobis gating (D=%.3f)", D.item())
#             return False, None

#         K = self.state_cov @ H.T @ np.linalg.inv(S)
#         self.state_vector += K @ innovation
#         I = np.eye(self.state_cov.shape[0])
#         self.state_cov = (I - K @ H) @ self.state_cov

#         corrected_pose = self.state_vector[-3:, 0]  # return x, y, theta
#         return True, corrected_pose

#     def relative_pose(self, p1, p2):
#         dx = p2[0, 0] - p1[0, 0]
#         dy = p2[1, 0] - p1[1, 0]
#         dtheta = p2[2, 0] - p1[2, 0]
#         return np.array([[dx], [dy], [dtheta]])

#     def compute_obs_jacobian(self, i, j):
#         n = int(self.state_vector.shape[0] / 3)
#         H = np.zeros((3, 3 * n))
#         H[:, 3 * j:3 * j + 3] = -np.eye(3)
#         H[:, 3 * i:3 * i + 3] = np.eye(3)
#         return H

#     #####prediction step#####
#     def imu_callback(self, msg):
#         self.imu_theta = msg.data

#     def predict(self, wl, wr, t_l, t_r):
#         now = max(t_l, t_r)
#         dt = abs(now - getattr(self, 'last_timestamp', now))
#         self.last_timestamp = now

#         if not hasattr(self, 'robot_state'):
#             self.robot_state = np.zeros((3, 1))
#             self.state_vector = self.robot_state.copy()
#             self.state_cov = np.eye(3) * 0.1

#         x_prev = self.state_vector
#         P_prev = self.state_cov
#         Q = np.diag([0.01**2, 0.01**2])  # motion noise

#         if self.use_imu:
#             theta = self.imu_theta
#         else:
#             theta = x_prev[-1, 0]

#         v = (0.035 / 2.0) * (wl + wr)
#         omega = (0.035 / 0.230) * (wl - wr)

#         dx = v * np.cos(theta) * dt
#         dy = v * np.sin(theta) * dt
#         dtheta = omega * dt

#         x_robot = x_prev[-3:, :] + np.array([[dx], [dy], [dtheta]])
#         if self.use_imu:
#             x_robot[2, 0] = self.imu_theta

#         x_pred = x_prev.copy()
#         x_pred[-3:, :] = x_robot

#         J_fx = np.array([
#             [1, 0, -v * np.sin(theta) * dt],
#             [0, 1,  v * np.cos(theta) * dt],
#             [0, 0, 1]
#         ])

#         J_fw = np.array([
#             [0.035 * np.cos(theta) * dt / 2, 0.035 * np.cos(theta) * dt / 2],
#             [0.035 * np.sin(theta) * dt / 2, 0.035 * np.sin(theta) * dt / 2],
#             [0.035 * dt / 0.230, -0.035 * dt / 0.230]
#         ])

#         n = x_prev.shape[0] // 3
#         F1 = np.eye(3 * n)
#         F1[-3:, -3:] = J_fx

#         F2 = np.zeros((3 * n, 2))
#         F2[-3:, :] = J_fw

#         P_pred = F1 @ P_prev @ F1.T + F2 @ Q @ F2.T

#         self.state_vector = x_pred
#         self.state_cov = P_pred
#         self.robot_state = x_robot
#         self.robot_cov = P_pred[-3:, -3:]

#         return x_robot, self.robot_cov
