import rospy
import numpy as np
from tf.transformations import euler_from_quaternion
from sensor_msgs import point_cloud2 as pc2
from scan_buffer import ScanBuffer

class SLAM:
    def __init__(self, max_poses=11):
        self.max_poses = max_poses
        self.scan_buffer = ScanBuffer(max_scans=max_poses)

        self.state_vector = None
        self.state_cov = None
        self.latest_pose = None
        self.latest_cov = None
        self.initialized = False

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
        S = H @ self.state_cov @ H.T + Rk
        D = innovation.T @ np.linalg.inv(S) @ innovation

        if D > 5.991:
            rospy.loginfo("ICP rejected by Mahalanobis gating (D=%.3f)", D.item())
            return False, None

        K = self.state_cov @ H.T @ np.linalg.inv(S)
        self.state_vector += K @ innovation
        I = np.eye(self.state_cov.shape[0])
        self.state_cov = (I - K @ H) @ self.state_cov

        corrected_pose = self.state_vector[-3:, 0]  # return x, y, theta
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
