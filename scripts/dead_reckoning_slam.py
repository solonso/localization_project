#!/usr/bin/env python3

import rospy
import math
import numpy as np

from geometry_msgs.msg import Twist, TransformStamped, PoseStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64
from tf.transformations import quaternion_from_euler
import tf2_ros
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import ColorRGBA
from shapely.geometry import Polygon
import sensor_msgs.point_cloud2 as pc2
from sensor_msgs.msg import PointCloud2
import open3d as o3d

class DeadReckoning:
    def __init__(self):
        rospy.init_node('dead_reckoning_node', anonymous=False)

        # robot parameters
        self.wheel_radius = rospy.get_param("~wheel_radius", 0.033)
        self.wheel_base = rospy.get_param("~wheel_base", 0.23)
        self.use_imu = rospy.get_param("~use_imu", True)

        # publishers
        self.odom_pub = rospy.Publisher('turtlebot/kobuki/base_footprint', Odometry, queue_size=10)
        self.cmd_pub = rospy.Publisher('/turtlebot/kobuki/commands/velocity', Twist, queue_size=10)
        self.tf_broadcaster = tf2_ros.TransformBroadcaster()

        self.map_pub = rospy.Publisher('/slam/global_map', PointCloud2, queue_size=1)


        # initial state
        self.x, self.y, self.theta = 0.0, 0.0, 0.0
        self.prev_t = rospy.Time.now()

        # state covariance
        self.P = np.eye(3) * 1e-3
        self.Q = np.diag([0.0001, 0.0001, 0.0005])
        self.state_vector = np.array([[self.x], [self.y], [self.theta]])
        self.state_cov = np.copy(self.P)

        # cloning control
        self.last_clone_time = rospy.Time.now().to_sec()
        self.clone_interval = rospy.get_param("~clone_interval", 10.0)
        self.enable_cloning = rospy.get_param("~enable_cloning", True)

        # markers
        self.marker_pub = rospy.Publisher('/slam/cloned_poses', MarkerArray, queue_size=1)
        self.cov_ellipse_pub = rospy.Publisher('/slam/cloned_covariance', MarkerArray, queue_size=1)
        self.cloned_pose_id = 0

        # goal tracking
        self.goal = None
        self.goal_tolerance = 0.05
        self.k_lin = 0.5
        self.k_ang = 0.5

        # subscriptions
        rospy.Subscriber('/turtlebot/joint_states', JointState, self.joint_state_cb)
        rospy.Subscriber('/imu_yaw', Float64, self.fused_yaw_cb)
        rospy.Subscriber('/move_base_simple/goal', PoseStamped, self.goal_callback)

        #ICP
        rospy.Subscriber("/filtered_cloud", PointCloud2, self.filtered_cloud_cb)
        # self.last_scan = None  # for ICP reference
        self.scan_map = []
        self.pose_map = []

        self.R_icp = np.diag([0.05, 0.05, 0.02])  # ICP measurement noise
        self.V_icp = np.eye(3)                   # Observation model noise transformation
        self.mahalanobis_thresh = 0.2
        self.R_imu = np.array([[0.01]]) # heading noise
        self.pose_indices = []




    def fused_yaw_cb(self, msg):
        if not self.use_imu or len(self.pose_indices) < 1:
            return

        z = msg.data  # observed yaw

        j_idx = self.pose_indices[-1]
        theta_est = self.state_vector[j_idx + 2, 0]
        innovation = math.atan2(math.sin(z - theta_est), math.cos(z - theta_est))

        H = np.zeros((1, self.state_vector.shape[0]))
        H[0, j_idx + 2] = 1.0

        S = H @ self.state_cov @ H.T + self.R_imu
        K = self.state_cov @ H.T @ np.linalg.inv(S)
        self.state_vector += K * innovation
        self.state_cov = (np.eye(self.state_cov.shape[0]) - K @ H) @ self.state_cov

        self.theta = self.state_vector[j_idx + 2, 0]
        self.theta = math.atan2(math.sin(self.theta), math.cos(self.theta))

        rospy.loginfo("IMU corrected heading: %.2f°", math.degrees(self.theta))


    def goal_callback(self, msg):
        self.goal = (msg.pose.position.x, msg.pose.position.y)
        rospy.loginfo("New goal received: x=%.2f y=%.2f", self.goal[0], self.goal[1])

    def joint_state_cb(self, msg):
        t = rospy.Time.now()
        dt = (t - self.prev_t).to_sec()
        self.prev_t = t

        left_wheel_vel, right_wheel_vel = 0.0, 0.0
        for i, name in enumerate(msg.name):
            if name == 'turtlebot/kobuki/wheel_left_joint':
                left_wheel_vel = msg.velocity[i]
            elif name == 'turtlebot/kobuki/wheel_right_joint':
                right_wheel_vel = msg.velocity[i]

        linear_vel = (left_wheel_vel + right_wheel_vel) * self.wheel_radius / 2.0
        angular_vel = (right_wheel_vel - left_wheel_vel) * self.wheel_radius / self.wheel_base

        if not self.use_imu:
            self.theta += angular_vel * dt
            self.theta = math.atan2(math.sin(self.theta), math.cos(self.theta))

        self.update(linear_vel, angular_vel, dt)
        self.publish_odometry(t, linear_vel, angular_vel)
        self.check_and_clone_pose()

        if self.goal is not None:
            self.move_to_goal()
        else:
            self.cmd_pub.publish(Twist())

    def update(self, v, w, dt):
        self.x += v * dt * math.cos(self.theta)
        self.y += v * dt * math.sin(self.theta)
        Fx = np.array([
            [1, 0, -v * dt * math.sin(self.theta)],
            [0, 1,  v * dt * math.cos(self.theta)],
            [0, 0, 1]
        ])
        self.P = Fx @ self.P @ Fx.T + self.Q

    def publish_odometry(self, t, linear_vel, angular_vel):
        odom = Odometry()
        odom.header.stamp = t
        odom.header.frame_id = 'world_ned'
        odom.child_frame_id = 'turtlebot/kobuki/base_footprint'

        odom.pose.pose.position.x = self.x
        odom.pose.pose.position.y = self.y
        odom.pose.pose.position.z = 0.0
        q = quaternion_from_euler(0, 0, self.theta)
        odom.pose.pose.orientation.x = q[0]
        odom.pose.pose.orientation.y = q[1]
        odom.pose.pose.orientation.z = q[2]
        odom.pose.pose.orientation.w = q[3]

        pose_cov = np.zeros((6, 6))
        pose_cov[0, 0] = self.P[0, 0]
        pose_cov[1, 1] = self.P[1, 1]
        pose_cov[5, 5] = self.P[2, 2]
        odom.pose.covariance = pose_cov.flatten().tolist()

        odom.twist.twist.linear.x = linear_vel
        odom.twist.twist.angular.z = angular_vel
        twist_cov = np.zeros((6, 6))
        twist_cov[0, 0] = 0.01
        twist_cov[5, 5] = 0.03
        odom.twist.covariance = twist_cov.flatten().tolist()

        self.odom_pub.publish(odom)

        tf_msg = TransformStamped()
        tf_msg.header.stamp = t
        tf_msg.header.frame_id = 'world_ned'
        tf_msg.child_frame_id = 'turtlebot/kobuki/base_link'
        tf_msg.transform.translation.x = self.x
        tf_msg.transform.translation.y = self.y
        tf_msg.transform.translation.z = 0.0
        tf_msg.transform.rotation.x = q[0]
        tf_msg.transform.rotation.y = q[1]
        tf_msg.transform.rotation.z = q[2]
        tf_msg.transform.rotation.w = q[3]
        self.tf_broadcaster.sendTransform(tf_msg)

    def check_and_clone_pose(self):
        t_now = rospy.Time.now().to_sec()
        if self.enable_cloning and self.goal is not None and (t_now - self.last_clone_time >= self.clone_interval):
            self.last_clone_time = t_now
            pose = np.array([[self.x], [self.y], [self.theta]])
            self.pose_indices.append(self.state_vector.shape[0])
            self.state_vector = np.vstack((self.state_vector, pose))
            self.state_cov = np.block([
                [self.state_cov, np.zeros((self.state_cov.shape[0], 3))],
                [np.zeros((3, self.state_cov.shape[1])), self.P]
            ])
            self.publish_cloned_pose(pose, self.cloned_pose_id)
            self.publish_covariance_ellipse(pose, self.P, self.cloned_pose_id)
            rospy.loginfo("Cloned pose #%d", self.cloned_pose_id)
            self.cloned_pose_id += 1
        
        max_poses = 11 # max number of cloned poses to keep
        if len(self.pose_indices) > max_poses:
            delete_idx = 1  # keep the first pose (index 0)
            start = self.pose_indices[delete_idx]
            end = start + 3

            # delete from state vector and covariance
            self.state_vector = np.delete(self.state_vector, slice(start, end), axis=0)
            self.state_cov = np.delete(self.state_cov, slice(start, end), axis=0)
            self.state_cov = np.delete(self.state_cov, slice(start, end), axis=1)

            # delete from scan and pose maps
            self.pose_indices.pop(delete_idx)
            self.scan_map.pop(delete_idx)
            self.pose_map.pop(delete_idx)

            rospy.loginfo("Deleted pose #%d from state and maps", delete_idx)

    def publish_cloned_pose(self, pose, marker_id):
        marker = Marker()
        marker.header.frame_id = "world_ned"
        marker.header.stamp = rospy.Time.now()
        marker.ns = "cloned_pose"
        marker.id = marker_id
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position.x = pose[0, 0]
        marker.pose.position.y = pose[1, 0]
        marker.pose.position.z = 0.0
        q = quaternion_from_euler(0, 0, pose[2, 0])
        marker.pose.orientation.x = q[0]
        marker.pose.orientation.y = q[1]
        marker.pose.orientation.z = q[2]
        marker.pose.orientation.w = q[3]
        marker.scale.x = 0.05
        marker.scale.y = 0.05
        marker.scale.z = 0.05
        marker.color = ColorRGBA(0.1, 0.1, 0.8, 1.0)
        self.marker_pub.publish(MarkerArray(markers=[marker]))

    def publish_covariance_ellipse(self, pose, cov, marker_id):
        eigvals, eigvecs = np.linalg.eig(cov[:2, :2])
        # a = 2.0 * np.sqrt(eigvals[0])
        # b = 2.0 * np.sqrt(eigvals[1])
        scale_factor = 0.1  # or 0.5 for tighter ellipses
        a = scale_factor * np.sqrt(eigvals[0])
        b = scale_factor * np.sqrt(eigvals[1])

        angle = math.atan2(eigvecs[1, 0], eigvecs[0, 0])
        q = quaternion_from_euler(0, 0, angle)

        marker = Marker()
        marker.header.frame_id = "world_ned"
        marker.header.stamp = rospy.Time.now()
        marker.ns = "cov_ellipses"
        marker.id = marker_id
        marker.type = Marker.CYLINDER
        marker.action = Marker.ADD
        marker.pose.position.x = pose[0, 0]
        marker.pose.position.y = pose[1, 0]
        marker.pose.position.z = 0.01
        marker.pose.orientation.x = q[0]
        marker.pose.orientation.y = q[1]
        marker.pose.orientation.z = q[2]
        marker.pose.orientation.w = q[3]
        marker.scale.x = a
        marker.scale.y = b
        marker.scale.z = 0.01
        marker.color = ColorRGBA(0.2, 0.8, 0.2, 0.6)
        self.cov_ellipse_pub.publish(MarkerArray(markers=[marker]))

    def move_to_goal(self):
        dx = self.goal[0] - self.x
        dy = self.goal[1] - self.y
        rho = math.sqrt(dx**2 + dy**2)
        alpha = math.atan2(dy, dx) - self.theta
        alpha = math.atan2(math.sin(alpha), math.cos(alpha))

        if rho < self.goal_tolerance:
            self.cmd_pub.publish(Twist())
            rospy.loginfo("Goal reached.")
            self.goal = None
            return

        cmd = Twist()
        cmd.linear.x = self.k_lin * rho
        cmd.angular.z = self.k_ang * alpha
        self.cmd_pub.publish(cmd)
        # rospy.loginfo("dx=%.2f dy=%.2f rho=%.2f alpha=%.2f lin=%.2f ang=%.2f",
        #               dx, dy, rho, alpha,
        #               cmd.linear.x, cmd.angular.z)

    ### ICP ###
    def filtered_cloud_cb(self, msg: PointCloud2):
        # Step 1: Convert PointCloud2 to numpy array and flatten
        points = np.array([
            p[:3] for p in pc2.read_points(msg, field_names=["x", "y", "z"], skip_nans=True)
        ])
        scan_2d = points[:, :2]  # drop z-axis

        # Step 2: Skip until at least 2 poses exist
        if len(self.pose_map) < 2:
            # Initialize map with first pose
            pose = np.array([[self.x], [self.y], [self.theta]])
            self.pose_map.append(pose)
            self.scan_map.append(scan_2d)
            return

        # Step 3: Check robot motion
        dx = self.x - self.pose_map[-1][0, 0]
        dy = self.y - self.pose_map[-1][1, 0]
        dtheta = self.theta - self.pose_map[-1][2, 0]
        if np.hypot(dx, dy) < 0.1 and abs(dtheta) < 0.1:
            return  # Not enough motion to justify new scan

        # Step 4: Attempt multi-scan ICP + EKF update
        matched = self.multi_scan_icp_update(scan_2d)
        if not matched:
            rospy.logwarn("No valid ICP match found. Skipping update.")
            return

        # Step 5: Append pose and scan after accepted match
        new_pose = np.array([[self.x], [self.y], [self.theta]])
        self.pose_map.append(new_pose)
        self.scan_map.append(scan_2d)
        self.check_and_clone_pose()

        # Step 6: Prune scan history
        max_scans = 10
        if len(self.scan_map) > max_scans:
            self.scan_map.pop(0)
            self.pose_map.pop(0)

        # Step 7: Publish global map
        rospy.loginfo("New scan added. Global map updated.")
        self.publish_global_map()


    def multi_scan_icp_update(self, current_scan_2d):
        found_match = False

        for i in reversed(range(len(self.scan_map) - 1)):  # exclude last scan
            reference_scan = self.scan_map[i]
            reference_pose = self.pose_map[i]

            if not self.do_scans_overlap(reference_scan, current_scan_2d):
                continue

            _, T = self.run_icp(reference_scan, current_scan_2d)
            dx_icp = T[0, 3]
            dy_icp = T[1, 3]
            dtheta_icp = math.atan2(T[1, 0], T[0, 0])

            xj = np.array([[self.x], [self.y], [self.theta]])
            xi = reference_pose
            z_obs = np.array([[dx_icp], [dy_icp], [dtheta_icp]])
            z_pred = self.h_observation(xj, xi)
            innovation = z_obs - z_pred
            innovation[2, 0] = math.atan2(math.sin(innovation[2, 0]), math.cos(innovation[2, 0]))

            Hk = self.compute_jacobian(xi, xj)
            S = Hk @ self.state_cov @ Hk.T + self.V_icp @ self.R_icp @ self.V_icp.T
            D = innovation.T @ np.linalg.inv(S) @ innovation

            if np.sqrt(D) < self.mahalanobis_thresh:
                K = self.state_cov @ Hk.T @ np.linalg.inv(S)
                self.state_vector += K @ innovation
                self.state_cov = (np.eye(self.state_cov.shape[0]) - K @ Hk) @ self.state_cov

                self.x = self.state_vector[-3, 0]
                self.y = self.state_vector[-2, 0]
                self.theta = self.state_vector[-1, 0]
                self.theta = math.atan2(math.sin(self.theta), math.cos(self.theta))

                rospy.loginfo("ICP update matched scan #%d | Δx=%.3f Δy=%.3f Δθ=%.2f° | D=%.3f",
                            i, dx_icp, dy_icp, math.degrees(dtheta_icp), np.sqrt(D))
                found_match = True
                break

        return found_match


    ### ICP Helper Function ###
    def run_icp(self, src_pts, tgt_pts):
        src_pcd = o3d.geometry.PointCloud()
        tgt_pcd = o3d.geometry.PointCloud()
        src_pcd.points = o3d.utility.Vector3dVector(np.hstack((src_pts, np.zeros((src_pts.shape[0], 1)))))
        tgt_pcd.points = o3d.utility.Vector3dVector(np.hstack((tgt_pts, np.zeros((tgt_pts.shape[0], 1)))))

        threshold = 0.2
        result = o3d.pipelines.registration.registration_icp(
            src_pcd, tgt_pcd, threshold, np.eye(4),
            o3d.pipelines.registration.TransformationEstimationPointToPoint()
        )

        rospy.loginfo("ICP fitness: %.4f", result.fitness)

        # Apply transform to source to get aligned
        src_pcd.transform(result.transformation)
        aligned_pts = np.asarray(src_pcd.points)[:, :2]  # drop z

        return aligned_pts, result.transformation
    
    def h_observation(self, xj, xi):
        """Observation model h(xj, xi) = relative pose of j w.r.t i"""
        dx = xj[0,0] - xi[0,0]
        dy = xj[1,0] - xi[1,0]
        dtheta = xj[2,0] - xi[2,0]

        q = xi[2,0]
        R = np.array([
            [np.cos(q), np.sin(q)],
            [-np.sin(q), np.cos(q)]
        ])
        pos = np.array([[dx], [dy]])
        delta_pos = R @ pos
        return np.vstack((delta_pos, [[dtheta]]))

    def compute_jacobian(self, xi, xj):
        """Compute Jacobian Hk with respect to the state vector"""
        assert self.state_vector.shape[0] >= 6, "Not enough poses in state vector for ICP update"

        q = xi[2,0]
        dx = xj[0,0] - xi[0,0]
        dy = xj[1,0] - xi[1,0]

        dR_dtheta = np.array([
            [-np.sin(q), np.cos(q)],
            [-np.cos(q), -np.sin(q)]
        ])

        H_i = np.zeros((3, self.state_vector.shape[0]))
        H_j = np.zeros((3, self.state_vector.shape[0]))

        Ri = np.array([
            [np.cos(q), np.sin(q)],
            [-np.sin(q), np.cos(q)]
        ])

        H_i_block = np.zeros((3, 3))
        H_i_block[0:2, 0:2] = -Ri
        H_i_block[0:2, 2] = dR_dtheta @ np.array([[dx], [dy]]).flatten()
        H_i_block[2, 2] = -1

        H_j_block = np.zeros((3, 3))
        H_j_block[0:2, 0:2] = Ri
        H_j_block[2, 2] = 1

        i_idx = self.pose_indices[-2]
        j_idx = self.pose_indices[-1]

        H_i[:, i_idx:i_idx+3] = H_i_block
        H_j[:, j_idx:j_idx+3] = H_j_block

        Hk = H_i + H_j
        return Hk
    
    def do_scans_overlap(self, pcd1, pcd2):
        scan1_coords = [(int(round(p[0])), int(round(p[1]))) for p in pcd1]
        scan2_coords = [(int(round(p[0])), int(round(p[1]))) for p in pcd2]

        poly1 = Polygon(scan1_coords).buffer(0)
        poly2 = Polygon(scan2_coords).buffer(0)

        if not poly1.is_valid or not poly2.is_valid:
            return False

        overlap_area = poly1.intersection(poly2).area
        smaller_area = min(poly1.area, poly2.area)
        overlap_percent = 100.0 * overlap_area / (smaller_area + 1e-6)

        return overlap_percent >= 60.0

    def publish_global_map(self):
        if len(self.scan_map) != len(self.pose_map):
            rospy.logwarn("Mismatch between scan and pose history.")
            return

        transformed_points = []

        for scan, pose in zip(self.scan_map, self.pose_map):
            x, y, theta = pose.flatten()

            # Homogeneous transform for 2D point set
            c, s = math.cos(theta), math.sin(theta)
            R = np.array([[c, -s], [s, c]])
            t = np.array([[x], [y]])

            transformed = (R @ scan.T).T + t.T
            transformed_z = np.zeros((transformed.shape[0], 1))  # z = 0
            full_3d = np.hstack((transformed, transformed_z))  # (x, y, z)
            transformed_points.append(full_3d)

        all_points = np.vstack(transformed_points)

        header = rospy.Header()
        header.stamp = rospy.Time.now()
        header.frame_id = "world_ned"

        fields = [
            pc2.PointField("x", 0, pc2.PointField.FLOAT32, 1),
            pc2.PointField("y", 4, pc2.PointField.FLOAT32, 1),
            pc2.PointField("z", 8, pc2.PointField.FLOAT32, 1)
        ]

        cloud_msg = pc2.create_cloud(header, fields, all_points)
        self.map_pub.publish(cloud_msg)

    
if __name__ == '__main__':
    node = DeadReckoning()
    rospy.spin()