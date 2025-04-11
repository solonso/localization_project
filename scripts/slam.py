#!/usr/bin/env python3

import rospy
import open3d as o3d
import numpy as np
import sensor_msgs.point_cloud2 as pc2
import tf
from sensor_msgs.msg import PointCloud2
from tf.transformations import euler_from_quaternion, quaternion_from_euler

class PoseBasedSlam:
    def __init__(self):
        rospy.init_node('pose_based_slam_realsense')

        self.tf_listener = tf.TransformListener()
        self.current_cloud = None

        # init state (x, y, theta)
        self.robot_state = np.zeros((3, 1))
        self.state_vector = self.robot_state
        self.cov_matrix = np.eye(3) * 0.1  # init cov
        self.state_cov = self.cov_matrix

        # robot params
        self.radius = 0.035
        self.axle_length = 0.230

        # motion noise
        encoder_sigma = 0.01
        self.motion_noise = np.diag([encoder_sigma**2, encoder_sigma**2])

        # init timestamp
        self.last_timestamp = rospy.Time.now().to_sec()

        # velocity storage
        self.v_linear = 0
        self.v_angular = 0

        # subscribe to point cloud
        rospy.Subscriber('/camera/depth/color/points', PointCloud2, self.handle_pointcloud)

        rospy.loginfo("Realsense EKF SLAM node initialized.")

    def handle_pointcloud(self, msg):
        # lookup transform from lidar to base_link
        try:
            self.tf_listener.waitForTransform("base_link", msg.header.frame_id, msg.header.stamp, rospy.Duration(1.0))
            trans, rot = self.tf_listener.lookupTransform("base_link", msg.header.frame_id, msg.header.stamp)
        except (tf.Exception, tf.LookupException, tf.ConnectivityException):
            rospy.logwarn("TF lookup failed for Realsense frame.")
            return

        # extract points
        raw_points = np.array([
            [p[0], p[1], p[2]] for p in pc2.read_points(msg, skip_nans=True, field_names=("x", "y", "z"))
        ])
        if raw_points.size == 0:
            return

        # apply translation
        raw_points[:, 0] += trans[0]
        raw_points[:, 1] += trans[1]
        raw_points[:, 2] += trans[2]

        # store downsampled cloud
        cloud = o3d.geometry.PointCloud()
        cloud.points = o3d.utility.Vector3dVector(raw_points)
        cloud = cloud.voxel_down_sample(voxel_size=0.05)
        self.current_cloud = cloud

        rospy.loginfo("New point cloud stored from Realsense.")

    def predict_step(self, wheel_vel, Q, x_prev, P_prev, dt):
        # extract pose
        x_robot = x_prev[-3:, :]
        theta = x_robot[2, 0]
        wl, wr = wheel_vel

        # compute v and omega
        v = (self.radius / 2) * (wl + wr)
        omega = (self.radius / self.axle_length) * (wl - wr)

        # motion model
        dx = v * np.cos(theta) * dt
        dy = v * np.sin(theta) * dt
        dtheta = omega * dt

        # update pose
        x_next = x_robot + np.array([[dx], [dy], [dtheta]])
        x_pred = x_prev.copy()
        x_pred[-3:, :] = x_next

        # jacobians
        J_fx = self.jacobian_motion_model(v, theta, dt)
        F1 = self.expand_jacobian_fx(x_prev, J_fx)
        J_fw = self.jacobian_input_model(theta, dt)
        F2 = self.expand_jacobian_fw(x_prev, J_fw)

        # propagate covariance
        P_pred = F1 @ P_prev @ F1.T + F2 @ Q @ F2.T

        return x_pred, P_pred, x_next, v, omega

    def execute_prediction(self, wl, wr, t_l, t_r):
        self.lock.acquire()

        # compute delta t
        now = max(t_l, t_r)
        dt = abs(now - self.last_timestamp)

        # prediction step
        u = np.array([wl, wr])
        x_pred, P_pred, x_robot, v, omega = self.predict_step(u, self.motion_noise, self.state_vector, self.state_cov, dt)

        # update state
        self.state_vector = x_pred
        self.state_cov = P_pred
        self.robot_state = x_robot
        self.v_linear = v
        self.v_angular = omega
        self.last_timestamp = now

        # publish robot pose and trajectory
        self.publish_belief(x_robot, P_pred[-3:, -3:])
        self.publish_robot_traj(x_robot)

        # publish all poses if >1
        if self.state_vector.shape[0] > 3:
            self.cov_publish_belief(self.state_vector, self.state_cov)

        # broadcast tf
        self.kobuki_pose_transform.sendTransform(
            (x_robot[0, 0], x_robot[1, 0], 0),
            quaternion_from_euler(0, 0, x_robot[2, 0]),
            rospy.Time.now(),
            "kobuki/base_footprint",
            "world_ned"
        )

        # reset encoder flags
        self.left_wheel_received = False
        self.right_wheel_received = False

        self.lock.release()

        rospy.loginfo("Prediction executed. Pose: x = %.2f, y = %.2f, θ = %.2f",
                      x_robot[0, 0], x_robot[1, 0], x_robot[2, 0])

    # jacobian w.r.t state
    def jacobian_motion_model(self, v, theta, dt):
        return np.array([
            [1, 0, -v * np.sin(theta) * dt],
            [0, 1,  v * np.cos(theta) * dt],
            [0, 0, 1]
        ])

    # jacobian w.r.t noise
    def jacobian_input_model(self, theta, dt):
        r = self.radius
        return np.array([
            [r * np.cos(theta) * dt / 2, r * np.cos(theta) * dt / 2],
            [r * np.sin(theta) * dt / 2, r * np.sin(theta) * dt / 2],
            [r * dt / self.axle_length, -r * dt / self.axle_length]
        ])

    # embed J_fx into block matrix
    def expand_jacobian_fx(self, x_slam, J_fx):
        n_poses = x_slam.shape[0] // 3
        J_full = np.eye(3 * n_poses)
        J_full[-3:, -3:] = J_fx
        return J_full

    # embed J_fw into block matrix
    def expand_jacobian_fw(self, x_slam, J_fw):
        n_poses = x_slam.shape[0] // 3
        J_full = np.zeros((3 * n_poses, 2))
        J_full[-3:, :] = J_fw
        return J_full
    
    # publish robot pose as odometry
    def publish_belief(self, xk, Pk):
        msg = rospy.Publisher("/slam/predicted_odom", PointCloud2, queue_size=1)
        odom = tf.msg.Odometry()
        odom.header.stamp = rospy.Time.now()
        odom.header.frame_id = "world_ned"
        odom.child_frame_id = "kobuki/base_footprint"
        
        odom.pose.pose.position.x = xk[0, 0]
        odom.pose.pose.position.y = xk[1, 0]
        odom.pose.pose.position.z = 0

        q = quaternion_from_euler(0, 0, xk[2, 0])
        odom.pose.pose.orientation.x = q[0]
        odom.pose.pose.orientation.y = q[1]
        odom.pose.pose.orientation.z = q[2]
        odom.pose.pose.orientation.w = q[3]

        # flatten 3x3 Pk into 6x6 pose.covariance field
        odom.pose.covariance[0] = Pk[0, 0]
        odom.pose.covariance[1] = Pk[0, 1]
        odom.pose.covariance[5] = Pk[0, 2]
        odom.pose.covariance[6] = Pk[1, 0]
        odom.pose.covariance[7] = Pk[1, 1]
        odom.pose.covariance[11] = Pk[1, 2]
        odom.pose.covariance[30] = Pk[2, 0]
        odom.pose.covariance[31] = Pk[2, 1]
        odom.pose.covariance[35] = Pk[2, 2]

        msg.publish(odom)
        rospy.loginfo("Published predicted belief.")
    
    # publish robot trajectory path
    def publish_robot_traj(self, xk):
        traj_pub = rospy.Publisher("/slam/path", tf.msg.Path, queue_size=1)
        path = tf.msg.Path()
        path.header.stamp = rospy.Time.now()
        path.header.frame_id = "world_ned"

        pose = tf.msg.PoseStamped()
        pose.header = path.header
        pose.pose.position.x = xk[0, 0]
        pose.pose.position.y = xk[1, 0]
        pose.pose.position.z = 0

        q = quaternion_from_euler(0, 0, xk[2, 0])
        pose.pose.orientation.x = q[0]
        pose.pose.orientation.y = q[1]
        pose.pose.orientation.z = q[2]
        pose.pose.orientation.w = q[3]

        path.poses.append(pose)
        traj_pub.publish(path)
        rospy.loginfo("Published robot trajectory.")


if __name__ == '__main__':
    slam = PoseBasedSlam()
    rospy.spin()
