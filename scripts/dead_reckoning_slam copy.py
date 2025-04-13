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

    def fused_yaw_cb(self, msg):
        if self.use_imu:
            self.theta = msg.data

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
            self.state_vector = np.vstack((self.state_vector, pose))
            self.state_cov = np.block([
                [self.state_cov, np.zeros((self.state_cov.shape[0], 3))],
                [np.zeros((3, self.state_cov.shape[1])), self.P]
            ])
            self.publish_cloned_pose(pose, self.cloned_pose_id)
            self.publish_covariance_ellipse(pose, self.P, self.cloned_pose_id)
            rospy.loginfo("Cloned pose #%d", self.cloned_pose_id)
            self.cloned_pose_id += 1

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

if __name__ == '__main__':
    node = DeadReckoning()
    rospy.spin()
