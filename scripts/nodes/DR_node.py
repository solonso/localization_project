#!/usr/bin/env python3

import rospy
import tf
import tf2_ros
import numpy as np

from nav_msgs.msg import Odometry
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64
from geometry_msgs.msg import PoseWithCovarianceStamped, TransformStamped
from dead_reckoning_full_core import DeadReckoningFullCore

class DeadReckoningNode:
    def __init__(self):
        rospy.init_node('dead_reckoning_node', anonymous=False)

        # Create computation core
        self.dr_core = DeadReckoningFullCore(
            wheel_radius=rospy.get_param("~wheel_radius", 0.033),
            wheel_base=rospy.get_param("~wheel_base", 0.23),
            use_imu=rospy.get_param("~use_imu", True)
        )

        # Publishers
        self.odom_pub = rospy.Publisher('turtlebot/kobuki/base_footprint', Odometry, queue_size=10)
        self.tf_broadcaster = tf2_ros.TransformBroadcaster()
        self.pose_cov_pub = rospy.Publisher('/current_pose_cov', PoseWithCovarianceStamped, queue_size=10)

        # Subscribers
        rospy.Subscriber('/turtlebot/joint_states', JointState, self.joint_state_cb)
        rospy.Subscriber('/imu_yaw', Float64, self.imu_yaw_cb)

    def imu_yaw_cb(self, msg):
        """Callback to receive IMU yaw angle."""
        self.dr_core.process_imu_yaw(msg)

    def joint_state_cb(self, msg):
        """Callback to receive wheel velocities."""
        self.dr_core.process_joint_state(msg)
        x, y, theta, P = self.dr_core.update_internal_state(mode='simple')

        self.publish_odometry(x, y, theta, P)

    def publish_odometry(self, x, y, theta, P):
        """Publish Odometry, TF, and PoseWithCovariance."""
        t = rospy.Time.now()

        # Odometry Message
        odom = Odometry()
        odom.header.stamp = t
        odom.header.frame_id = 'world_ned'
        odom.child_frame_id = 'turtlebot/kobuki/base_footprint'

        odom.pose.pose.position.x = x
        odom.pose.pose.position.y = y
        odom.pose.pose.position.z = 0.0

        pose_cov = np.zeros((6, 6))
        pose_cov[0, 0] = P[0, 0]
        pose_cov[1, 1] = P[1, 1]
        pose_cov[5, 5] = P[2, 2]
        odom.pose.covariance = pose_cov.flatten().tolist()

        q = tf.transformations.quaternion_from_euler(0, 0, theta)
        odom.pose.pose.orientation.x = q[0]
        odom.pose.pose.orientation.y = q[1]
        odom.pose.pose.orientation.z = q[2]
        odom.pose.pose.orientation.w = q[3]

        odom.twist.twist.linear.x = 0.0
        odom.twist.twist.angular.z = 0.0
        odom.twist.covariance = np.zeros(36).tolist()

        self.odom_pub.publish(odom)

        # TF Broadcast
        tf_msg = TransformStamped()
        tf_msg.header.stamp = t
        tf_msg.header.frame_id = 'world_ned'
        tf_msg.child_frame_id = 'turtlebot/kobuki/base_link'

        tf_msg.transform.translation.x = x
        tf_msg.transform.translation.y = y
        tf_msg.transform.translation.z = 0.0

        tf_msg.transform.rotation.x = q[0]
        tf_msg.transform.rotation.y = q[1]
        tf_msg.transform.rotation.z = q[2]
        tf_msg.transform.rotation.w = q[3]

        self.tf_broadcaster.sendTransform(tf_msg)

        # PoseWithCovarianceStamped Message
        pose_cov_msg = PoseWithCovarianceStamped()
        pose_cov_msg.header.stamp = t
        pose_cov_msg.header.frame_id = 'world_ned'
        pose_cov_msg.pose.pose = odom.pose.pose
        pose_cov_msg.pose.covariance = odom.pose.covariance

        self.pose_cov_pub.publish(pose_cov_msg)

if __name__ == '__main__':
    node = DeadReckoningNode()
    rospy.spin()



# #!/usr/bin/env python3
# """
# @file DR.py
# @brief Main node that integrates all submodules (IMU, ICP, EKF, etc.) to perform dead-reckoning SLAM.

# This script coordinates:
# - Subscribing to sensor data (joint_states, IMU, point clouds)
# - Running ICP and EKF predictions/corrections
# - Managing poses through PoseManager
# - Publishing final poses/markers via the Visualizer

# Usage:
#     rosrun your_package DR.py
# """

# import rospy
# import math
# import numpy as np

# from geometry_msgs.msg import Twist, TransformStamped
# from nav_msgs.msg import Odometry
# from sensor_msgs.msg import JointState
# from std_msgs.msg import Float64
# from tf.transformations import quaternion_from_euler
# import tf2_ros

# from geometry_msgs.msg import PoseWithCovarianceStamped # for pose covariance


# class DeadReckoning:
#     def __init__(self):
#         rospy.init_node('dead_reckoning_node', anonymous=False)

#         # Robot parameters with bias injection
#         self.wheel_radius = rospy.get_param("~wheel_radius", 0.033)
#         self.wheel_base = rospy.get_param("~wheel_base", 0.23)
#         self.use_imu = rospy.get_param("~use_imu", True)

#         # Publishers
#         self.odom_pub = rospy.Publisher('turtlebot/kobuki/base_footprint', Odometry, queue_size=10)
#         self.tf_broadcaster = tf2_ros.TransformBroadcaster()
#         self.pose_cov_pub = rospy.Publisher('/current_pose_cov', PoseWithCovarianceStamped, queue_size=10) # for pose covariance
        
#         #Scan
#         rospy.set_param("/scan_mode", False)

#         # State
#         self.x = 0.0
#         self.y = 0.0
#         self.theta = 0.0
#         self.prev_t = rospy.Time.now()

#         # Covariance matrix
#         self.P = np.eye(3) * 1e-3

#         # Process noise
#         self.Q = np.diag([0.0001, 0.0001, 0.0005])

#         # Subscribers
#         rospy.Subscriber('/turtlebot/joint_states', JointState, self.joint_state_cb)
#         rospy.Subscriber('/imu_yaw', Float64, self.fused_yaw_cb)

        
#     def fused_yaw_cb(self, msg):
#         if self.use_imu:
#             self.theta = msg.data

#     def joint_state_cb(self, msg):
#         t = rospy.Time.now()
#         dt = (t - self.prev_t).to_sec()
#         self.prev_t = t

#         left_wheel_vel = 0.0
#         right_wheel_vel = 0.0

#         for i, name in enumerate(msg.name):
#             if name == 'turtlebot/kobuki/wheel_left_joint':
#                 left_wheel_vel = msg.velocity[i]
#             elif name == 'turtlebot/kobuki/wheel_right_joint':
#                 right_wheel_vel = msg.velocity[i]

#         linear_vel = (left_wheel_vel + right_wheel_vel) * self.wheel_radius / 2.0
#         angular_vel = (right_wheel_vel - left_wheel_vel) * self.wheel_radius / self.wheel_base

#         if not self.use_imu:
#             self.theta += angular_vel * dt
#             self.theta = math.atan2(math.sin(self.theta), math.cos(self.theta))

#         self.update(linear_vel, angular_vel, dt)

#         odom = Odometry()
#         odom.header.stamp = t
#         odom.header.frame_id = 'world_ned'
#         odom.child_frame_id = 'turtlebot/kobuki/base_footprint'

#         odom.pose.pose.position.x = self.x
#         odom.pose.pose.position.y = self.y
#         odom.pose.pose.position.z = 0.0

#         pose_cov = np.zeros((6, 6))
#         pose_cov[0, 0] = self.P[0, 0]
#         pose_cov[1, 1] = self.P[1, 1]
#         pose_cov[5, 5] = self.P[2, 2]
#         odom.pose.covariance = pose_cov.flatten().tolist()

#         q = quaternion_from_euler(0, 0, self.theta)
#         odom.pose.pose.orientation.x = q[0]
#         odom.pose.pose.orientation.y = q[1]
#         odom.pose.pose.orientation.z = q[2]
#         odom.pose.pose.orientation.w = q[3]

#         odom.twist.twist.linear.x = linear_vel
#         odom.twist.twist.angular.z = angular_vel

#         twist_cov = np.zeros((6, 6))
#         twist_cov[0, 0] = 0.01
#         twist_cov[5, 5] = 0.03
#         odom.twist.covariance = twist_cov.flatten().tolist()

#         self.odom_pub.publish(odom)

#         tf_msg = TransformStamped()
#         tf_msg.header.stamp = t
#         tf_msg.header.frame_id = 'world_ned'
#         tf_msg.child_frame_id = 'turtlebot/kobuki/base_link'

#         tf_msg.transform.translation.x = self.x
#         tf_msg.transform.translation.y = self.y
#         tf_msg.transform.translation.z = 0.0

#         tf_msg.transform.rotation.x = q[0]
#         tf_msg.transform.rotation.y = q[1]
#         tf_msg.transform.rotation.z = q[2]
#         tf_msg.transform.rotation.w = q[3]

#         self.tf_broadcaster.sendTransform(tf_msg)

#         # Publish pose covariance
#         pose_cov_msg = PoseWithCovarianceStamped()
#         pose_cov_msg.header.stamp = t
#         pose_cov_msg.header.frame_id = 'world_ned'
#         pose_cov_msg.pose.pose = odom.pose.pose
#         pose_cov_msg.pose.covariance = odom.pose.covariance
        
#         self.pose_cov_pub.publish(pose_cov_msg)


#     def move_in_circle(self):
#         cmd_pub = rospy.Publisher('/turtlebot/kobuki/commands/velocity', Twist, queue_size=10)
#         rate = rospy.Rate(10)

#         cmd = Twist()
#         cmd.linear.x = 0.2
#         cmd.angular.z = 0.2

#         while not rospy.is_shutdown():
#             # print(rospy.get_param('/scan_mode'))
#             if rospy.get_param('/scan_mode')==False:
#                 cmd_pub.publish(cmd)
#                 rate.sleep()

#     def update(self, v, w, dt):
#         self.x += v * dt * math.cos(self.theta)
#         self.y += v * dt * math.sin(self.theta)

#         Fx = np.array([
#             [1, 0, -v * dt * math.sin(self.theta)],
#             [0, 1,  v * dt * math.cos(self.theta)],
#             [0, 0, 1]
#         ])

#         self.P = Fx @ self.P @ Fx.T + self.Q

# if __name__ == '__main__':
#     node = DeadReckoning()
#     # try:
#         # node.move_in_circle()
#     # except rospy.ROSInterruptException:
#     #     pass
#     rospy.spin()