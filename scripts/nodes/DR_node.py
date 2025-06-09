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

        self.pose_cov_pub = rospy.Publisher('/current_pose_cov', PoseWithCovarianceStamped, queue_size=10)

        # Subscribers
        rospy.Subscriber('/turtlebot/joint_states', JointState, self.joint_state_cb)
        rospy.Subscriber('/imu_yaw', Float64, self.imu_yaw_cb)

        self.tf_broadcaster = tf2_ros.TransformBroadcaster()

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
        odom.header.frame_id = 'odom'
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
        tf_msg.header.frame_id = 'odom'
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
