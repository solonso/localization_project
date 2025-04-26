#!/usr/bin/env python3
"""
@file pose_manager_node.py
@brief Modular node for managing state growth (pose cloning + covariance stacking).
"""

import rospy
import numpy as np
from geometry_msgs.msg import PoseWithCovarianceStamped
from tf.transformations import euler_from_quaternion, quaternion_from_euler

class PoseManager:
    def __init__(self):
        rospy.init_node('pose_manager_node')

        self.use_dr = rospy.get_param("~enable_dr", True)  #

        self.clone_interval = rospy.get_param("~clone_interval", 10.0)
        self.last_clone_time = rospy.Time.now().to_sec()

        self.state_vector = None
        self.state_cov = None

        self.clone_pub = rospy.Publisher('/slam/cloned_pose_cov', PoseWithCovarianceStamped, queue_size=10)
        
         # Subscribers
        rospy.Subscriber('/current_pose_cov', PoseWithCovarianceStamped, self.dr_pose_callback)
        rospy.Subscriber('/ekf_prediction', PoseWithCovarianceStamped, self.ekf_pose_callback)

        rospy.loginfo("PoseManager running with clone interval = %.1f seconds", self.clone_interval)
        rospy.loginfo("PoseManager using DR poses: %s", self.use_dr)

        rospy.spin()

    def dr_pose_callback(self, msg):
        if not self.use_dr:
            rospy.loginfo_throttle(5.0, "Ignoring DR pose (enable_dr is False)")
            return
        self.pose_callback(msg)

    def ekf_pose_callback(self, msg):
        self.pose_callback(msg)

    def pose_callback(self, msg):
        t_now = rospy.Time.now().to_sec()
        if t_now - self.last_clone_time < self.clone_interval:
            return

        self.last_clone_time = t_now

        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        _, _, theta = euler_from_quaternion([q.x, q.y, q.z, q.w])
        pose_vec = np.array([[x], [y], [theta]])

        full_cov = np.array(msg.pose.covariance).reshape(6, 6)
        cov3 = full_cov[np.ix_([0,1,5],[0,1,5])]

        if self.state_vector is None:
            self.state_vector = pose_vec
            self.state_cov = cov3
        else:
            self.state_vector = np.vstack((self.state_vector, pose_vec))
            self.state_cov = np.block([
                [self.state_cov, np.zeros((self.state_cov.shape[0], 3))],
                [np.zeros((3, self.state_cov.shape[1])), cov3]
            ])
        
        # Publish the cloned pose
        n_poses = self.state_vector.shape[0] // 3
        rospy.loginfo("PoseManager: State vector now has %d poses.", n_poses)

        cloned_msg = PoseWithCovarianceStamped()
        cloned_msg.header.stamp = rospy.Time.now()
        cloned_msg.header.frame_id = "world_ned"
        cloned_msg.pose.pose.position.x = x
        cloned_msg.pose.pose.position.y = y
        cloned_msg.pose.pose.position.z = 0.0
        q_new = quaternion_from_euler(0, 0, theta)
        cloned_msg.pose.pose.orientation.x = q_new[0]
        cloned_msg.pose.pose.orientation.y = q_new[1]
        cloned_msg.pose.pose.orientation.z = q_new[2]
        cloned_msg.pose.pose.orientation.w = q_new[3]

        cov6 = np.zeros((6, 6))
        cov6[0, 0] = cov3[0, 0]
        cov6[0, 1] = cov3[0, 1]
        cov6[1, 0] = cov3[1, 0]
        cov6[1, 1] = cov3[1, 1]
        cov6[5, 5] = cov3[2, 2]
        cloned_msg.pose.covariance = cov6.flatten().tolist()

        self.clone_pub.publish(cloned_msg)
        rospy.loginfo("Published cloned pose at (%.2f, %.2f, %.2f)", x, y, theta)

if __name__ == '__main__':
    PoseManager()