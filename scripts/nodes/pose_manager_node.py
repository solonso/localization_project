#!/usr/bin/env python3

import rospy
import numpy as np
from geometry_msgs.msg import PoseWithCovarianceStamped
from tf.transformations import euler_from_quaternion, quaternion_from_euler


class PoseManagerClass():
    def __init__(self):
        self.state_vector = None
        self.state_cov = None
        self.dirty = False  # NEW

    def get_current_pose_n_cov(self):
        msg = rospy.wait_for_message('/current_pose_cov', PoseWithCovarianceStamped)
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        _, _, theta = euler_from_quaternion([q.x, q.y, q.z, q.w])
        theta = np.arctan2(np.sin(theta), np.cos(theta))
        pose_vec = np.array([[x], [y], [theta]])

        full_cov = np.array(msg.pose.covariance).reshape(6, 6)
        cov3 = full_cov[np.ix_([0, 1, 5], [0, 1, 5])]

        return np.array([[x], [y], [theta]]), cov3

    
    def update(self, msg):
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        _, _, theta = euler_from_quaternion([q.x, q.y, q.z, q.w])
        theta = np.arctan2(np.sin(theta), np.cos(theta))
        pose_vec = np.array([[x], [y], [theta]])

        full_cov = np.array(msg.pose.covariance).reshape(6, 6)
        cov3 = full_cov[np.ix_([0, 1, 5], [0, 1, 5])]

        if self.state_vector is None:
            self.state_vector = pose_vec
            self.state_cov = cov3
        else:
            self.state_vector = np.vstack((self.state_vector, pose_vec))
            self.state_cov = np.block([
                [self.state_cov, np.zeros((self.state_cov.shape[0], 3))],
                [np.zeros((3, self.state_cov.shape[1])), cov3]
            ])

        return pose_vec, cov3
    
    def augment_state(self, pose_vec, cov):
        if self.state_vector is None:
            self.state_vector = pose_vec
            self.state_cov = cov
        else:
            self.state_vector = np.vstack((self.state_vector, pose_vec))
            self.state_cov = np.block([
                [self.state_cov, np.zeros((self.state_cov.shape[0], 3))],
                [np.zeros((3, self.state_cov.shape[1])), cov]
            ])
          
        self.dirty = True  # Mark as needing visualization

if __name__ == '__main__':
    node = PoseManagerClass()
 
    