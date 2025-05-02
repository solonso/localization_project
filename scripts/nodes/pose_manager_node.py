#!/usr/bin/env python3

import rospy
import numpy as np
from geometry_msgs.msg import PoseWithCovarianceStamped
from tf.transformations import euler_from_quaternion, quaternion_from_euler



# class PoseManagerNode:
#     def __init__(self):
#         rospy.init_node('pose_manager_node')

#         self.clone_interval = rospy.get_param("~clone_interval", 10.0)
#         self.last_clone_time = rospy.Time.now().to_sec()

#         self.state = PoseManagerClass()

        # self.clone_pub = rospy.Publisher('/slam/cloned_pose_cov', PoseWithCovarianceStamped, queue_size=10)
        
        # rospy.Subscriber('/aug_covar',PoseWithCovarianceStamped, self.aug_cbk)
       

        # rospy.Subscriber('/current_pose_cov', PoseWithCovarianceStamped, self.pose_callback)
        # rospy.loginfo("PoseManager running with clone interval = %.1f seconds", self.clone_interval)


    # def aug_cbk(self):
    #     if self.state.dirty:
    #         self.check_state_growth()
    #         self.state.dirty = False

    # def pose_callback(self, msg):
    #     t_now = rospy.Time.now().to_sec()
    #     if t_now - self.last_clone_time < self.clone_interval:
    #         return

    #     self.last_clone_time = t_now
    #     updated_pose, cov3 = self.state.update(msg)
    #     x, y, theta = updated_pose.flatten()

    #     self.publish_pose_vector(x, y, theta, cov3)
        
    # def publish_pose_vector(self, x, y, theta, cov3):
    #     msg = PoseWithCovarianceStamped()
    #     msg.header.stamp = rospy.Time.now()
    #     msg.header.frame_id = "world_ned"
    #     msg.pose.pose.position.x = x
    #     msg.pose.pose.position.y = y
    #     msg.pose.pose.position.z = 0.0
    #     q = quaternion_from_euler(0, 0, theta)
    #     msg.pose.pose.orientation.x = q[0]
    #     msg.pose.pose.orientation.y = q[1]
    #     msg.pose.pose.orientation.z = q[2]
    #     msg.pose.pose.orientation.w = q[3]

    #     cov6 = np.zeros((6, 6))
    #     cov6[0, 0] = cov3[0, 0]
    #     cov6[0, 1] = cov3[0, 1]
    #     cov6[1, 0] = cov3[1, 0]
    #     cov6[1, 1] = cov3[1, 1]
    #     cov6[5, 5] = cov3[2, 2]
    #     msg.pose.covariance = cov6.flatten().tolist()

    #     self.clone_pub.publish(msg)
    #     rospy.loginfo("Published cloned pose at (%.2f, %.2f, %.2f)", x, y, theta)
    
    # def check_state_growth(self):
    #     if self.state.state_vector is None:
    #         return
        
    #     pose_vec = self.state.state_vector[-3:]
    #     cov_dim = self.state.state_cov.shape[0]
    #     cov3 = self.state.state_cov[cov_dim-3:cov_dim, cov_dim-3:cov_dim]
    #     t_now = rospy.Time.now().to_sec()
    #     self.last_clone_time = t_now
    #     x, y, theta = pose_vec.flatten()
    #     self.publish_pose_vector(x, y, theta, cov3)
    #     # self.publish_marker(x, y, theta, color=(1.0, 0.0, 0.0))

    #     self.state.dirty = False


class PoseManagerClass():
    def __init__(self):
        self.state_vector = None
        self.state_cov = None
        self.dirty = False  # NEW

    # def get_current_pose_n_cov(self):
    #     msg = rospy.wait_for_message('/current_pose_cov', PoseWithCovarianceStamped)
    #     x = msg.pose.pose.position.x
    #     y = msg.pose.pose.position.y
    #     q = msg.pose.pose.orientation
    #     _, _, theta = euler_from_quaternion([q.x, q.y, q.z, q.w])
    #     pose_vec = np.array([[x], [y], [theta]])

    #     full_cov = np.array(msg.pose.covariance).reshape(6, 6)
    #     cov3 = full_cov[np.ix_([0, 1, 5], [0, 1, 5])]

    #     return np.array([[x], [y], [theta]]), cov3

    def get_current_pose_n_cov(self):
        return self.state_vector[-3:], self.state_cov[-3:, -3:]

    
    def update(self, msg):
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        _, _, theta = euler_from_quaternion([q.x, q.y, q.z, q.w])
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

    # def get_vector_msg(self):
    #     msg = PoseWithCovarianceStamped()
    #     msg.header.stamp = rospy.Time.now()
    #     msg.header.frame_id = "world_ned"
    #     msg.pose.pose.position.x = self.state_vector[-3, 0]
    #     msg.pose.pose.position.y = self.state_vector[-2, 0]
    #     msg.pose.pose.position.z = 0.0
    #     q = quaternion_from_euler(0, 0, self.state_vector[-1, 0])
    #     msg.pose.pose.orientation.x = q[0]
    #     msg.pose.pose.orientation.y = q[1]
    #     msg.pose.pose.orientation.z = q[2]
    #     msg.pose.pose.orientation.w = q[3]
    #     return msg

    # def get_cov_msg(self):
    #     msg = PoseWithCovarianceStamped()
    #     msg.header.stamp = rospy.Time.now()
    #     msg.header.frame_id = "world_ned"
    #     cov6 = np.zeros((6, 6))
    #     cov3 = self.state_cov[-3:, -3:]
    #     cov6[0, 0] = cov3[0, 0]
    #     cov6[0, 1] = cov3[0, 1]
    #     cov6[1, 0] = cov3[1, 0]
    #     cov6[1, 1] = cov3[1, 1]
    #     cov6[5, 5] = cov3[2, 2]
    #     msg.pose.covariance = cov6.flatten().tolist()
    #     return msg

if __name__ == '__main__':
    node = PoseManagerClass()
 
    