#!/usr/bin/env python3

import rospy
import numpy as np
from std_msgs.msg import Float32MultiArray, Float64, Header
from sensor_msgs.msg import PointCloud2, JointState, PointField
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseWithCovarianceStamped
from sensor_msgs import point_cloud2 as pc2
from tf.transformations import quaternion_from_euler
from SLAM_core import SLAM
from visualize_node import Visualizer

import tf2_ros
from geometry_msgs.msg import TransformStamped

from dead_reckoning_full_core import DeadReckoningFullCore


class SLAMNode:
    def __init__(self):
        rospy.init_node("slam_node")

        # SLAM core and visualization
        self.slam = SLAM(max_poses=rospy.get_param("~max_poses", 11))
        self.visualize = Visualizer(init_node=False)

        # Prediction state
        self.latest_joint_state = None
        self.latest_imu_yaw = None
        self.latest_imu_time = None

        # Subscribers
        rospy.Subscriber("/final_scan", PointCloud2, self.scan_cbk)
        # rospy.Subscriber("/slam/icp_result", Float32MultiArray, self.icp_result_cb)
        rospy.Subscriber("/turtlebot/joint_states", JointState, self.joint_state_cb)
        rospy.Subscriber("/imu_yaw", Float64, self.imu_yaw_cb)

        # Publishers
        self.scan_pub_prev = rospy.Publisher("/slam/scan_prev", PointCloud2, queue_size=1)
        self.scan_pub_curr = rospy.Publisher("/slam/scan_curr", PointCloud2, queue_size=1)
        self.corrected_pose_pub = rospy.Publisher("/slam/pose_corrected", Odometry, queue_size=1)
        self.vis_aug_cov = rospy.Publisher("/scan_pose_cov", PoseWithCovarianceStamped, queue_size=1)
        self.vis_updated_cov = rospy.Publisher("/slam/updated_cov", PoseWithCovarianceStamped, queue_size=1)
        self.pose_cov_pub = rospy.Publisher("/current_pose_cov", PoseWithCovarianceStamped, queue_size=1)
        self.aligned_pub = rospy.Publisher("/slam/scan_icp_aligned", PointCloud2, queue_size=1)
        self.imu_update_pub = rospy.Publisher("/slam/imu_update", PoseWithCovarianceStamped, queue_size=1)

        # Timers
        # rospy.Timer(rospy.Duration(2), self.predict_and_update_cb)  # 10 Hz
        rospy.Timer(rospy.Duration(2), self.imu_update_cb)


        ############
        # Dead Reckoning Core (moved from DR_node.py)
        self.dr_core = DeadReckoningFullCore(
            wheel_radius=rospy.get_param("~wheel_radius", 0.033),
            wheel_base=rospy.get_param("~wheel_base", 0.23),
            use_imu=rospy.get_param("~use_imu", True)
        )

        # TF Broadcaster (moved from DR_node.py)
        self.tf_broadcaster = tf2_ros.TransformBroadcaster()


    def predict_and_update_cb(self, event):
        if self.latest_joint_state is None:
            return

        pose_vec, cov = self.slam.predict_computation(self.latest_joint_state, self.latest_imu_yaw)
        x, y, theta = pose_vec.flatten()

        # Publish DR TF and Odometry
        self.publish_dr_odometry(x, y, theta, cov)
        self.publish_dr_tf(x, y, theta)

        use_pred = rospy.get_param("/visualize_dr_cov", True)
        if use_pred:
            self.publish_pose_cov(pose_vec, cov)

        # Do IMU update if recent
        if self.latest_imu_yaw is not None:
            if rospy.Time.now() - self.latest_imu_time < rospy.Duration(0.2):
                noisy_imu = self.latest_imu_yaw.data
                success = self.slam.update_with_imu(noisy_imu)
                if success:
                    pose_vec, cov = self.slam.get_current_pose_n_cov()
                    self.imu_update_pub.publish(self._build_cov_msg(pose_vec.flatten(), cov))

    # def imu_yaw_cb(self, msg):
    #     self.latest_imu_yaw = msg   #noise
    #     self.latest_imu_time = rospy.Time.now()

    def predict_and_publish(self):
        if self.latest_joint_state is None:
            return

        pose_vec, cov = self.slam.predict_computation(self.latest_joint_state, self.latest_imu_yaw)
        x, y, theta = pose_vec.flatten()

        self.publish_dr_odometry(x, y, theta, cov)
        self.publish_dr_tf(x, y, theta)
        self.publish_pose_cov(pose_vec, cov)


    def imu_update_cb(self, event):
        if self.latest_joint_state is None:
            return

        pose_vec, cov = self.slam.predict_computation(self.latest_joint_state, self.latest_imu_yaw)
        x, y, theta = pose_vec.flatten()

        self.publish_dr_odometry(x, y, theta, cov)
        self.publish_dr_tf(x, y, theta)

        use_pred = rospy.get_param("/visualize_dr_cov", True)
        if use_pred:
            self.publish_pose_cov(pose_vec, cov)

        if self.latest_imu_yaw is not None:
            if rospy.Time.now() - self.latest_imu_time < rospy.Duration(0.2):
                noisy_imu = self.latest_imu_yaw.data
                success = self.slam.update_with_imu(noisy_imu)
                if success:
                    pose_vec, cov = self.slam.get_current_pose_n_cov()
                    self.imu_update_pub.publish(self._build_cov_msg(pose_vec.flatten(), cov))
                     # 🔁 Reset DR state here
                    self.slam.dr_core.reset_to(*pose_vec.flatten(), cov)



    def imu_yaw_cb(self, msg):
        self.latest_imu_yaw = msg
        self.latest_imu_time = rospy.Time.now()
        self.dr_core.process_imu_yaw(msg)
    
    # def update_dead_reckoning_pose(self):
    #     x, y, theta, P = self.dr_core.update_internal_state(mode='simple')

    #     self.publish_dr_odometry(x, y, theta, P)
    #     self.publish_dr_tf(x, y, theta)
    #     self.publish_pose_covariance(x, y, theta, P)



    # def joint_state_cb(self, msg):
    #     self.latest_joint_state = msg



    def joint_state_cb(self, msg):
        self.latest_joint_state = msg
        self.predict_and_publish()
       
        # self.dr_core.process_joint_state(msg)
        # self.update_dead_reckoning_pose()
    def displacement_guess(self, xk, mapped_scan_pose):
        """
        This function computes the displacement between the current pose and the pose at which the scan was taken

        :param xk: the current pose
        :type xk: numpy array of shape (3,1)
        :param mapped_scan_pose: the scan to be registered
        :type mapped_scan_pose: numpy array of shape (3,n)
        :return: the displacement between the current pose and the pose at which the scan was taken
        :rtype: numpy array of shape (3,1)
        """
        
        # replace these transformations with the transformation from which the scans were taken
        invertedTransform = np.array([[np.cos(xk[2,0]), np.sin(xk[2,0]), 0, -xk[0,0]*np.cos(xk[2,0]) - xk[1,0]*np.sin(xk[2,0])], 
                       [-np.sin(xk[2,0]), np.cos(xk[2,0]), 0, xk[0,0]*np.sin(xk[2,0]) - xk[1,0]*np.cos(xk[2,0])], 
                       [0, 0, 1, 0],
                       [0, 0, 0, 1]])
        
        scanA = np.vstack((mapped_scan_pose, [1]))
        scanA[2,0] = 0

        theta = -xk[2,0] + mapped_scan_pose[2,0]

        # Left-multiply the augmented array by the homogeneous matrix
        transformed_array = np.dot(invertedTransform, scanA)

        # Select all rows and all but the last column
        transformed_array = transformed_array[:-1, :]

        result = np.array([[np.cos(theta), -np.sin(theta), 0, transformed_array[0,0]], 
                       [np.sin(theta), np.cos(theta), 0, transformed_array[1,0]], 
                       [0, 0, 1, 0],
                       [0, 0, 0, 1]])

        return result

    def scan_cbk(self, msg):
        ######################################AUGMENTATION################################################
        updated, pose_cov = self.slam.augment_scan(msg) #augument state vector & save scans in scan buffer
        pose, cov = pose_cov[0:3], pose_cov[-1]
        self.publish_pose_with_cov(pose, cov)
        if updated:
            prev, curr = self.slam.get_scan_pair()
            self.publish_scans(prev, curr)
        #################################################################################################
        ##########################################ICP####################################################
            prev_cloud_np, prev_pose = self.slam.scan_buffer.get(-2)
            curr_cloud_np, curr_pose = self.slam.scan_buffer.get(-1)

            T_prev = self.slam.pose_to_transform_matrix(*prev_pose.flatten())
            T_curr = self.slam.pose_to_transform_matrix(*curr_pose.flatten())

            T_rel = np.linalg.inv(T_prev) @ T_curr
            # T_rel = self.displacement_guess(prev_pose,curr_pose)
            curr_in_prev = self.slam.transform_point_cloud(curr_cloud_np, T_rel)

            zr, fitness, aligned_cloud = self.slam.icp_reg(curr_in_prev, prev_cloud_np,T_rel)

            if fitness >0.75:
                # zr,fitness,aligned_cloud =self.slam.icp_reg(self.slam.scan_buffer.get(-1)[0],self.slam.scan_buffer.get(-2)[0])
                self.publish_aligned_cloud(aligned_cloud)
                NxK,NPk = self.slam.scan_update(zp=zr)
                self.publish_updated_pose_with_cov(NxK,NPk)
                # 🔁 Reset DR state to corrected pose
                self.slam.dr_core.reset_to(*NxK, NPk)
        #################################################################################################

    # def icp_result_cb(self, msg):
    #     updated, corrected_pose,corrected_cov = self.slam.process_icp_result(msg) # msg-> 70% overlapping aligned scan
    #     if updated:
    #         self.publish_pose_with_cov(corrected_pose, corrected_cov)
    def publish_aligned_cloud(self, cloud_np):
        header = Header()
        header.stamp = rospy.Time.now()
        header.frame_id = "world_ned"
        fields = [
            PointField('x', 0, PointField.FLOAT32, 1),
            PointField('y', 4, PointField.FLOAT32, 1),
            PointField('z', 8, PointField.FLOAT32, 1)
        ]
        cloud_msg = pc2.create_cloud(header, fields, cloud_np.tolist())
        self.aligned_pub.publish(cloud_msg)

    def publish_corrected_pose(self, pose):
        odom = Odometry()
        odom.header.stamp = rospy.Time.now()
        odom.header.frame_id = "odom"
        odom.child_frame_id = "turtlebot/base_footprint"
        odom.pose.pose.position.x = pose[0]
        odom.pose.pose.position.y = pose[1]
        odom.pose.pose.position.z = 0.0
        q = quaternion_from_euler(0, 0, pose[2])
        odom.pose.pose.orientation.x = q[0]
        odom.pose.pose.orientation.y = q[1]
        odom.pose.pose.orientation.z = q[2]
        odom.pose.pose.orientation.w = q[3]
        self.corrected_pose_pub.publish(odom)

    def publish_pose_with_cov(self, pose, cov):
        msg = self._build_cov_msg(pose, cov)
        self.vis_aug_cov.publish(msg)
    
    def publish_updated_pose_with_cov(self, pose, cov):
        msg = self._build_cov_msg(pose, cov)
        self.vis_updated_cov.publish(msg)

    def publish_pose_cov(self, pose_vec, cov):
        msg = self._build_cov_msg(pose_vec.flatten(), cov)
        self.pose_cov_pub.publish(msg)
        rospy.loginfo("Published /current_pose_cov")
        rospy.loginfo("Published red DR prediction")


    def _build_cov_msg(self, pose, cov):
        msg = PoseWithCovarianceStamped()
        msg.header.stamp = rospy.Time.now()
        msg.header.frame_id = "odom"
        x, y, theta = pose
        msg.pose.pose.position.x = x
        msg.pose.pose.position.y = y
        q = quaternion_from_euler(0, 0, theta)
        msg.pose.pose.orientation.x = q[0]
        msg.pose.pose.orientation.y = q[1]
        msg.pose.pose.orientation.z = q[2]
        msg.pose.pose.orientation.w = q[3]
        cov6 = np.zeros((6, 6))
        cov6[0, 0] = cov[0, 0]
        cov6[1, 1] = cov[1, 1]
        cov6[5, 5] = cov[2, 2]
        msg.pose.covariance = cov6.flatten().tolist()
        return msg

    def publish_scans(self, scan1, scan2, frame="odom"):
        def make_cloud(points):
            header = Header(stamp=rospy.Time.now(), frame_id=frame)
            fields = [
                PointField('x', 0, PointField.FLOAT32, 1),
                PointField('y', 4, PointField.FLOAT32, 1),
                PointField('z', 8, PointField.FLOAT32, 1)
            ]
            return pc2.create_cloud(header, fields, points)

        self.scan_pub_prev.publish(make_cloud(scan1.tolist()))
        self.scan_pub_curr.publish(make_cloud(scan2.tolist()))

    def publish_dr_odometry(self, x, y, theta, P):
        odom = Odometry()
        odom.header.stamp = rospy.Time.now()
        odom.header.frame_id = "odom"
        odom.child_frame_id = "turtlebot/kobuki/base_footprint"
        odom.pose.pose.position.x = x
        odom.pose.pose.position.y = y
        odom.pose.pose.position.z = 0.0

        q = quaternion_from_euler(0, 0, theta)
        odom.pose.pose.orientation.x = q[0]
        odom.pose.pose.orientation.y = q[1]
        odom.pose.pose.orientation.z = q[2]
        odom.pose.pose.orientation.w = q[3]

        pose_cov = np.zeros((6, 6))
        pose_cov[0, 0] = P[0, 0]
        pose_cov[1, 1] = P[1, 1]
        pose_cov[5, 5] = P[2, 2]
        odom.pose.covariance = pose_cov.flatten().tolist()

        odom.twist.twist.linear.x = 0.0
        odom.twist.twist.angular.z = 0.0
        odom.twist.covariance = np.zeros(36).tolist()

        self.corrected_pose_pub.publish(odom)

    def publish_dr_tf(self, x, y, theta):
        tf_msg = TransformStamped()
        tf_msg.header.stamp = rospy.Time.now()
        tf_msg.header.frame_id = 'odom'
        tf_msg.child_frame_id = 'turtlebot/kobuki/base_footprint'
        tf_msg.transform.translation.x = x
        tf_msg.transform.translation.y = y
        tf_msg.transform.translation.z = 0.0

        q = quaternion_from_euler(0, 0, theta)
        tf_msg.transform.rotation.x = q[0]
        tf_msg.transform.rotation.y = q[1]
        tf_msg.transform.rotation.z = q[2]
        tf_msg.transform.rotation.w = q[3]

        self.tf_broadcaster.sendTransform(tf_msg)
    
    def publish_pose_covariance(self, x, y, theta, P):
        msg = PoseWithCovarianceStamped()
        msg.header.stamp = rospy.Time.now()
        msg.header.frame_id = 'world_ned'
        msg.pose.pose.position.x = x
        msg.pose.pose.position.y = y
        msg.pose.pose.position.z = 0.0

        q = quaternion_from_euler(0, 0, theta)
        msg.pose.pose.orientation.x = q[0]
        msg.pose.pose.orientation.y = q[1]
        msg.pose.pose.orientation.z = q[2]
        msg.pose.pose.orientation.w = q[3]

        cov = np.zeros((6, 6))
        cov[0, 0] = P[0, 0]
        cov[1, 1] = P[1, 1]
        cov[5, 5] = P[2, 2]
        msg.pose.covariance = cov.flatten().tolist()

        self.pose_cov_pub.publish(msg)




if __name__ == "__main__":
    SLAMNode()
    rospy.spin()
