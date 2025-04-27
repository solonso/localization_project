#!/usr/bin/env python3

import rospy
import numpy as np
import tf2_ros

from sensor_msgs.msg import PointCloud2, JointState
from geometry_msgs.msg import PoseWithCovarianceStamped, PoseArray
from std_msgs.msg import Float32MultiArray, Float64
from nav_msgs.msg import Odometry
from sensor_msgs import point_cloud2 as pc2
from tf.transformations import euler_from_quaternion, quaternion_from_euler
# from geometry_msgs.msg import Header, PointField
from std_msgs.msg import Header
from sensor_msgs.msg import PointField
from scan_buffer import ScanBuffer
from SLAM_core import SLAM

class SLAMNode:
    def __init__(self):
        rospy.init_node("slam_node")

        # SLAM computation engine
        self.slam = SLAM(max_poses=rospy.get_param("~max_poses", 11))

        # Communication
        rospy.Subscriber("/final_scan", PointCloud2, self.cloud_cb)
        rospy.Subscriber("/slam/icp_result", Float32MultiArray, self.icp_result_cb)

        self.scan_pub_prev = rospy.Publisher("/slam/scan_prev", PointCloud2, queue_size=1)
        self.scan_pub_curr = rospy.Publisher("/slam/scan_curr", PointCloud2, queue_size=1)
        self.corrected_pose_pub = rospy.Publisher("/slam/pose_corrected", Odometry, queue_size=1)
        self.vis_aug_cov = rospy.Publisher("/scan_pose_cov", PoseWithCovarianceStamped, queue_size=1)

        # NEW for Dead Reckoning integration
        rospy.Subscriber("/turtlebot/joint_states", JointState, self.joint_state_cb)
        rospy.Subscriber("/imu_yaw", Float64, self.imu_yaw_cb)
        self.pose_cov_pub = rospy.Publisher('/current_pose_cov', PoseWithCovarianceStamped, queue_size=1)

        self.latest_joint_state = None
        self.latest_imu_yaw = None

        self.timer = rospy.Timer(rospy.Duration(0.1), self.timer_cb)  # 10 Hz prediction timer

    def cloud_cb(self, msg):
        updated, pose_cov = self.slam.handle_scan(msg)
        pose, cov = pose_cov[0:3], pose_cov[-1]
        self.publish_pose_with_cov(pose, cov)
        if updated:
            prev, curr = self.slam.get_scan_pair()
            self.publish_scans(prev, curr)

    def icp_result_cb(self, msg):
        updated, corrected_pose = self.slam.process_icp_result(msg)
        if updated:
            self.publish_corrected_pose(corrected_pose)

    def publish_scans(self, scan1, scan2, frame="world_ned"):
        def make_cloud(data):
            header = Header()
            header.stamp = rospy.Time.now()
            header.frame_id = frame
            fields = [
                PointField('x', 0, PointField.FLOAT32, 1),
                PointField('y', 4, PointField.FLOAT32, 1),
                PointField('z', 8, PointField.FLOAT32, 1)
            ]
            return pc2.create_cloud(header, fields, data)

        self.scan_pub_prev.publish(make_cloud(scan1.tolist()))
        self.scan_pub_curr.publish(make_cloud(scan2.tolist()))

    def publish_corrected_pose(self, pose):
        pose_msg = Odometry()
        pose_msg.header = Header()
        pose_msg.header.stamp = rospy.Time.now()
        pose_msg.header.frame_id = "world_ned"
        pose_msg.child_frame_id = "turtlebot/base_link"
        pose_msg.pose.pose.position.x = pose[0]
        pose_msg.pose.pose.position.y = pose[1]
        pose_msg.pose.pose.position.z = 0.0
        q = quaternion_from_euler(0, 0, pose[2])
        pose_msg.pose.pose.orientation.x = q[0]
        pose_msg.pose.pose.orientation.y = q[1]
        pose_msg.pose.pose.orientation.z = q[2]
        pose_msg.pose.pose.orientation.w = q[3]
        self.corrected_pose_pub.publish(pose_msg)

    def publish_pose_with_cov(self, pose, cov):
        t = rospy.Time.now()

        q = quaternion_from_euler(0, 0, pose[2])  # theta from pose

        pose_cov = np.zeros((6, 6))
        pose_cov[0, 0] = cov[0, 0]
        pose_cov[1, 1] = cov[1, 1]
        pose_cov[5, 5] = cov[2, 2]

        pose_cov_msg = PoseWithCovarianceStamped()
        pose_cov_msg.header.stamp = t
        pose_cov_msg.header.frame_id = 'world_ned'
        pose_cov_msg.pose.pose.position.x = pose[0]
        pose_cov_msg.pose.pose.position.y = pose[1]
        pose_cov_msg.pose.pose.position.z = 0.0
        pose_cov_msg.pose.pose.orientation.x = q[0]
        pose_cov_msg.pose.pose.orientation.y = q[1]
        pose_cov_msg.pose.pose.orientation.z = q[2]
        pose_cov_msg.pose.pose.orientation.w = q[3]
        pose_cov_msg.pose.covariance = pose_cov.flatten().tolist()

        self.vis_aug_cov.publish(pose_cov_msg)

    # ----------- New for Prediction from Wheel Odometry -----------

    def joint_state_cb(self, msg):
        self.latest_joint_state = msg

    def imu_yaw_cb(self, msg):
        self.latest_imu_yaw = msg

    def timer_cb(self, event):
        if self.latest_joint_state is None:
            return

        pose_vec, cov = self.slam.predict(self.latest_joint_state, self.latest_imu_yaw)

        use_current_pose_from_dr = rospy.get_param("/use_current_pose_from_dr", True)

        if not use_current_pose_from_dr:
            self.publish_pose_cov_to_topic(pose_vec, cov)

    def publish_pose_cov_to_topic(self, pose_vec, cov):
        msg = PoseWithCovarianceStamped()
        msg.header.stamp = rospy.Time.now()
        msg.header.frame_id = 'world_ned'

        x, y, theta = pose_vec.flatten()
        msg.pose.pose.position.x = x
        msg.pose.pose.position.y = y
        msg.pose.pose.position.z = 0.0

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

        self.pose_cov_pub.publish(msg)
        rospy.loginfo("SLAM Node published /current_pose_cov based on full Jacobians.")

if __name__ == '__main__':
    SLAMNode()
    rospy.spin()


# #!/usr/bin/env python3

# import rospy
# import numpy as np
# from sensor_msgs.msg import PointCloud2
# from geometry_msgs.msg import PoseWithCovarianceStamped
# from geometry_msgs.msg import PoseArray
# from std_msgs.msg import Float32MultiArray
# from sensor_msgs import point_cloud2 as pc2
# from tf.transformations import euler_from_quaternion, quaternion_from_euler
# from nav_msgs.msg import Odometry
# from std_msgs.msg import Header
# from sensor_msgs.msg import PointField
# from scan_buffer import ScanBuffer
# from SLAM_core import SLAM

# class SLAMNode:
#     def __init__(self):
#         rospy.init_node("slam_node")

#         # SLAM computation engine
#         self.slam = SLAM(max_poses=rospy.get_param("~max_poses", 11))

#         # Communication
#         # rospy.Subscriber("/slam/cloned_pose_cov", PoseWithCovarianceStamped, self.pose_cb)
#         rospy.Subscriber("/final_scan", PointCloud2, self.cloud_cb)
#         rospy.Subscriber("/slam/icp_result", Float32MultiArray, self.icp_result_cb)

#         self.scan_pub_prev = rospy.Publisher("/slam/scan_prev", PointCloud2, queue_size=1)
#         self.scan_pub_curr = rospy.Publisher("/slam/scan_curr", PointCloud2, queue_size=1)
#         self.corrected_pose_pub = rospy.Publisher("/slam/pose_corrected", Odometry, queue_size=1)
#         self.vis_aug_cov = rospy.Publisher("/scan_pose_cov",PoseWithCovarianceStamped, queue_size=1)
       
#     # def pose_cb(self, msg):
#     #     self.slam.update_latest_pose(msg)

#     def cloud_cb(self, msg):
#         updated,pose_cov = self.slam.handle_scan(msg)
#         pose,cov = pose_cov[0:3],pose_cov[-1]
#         self.publish_pose_with_cov( pose,cov)
#         if updated:
#             prev, curr = self.slam.get_scan_pair()
#             self.publish_scans(prev, curr)

#     def icp_result_cb(self, msg):
#         updated, corrected_pose = self.slam.process_icp_result(msg)
#         if updated:
#             self.publish_corrected_pose(corrected_pose)

#     def publish_scans(self, scan1, scan2, frame="world_ned"):
#         def make_cloud(data):
#             header = Header()
#             header.stamp = rospy.Time.now()
#             header.frame_id = frame
#             fields = [
#                 PointField('x', 0, PointField.FLOAT32, 1),
#                 PointField('y', 4, PointField.FLOAT32, 1),
#                 PointField('z', 8, PointField.FLOAT32, 1)
#             ]
#             return pc2.create_cloud(header, fields, data)

#         self.scan_pub_prev.publish(make_cloud(scan1.tolist()))
#         self.scan_pub_curr.publish(make_cloud(scan2.tolist()))

#     def publish_corrected_pose(self, pose):
#         pose_msg = Odometry()
#         pose_msg.header = Header()
#         pose_msg.header.stamp = rospy.Time.now()
#         pose_msg.header.frame_id = "world_ned"
#         pose_msg.child_frame_id = "turtlebot/base_link"
#         pose_msg.pose.pose.position.x = pose[0]
#         pose_msg.pose.pose.position.y = pose[1]
#         pose_msg.pose.pose.position.z = 0.0
#         q = quaternion_from_euler(0, 0, pose[2])
#         pose_msg.pose.pose.orientation.x = q[0]
#         pose_msg.pose.pose.orientation.y = q[1]
#         pose_msg.pose.pose.orientation.z = q[2]
#         pose_msg.pose.pose.orientation.w = q[3]
#         self.corrected_pose_pub.publish(pose_msg)

#     def publish_pose_with_cov(self, pose, cov):
#         t = rospy.Time.now()


#         q = quaternion_from_euler(0, 0, pose[2])  # theta from pose

#         pose_cov = np.zeros((6, 6))
#         pose_cov[0, 0] = cov[0, 0]
#         pose_cov[1, 1] = cov[1, 1]
#         pose_cov[5, 5] = cov[2, 2]

#         # PoseWithCovarianceStamped msg
#         pose_cov_msg = PoseWithCovarianceStamped()
#         pose_cov_msg.header.stamp = t
#         pose_cov_msg.header.frame_id = 'world_ned'
#         pose_cov_msg.pose.pose.position.x = pose[0]
#         pose_cov_msg.pose.pose.position.y = pose[1]
#         pose_cov_msg.pose.pose.position.z = 0.0
#         pose_cov_msg.pose.pose.orientation.x = q[0]
#         pose_cov_msg.pose.pose.orientation.y = q[1]
#         pose_cov_msg.pose.pose.orientation.z = q[2]
#         pose_cov_msg.pose.pose.orientation.w = q[3]
#         pose_cov_msg.pose.covariance = pose_cov.flatten().tolist()

         
#         self.vis_aug_cov.publish(pose_cov_msg)


# if __name__ == '__main__':
#     SLAMNode()
#     rospy.spin()
