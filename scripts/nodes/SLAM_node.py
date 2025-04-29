#!/usr/bin/env python3

# import rospy
# import numpy as np
# import tf2_ros
# from std_msgs.msg import ColorRGBA
# from sensor_msgs.msg import PointCloud2, JointState
# from geometry_msgs.msg import PoseWithCovarianceStamped, PoseArray
# from std_msgs.msg import Float32MultiArray, Float64
# from nav_msgs.msg import Odometry
# from sensor_msgs import point_cloud2 as pc2
# from tf.transformations import euler_from_quaternion, quaternion_from_euler
# # from geometry_msgs.msg import Header, PointField
# from std_msgs.msg import Header
# from sensor_msgs.msg import PointField
# from scan_buffer import ScanBuffer
# from SLAM_core import SLAM
# from visualize_node import Visualizer

# class SLAMNode():
#     def __init__(self):
#         rospy.init_node("slam_node")

#         # SLAM computation engine
#         self.slam = SLAM(max_poses=rospy.get_param("~max_poses", 11))
#         self.visualize = Visualizer(init_node=False)
#         # Communication
#         rospy.Subscriber("/final_scan", PointCloud2, self.cloud_cb)
#         rospy.Subscriber("/slam/icp_result", Float32MultiArray, self.icp_result_cb)

#         self.scan_pub_prev = rospy.Publisher("/slam/scan_prev", PointCloud2, queue_size=1)
#         self.scan_pub_curr = rospy.Publisher("/slam/scan_curr", PointCloud2, queue_size=1)
#         self.corrected_pose_pub = rospy.Publisher("/slam/pose_corrected", Odometry, queue_size=1)
#         self.vis_aug_cov = rospy.Publisher("/scan_pose_cov", PoseWithCovarianceStamped, queue_size=1)

#         # NEW for Dead Reckoning integration
#         rospy.Subscriber("/turtlebot/joint_states", JointState, self.joint_state_cb)
#         rospy.Subscriber("/imu_yaw", Float64, self.imu_yaw_cb)
#         self.pose_cov_pub = rospy.Publisher('/current_pose_cov', PoseWithCovarianceStamped, queue_size=1)

#         self.latest_joint_state = None
#         self.latest_imu_yaw = None

#         rospy.Timer(rospy.Duration(10), self.imu_predict_cb)  # 10 Hz prediction timer
#         # rospy.Timer(rospy.Duration(11), self.imu_update_cbk) 

#     def cloud_cb(self, msg):
#         updated, pose_cov = self.slam.handle_scan(msg)
#         pose, cov = pose_cov[0:3], pose_cov[-1]
#         self.publish_pose_with_cov(pose, cov)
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

#     # ----------- New for Prediction from Wheel Odometry -----------

#     def joint_state_cb(self, msg):
#         self.latest_joint_state = msg

#     def imu_yaw_cb(self, msg):
#         self.latest_imu_yaw = msg

#     # def imu_predict_cb(self, event):
#     #     if self.latest_joint_state is None:
#     #         return

#     #     pose_vec, cov = self.slam.predict(self.latest_joint_state, self.latest_imu_yaw)

#     #     use_current_pose_from_dr = rospy.get_param("/use_current_pose_from_dr", True)

#     #     if not use_current_pose_from_dr:
#     #         self.publish_pose_cov_to_topic(pose_vec, cov)
#     def imu_predict_cb(self, event):
#         if self.latest_joint_state is None:
#             return

#         pose_vec, cov = self.slam.predict(self.latest_joint_state, self.latest_imu_yaw)

#         use_current_pose_from_dr = rospy.get_param("/use_current_pose_from_dr", True)

#         if not use_current_pose_from_dr:
#             self.publish_pose_cov_to_topic(pose_vec, cov)
#             self.imu_update_cbk()

#     def imu_update_cbk(self):
#         # Correction with IMU (if available)
#         if self.latest_imu_yaw is not None:
#             imu_yaw = self.latest_imu_yaw.data
#             self.slam.update_with_imu(imu_yaw)
#             pose_vec, cov = self.slam.get_current_pose_n_cov()
#             self.visualize.imu_update_cov_cbk(pose_vec, cov)

#     def publish_pose_cov_to_topic(self, pose_vec, cov):
#         msg = PoseWithCovarianceStamped()
#         msg.header.stamp = rospy.Time.now()
#         msg.header.frame_id = 'world_ned'

#         x, y, theta = pose_vec.flatten()
#         msg.pose.pose.position.x = x
#         msg.pose.pose.position.y = y
#         msg.pose.pose.position.z = 0.0

#         q = quaternion_from_euler(0, 0, theta)
#         msg.pose.pose.orientation.x = q[0]
#         msg.pose.pose.orientation.y = q[1]
#         msg.pose.pose.orientation.z = q[2]
#         msg.pose.pose.orientation.w = q[3]

#         cov6 = np.zeros((6, 6))
#         cov6[0, 0] = cov[0, 0]
#         cov6[1, 1] = cov[1, 1]
#         cov6[5, 5] = cov[2, 2]
#         msg.pose.covariance = cov6.flatten().tolist()
#         # self.visualize.DR_cbk(msg)
#         self.pose_cov_pub.publish(msg)
#         rospy.loginfo("SLAM Node published /current_pose_cov based on full Jacobians.")

# if __name__ == '__main__':
#     SLAMNode()
#     rospy.spin()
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
        rospy.Subscriber("/final_scan", PointCloud2, self.cloud_cb)
        rospy.Subscriber("/slam/icp_result", Float32MultiArray, self.icp_result_cb)
        rospy.Subscriber("/turtlebot/joint_states", JointState, self.joint_state_cb)
        rospy.Subscriber("/imu_yaw", Float64, self.imu_yaw_cb)

        # Publishers
        self.scan_pub_prev = rospy.Publisher("/slam/scan_prev", PointCloud2, queue_size=1)
        self.scan_pub_curr = rospy.Publisher("/slam/scan_curr", PointCloud2, queue_size=1)
        self.corrected_pose_pub = rospy.Publisher("/slam/pose_corrected", Odometry, queue_size=1)
        self.vis_aug_cov = rospy.Publisher("/scan_pose_cov", PoseWithCovarianceStamped, queue_size=1)
        self.pose_cov_pub = rospy.Publisher("/current_pose_cov", PoseWithCovarianceStamped, queue_size=1)

        # Timers
        rospy.Timer(rospy.Duration(2), self.predict_and_update_cb)  # 10 Hz

    def predict_and_update_cb(self, event):
        if self.latest_joint_state is None:
            return

        pose_vec, cov = self.slam.predict(self.latest_joint_state, self.latest_imu_yaw)

        use_pred = rospy.get_param("/use_current_pose_from_dr", True)
        if use_pred:
            self.publish_pose_cov(pose_vec, cov)
        # self.visualize.DR_cbk(self._build_cov_msg(pose_vec, cov))

        if self.latest_imu_yaw is not None:
            if rospy.Time.now() - self.latest_imu_time < rospy.Duration(0.2):
                #adding noise for testing:
                noisy_imu = self.latest_imu_yaw.data#+np.random.normal(2, 0.05) 
                success = self.slam.update_with_imu(noisy_imu)
                if success:
                    pose_vec, cov = self.slam.get_current_pose_n_cov()
                    self.visualize.imu_update_cov_cbk(pose_vec, cov)

    def imu_yaw_cb(self, msg):
        self.latest_imu_yaw = msg   #noise
        self.latest_imu_time = rospy.Time.now()

    def joint_state_cb(self, msg):
        self.latest_joint_state = msg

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

    def publish_corrected_pose(self, pose):
        odom = Odometry()
        odom.header.stamp = rospy.Time.now()
        odom.header.frame_id = "world_ned"
        odom.child_frame_id = "turtlebot/base_link"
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

    def publish_pose_cov(self, pose_vec, cov):
        msg = self._build_cov_msg(pose_vec.flatten(), cov)
        self.pose_cov_pub.publish(msg)
        rospy.loginfo("Published /current_pose_cov")

    def _build_cov_msg(self, pose, cov):
        msg = PoseWithCovarianceStamped()
        msg.header.stamp = rospy.Time.now()
        msg.header.frame_id = "world_ned"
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

    def publish_scans(self, scan1, scan2, frame="world_ned"):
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

if __name__ == "__main__":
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
