#!/usr/bin/env python3

import rospy
import numpy as np
from sensor_msgs.msg import PointCloud2
from geometry_msgs.msg import PoseWithCovarianceStamped
from geometry_msgs.msg import PoseArray
from std_msgs.msg import Float32MultiArray
from sensor_msgs import point_cloud2 as pc2
from tf.transformations import euler_from_quaternion, quaternion_from_euler
from nav_msgs.msg import Odometry
from std_msgs.msg import Header
from sensor_msgs.msg import PointField
from scan_buffer import ScanBuffer
from SLAM_core import SLAM

from geometry_msgs.msg import PoseWithCovarianceStamped

from visualization_msgs.msg import Marker

from sensor_msgs.msg import JointState



class SLAMNode:
    def __init__(self):
        rospy.init_node("slam_node")

        # Core SLAM logic
        self.slam = SLAM(max_poses=rospy.get_param("~max_poses", 11))

        # Publishers
        self.pred_pub = rospy.Publisher("/ekf_prediction", PoseWithCovarianceStamped, queue_size=10)
        self.scan_pub_prev = rospy.Publisher("/slam/scan_prev", PointCloud2, queue_size=1)
        self.scan_pub_curr = rospy.Publisher("/slam/scan_curr", PointCloud2, queue_size=1)
        self.corrected_pose_pub = rospy.Publisher("/slam/pose_corrected", Odometry, queue_size=1)
        self.cov_marker_pub = rospy.Publisher("/slam/ekf_cov_marker", Marker, queue_size=10)
        
        self.marker_id = 0

        # Subscribers
        rospy.Subscriber("/slam/cloned_pose_cov", PoseWithCovarianceStamped, self.pose_cb)
        rospy.Subscriber("/final_scan", PointCloud2, self.cloud_cb)
        rospy.Subscriber("/slam/icp_result", Float32MultiArray, self.icp_result_cb)

        rospy.Subscriber("/turtlebot/joint_states", JointState, self.joint_state_cb)
        self.last_left_vel = 0.0
        self.last_right_vel = 0.0
        self.last_joint_time = rospy.Time.now().to_sec()


    def joint_state_cb(self, msg):
        t_now = rospy.Time.now().to_sec()
        for i, name in enumerate(msg.name):
            if name == 'turtlebot/kobuki/wheel_left_joint':
                self.last_left_vel = msg.velocity[i]
            elif name == 'turtlebot/kobuki/wheel_right_joint':
                self.last_right_vel = msg.velocity[i]
        self.last_joint_time = t_now

    def pose_cb(self, msg):
        self.slam.update_latest_pose(msg)

    def cloud_cb(self, msg):
        updated = self.slam.handle_scan(msg)
        if updated:
            prev, curr = self.slam.get_scan_pair()
            self.publish_scans(prev, curr)

        # Predict after every scan
        t = rospy.Time.now().to_sec()
        xk, Pk = self.slam.predict(self.last_left_vel, self.last_right_vel, self.last_joint_time, t)

        self.publish_ekf_prediction(xk, Pk)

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

    def publish_corrected_pose(self, pose_vec):
        pose_msg = Odometry()
        pose_msg.header.stamp = rospy.Time.now()
        pose_msg.header.frame_id = "world_ned"
        pose_msg.child_frame_id = "turtlebot/base_link"

        pose_msg.pose.pose.position.x = pose_vec[0]
        pose_msg.pose.pose.position.y = pose_vec[1]
        pose_msg.pose.pose.position.z = 0.0

        q = quaternion_from_euler(0, 0, pose_vec[2])
        pose_msg.pose.pose.orientation.x = q[0]
        pose_msg.pose.pose.orientation.y = q[1]
        pose_msg.pose.pose.orientation.z = q[2]
        pose_msg.pose.pose.orientation.w = q[3]

        self.corrected_pose_pub.publish(pose_msg)

    def publish_ekf_prediction(self, xk, Pk):
        # Publish PoseWithCovarianceStamped
        msg = PoseWithCovarianceStamped()
        msg.header.stamp = rospy.Time.now()
        msg.header.frame_id = "world_ned"

        msg.pose.pose.position.x = xk[0, 0]
        msg.pose.pose.position.y = xk[1, 0]
        msg.pose.pose.position.z = 0.0
        q = quaternion_from_euler(0, 0, xk[2, 0])
        msg.pose.pose.orientation.x = q[0]
        msg.pose.pose.orientation.y = q[1]
        msg.pose.pose.orientation.z = q[2]
        msg.pose.pose.orientation.w = q[3]

        cov6 = np.zeros((6, 6))
        cov6[0, 0] = Pk[0, 0]
        cov6[0, 1] = Pk[0, 1]
        cov6[1, 0] = Pk[1, 0]
        cov6[1, 1] = Pk[1, 1]
        cov6[5, 5] = Pk[2, 2]
        msg.pose.covariance = cov6.flatten().tolist()

        self.pred_pub.publish(msg)

        # Publish Covariance Marker
        self.publish_cov_marker(xk, Pk)

    def publish_cov_marker(self, xk, Pk):
        marker = Marker()
        marker.header.frame_id = "world_ned"
        marker.header.stamp = rospy.Time.now()
        marker.ns = "ekf_cov"
        marker.id = self.marker_id
        self.marker_id += 1

        marker.type = Marker.SPHERE
        marker.action = Marker.ADD

        marker.pose.position.x = xk[0, 0]
        marker.pose.position.y = xk[1, 0]
        marker.pose.position.z = 0.0

        q = quaternion_from_euler(0, 0, xk[2, 0])
        marker.pose.orientation.x = q[0]
        marker.pose.orientation.y = q[1]
        marker.pose.orientation.z = q[2]
        marker.pose.orientation.w = q[3]

        marker.scale.x = max(Pk[0, 0], 0.01) * 10
        marker.scale.y = max(Pk[1, 1], 0.01) * 10
        marker.scale.z = 0.01  # Flat ellipse

        marker.color.r = 0.0
        marker.color.g = 0.0
        marker.color.b = 1.0
        marker.color.a = 0.5

        self.cov_marker_pub.publish(marker)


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

# from geometry_msgs.msg import PoseWithCovarianceStamped

# from visualization_msgs.msg import Marker




# class SLAMNode:
#     def __init__(self):
#         rospy.init_node("slam_node")

#         # SLAM computation engine
#         self.slam = SLAM(max_poses=rospy.get_param("~max_poses", 11))

#         # Communication
#         rospy.Subscriber("/slam/cloned_pose_cov", PoseWithCovarianceStamped, self.pose_cb)
#         rospy.Subscriber("/final_scan", PointCloud2, self.cloud_cb)
#         rospy.Subscriber("/slam/icp_result", Float32MultiArray, self.icp_result_cb)

#         self.scan_pub_prev = rospy.Publisher("/slam/scan_prev", PointCloud2, queue_size=1)
#         self.scan_pub_curr = rospy.Publisher("/slam/scan_curr", PointCloud2, queue_size=1)
#         self.corrected_pose_pub = rospy.Publisher("/slam/pose_corrected", Odometry, queue_size=1)

#         self.pred_pub = rospy.Publisher("/ekf_prediction", PoseWithCovarianceStamped, queue_size=1)
#         # rospy.Subscriber("/wheel_vel", Float32MultiArray, self.wheel_cb_prediction)

#         self.cov_pub = rospy.Publisher("/slam/ekf_cov_marker", Marker, queue_size=1)
#         self.marker_id = 0



#     def pose_cb(self, msg):
#         self.slam.update_latest_pose(msg)

#     # def cloud_cb(self, msg):
#     #     updated = self.slam.handle_scan(msg)
#     #     if updated:
#     #         prev, curr = self.slam.get_scan_pair()
#     #         self.publish_scans(prev, curr)
#     def cloud_cb(self, msg):
#         updated = self.slam.handle_scan(msg)
#         if updated:
#             prev, curr = self.slam.get_scan_pair()
#             self.publish_scans(prev, curr)

#         # always predict after handling a new scan
#         t = rospy.Time.now().to_sec()
#         xk, Pk = self.slam.predict(0.0, 0.0, t, t)  # Use dummy velocities (or real ones if you have)
#         self.publish_ekf_prediction(xk, Pk)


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

#     def publish_ekf_prediction(self, xk, Pk):
#         msg = PoseWithCovarianceStamped()
#         msg.header.stamp = rospy.Time.now()
#         msg.header.frame_id = "world_ned"

#         msg.pose.pose.position.x = xk[0, 0]
#         msg.pose.pose.position.y = xk[1, 0]
#         msg.pose.pose.position.z = 0.0
#         q = quaternion_from_euler(0, 0, xk[2, 0])
#         msg.pose.pose.orientation.x = q[0]
#         msg.pose.pose.orientation.y = q[1]
#         msg.pose.pose.orientation.z = q[2]
#         msg.pose.pose.orientation.w = q[3]

#         cov6 = np.zeros((6, 6))
#         cov6[0, 0] = Pk[0, 0]
#         cov6[0, 1] = Pk[0, 1]
#         cov6[1, 0] = Pk[1, 0]
#         cov6[1, 1] = Pk[1, 1]
#         cov6[5, 5] = Pk[2, 2]
#         msg.pose.covariance = cov6.flatten().tolist()

#         self.pred_pub.publish(msg)
#         # Publish covariance as a marker
#         self.publish_cov_marker(xk, Pk)

    
#     def wheel_cb_prediction(self, msg):
#         wl, wr = msg.data[0], msg.data[1]
#         t = rospy.Time.now().to_sec()
#         xk, Pk = self.slam.predict(wl, wr, t, t)
#         self.publish_ekf_prediction(xk, Pk)

#     def publish_cov_marker(self, xk, Pk):
#         marker = Marker()
#         marker.header.frame_id = "world_ned"
#         marker.header.stamp = rospy.Time.now()
#         marker.ns = "ekf_cov"
#         marker.id = self.marker_id
#         self.marker_id += 1

#         marker.type = Marker.SPHERE
#         marker.action = Marker.ADD

#         marker.pose.position.x = xk[0, 0]
#         marker.pose.position.y = xk[1, 0]
#         marker.pose.position.z = 0.0

#         q = quaternion_from_euler(0, 0, xk[2, 0])
#         marker.pose.orientation.x = q[0]
#         marker.pose.orientation.y = q[1]
#         marker.pose.orientation.z = q[2]
#         marker.pose.orientation.w = q[3]

#         # Size the sphere based on covariance (use diagonal elements)
#         scale_x = max(Pk[0, 0], 0.01) * 10
#         scale_y = max(Pk[1, 1], 0.01) * 10
#         scale_z = 0.01  # Flat in Z for 2D robot

#         marker.scale.x = scale_x
#         marker.scale.y = scale_y
#         marker.scale.z = scale_z

#         marker.color.r = 0.0
#         marker.color.g = 0.0
#         marker.color.b = 1.0
#         marker.color.a = 0.5

#         self.cov_pub.publish(marker)


# if __name__ == '__main__':
#     SLAMNode()
#     rospy.spin()