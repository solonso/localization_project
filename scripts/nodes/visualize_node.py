#!/usr/bin/env python3

import rospy
import math
import numpy as np
import tf
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseStamped, Point
from sensor_msgs.msg import PointCloud2
from geometry_msgs.msg import PoseWithCovarianceStamped
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import ColorRGBA


class Visualizer:
    def __init__(self):
        rospy.init_node('trajectory_visualizer', anonymous=True)

        # Subscribers
        rospy.Subscriber('/turtlebot/kobuki/base_footprint', Odometry, self.odom_callback)
        rospy.Subscriber('/slam/cloned_pose_cov', PoseWithCovarianceStamped, self.clone_callback)
        rospy.Subscriber('/slam/icp_corrected_pose', PoseWithCovarianceStamped, self.icp_callback)
        rospy.Subscriber('/slam/ekf_cov_marker', Marker, self.ekf_prediction_callback)

        # Publishers
        self.path_pub = rospy.Publisher('/trajectory_path', Path, queue_size=10)
        self.trail_pub = rospy.Publisher('/trail', MarkerArray, queue_size=10)
        self.drop_pub = rospy.Publisher('/drop_markers', MarkerArray, queue_size=10)

        self.clone_path_pub = rospy.Publisher('/slam/cloned_path', Marker, queue_size=10)
        self.icp_path_pub = rospy.Publisher('/slam/icp_corrected_path', Marker, queue_size=10)
        self.ekf_cov_pub = rospy.Publisher('/slam/ekf_prediction_path', Marker, queue_size=10)

        # Internal states
        self.path = Path()
        self.path.header.frame_id = "odom"
        self.last_pose = None
        self.pose_markers = []
        self.max_trail_length = 20

        self.drop_marker_id = 0
        self.last_triangle_time = rospy.Time.now()
        self.triangle_drop_interval = rospy.Duration(3.0)

        self.clone_points = []
        self.clone_id = 0

        self.icp_points = []
        self.icp_id = 0

        self.ekf_prediction_points = []
        self.ekf_id = 0

    def odom_callback(self, msg):
        pose = PoseStamped()
        pose.header = msg.header
        pose.pose = msg.pose.pose

        if self.has_moved_enough(pose.pose):
            self.last_pose = pose.pose
            self.path.poses.append(pose)

            current_time = rospy.Time.now()
            if current_time - self.last_triangle_time >= self.triangle_drop_interval:
                self.publish_triangle_marker(pose)
                self.last_triangle_time = current_time

            self.path.header.stamp = current_time
            self.path_pub.publish(self.path)
            self.publish_pose_marker(pose)

    def clone_callback(self, msg):
        self.publish_cloned_marker(msg)

    def icp_callback(self, msg):
        self.publish_icp_marker(msg)

    def ekf_prediction_callback(self, msg):
        self.publish_ekf_prediction_marker(msg)

    def has_moved_enough(self, new_pose, threshold=0.03):
        if self.last_pose is None:
            return True
        dx = new_pose.position.x - self.last_pose.position.x
        dy = new_pose.position.y - self.last_pose.position.y
        return math.hypot(dx, dy) > threshold

    def publish_pose_marker(self, pose):
        point = Point()
        point.x = pose.pose.position.x
        point.y = pose.pose.position.y
        point.z = pose.pose.position.z
        self.pose_markers.append(point)

        if len(self.pose_markers) > self.max_trail_length:
            self.pose_markers.pop(0)

        trail_marker = Marker()
        trail_marker.header.frame_id = "odom"
        trail_marker.header.stamp = rospy.Time.now()
        trail_marker.ns = "pose_trail"
        trail_marker.id = 0
        trail_marker.type = Marker.LINE_STRIP
        trail_marker.action = Marker.ADD
        trail_marker.scale.x = 0.1
        trail_marker.pose.orientation.w = 1.0
        trail_marker.lifetime = rospy.Duration(0)
        trail_marker.points = self.pose_markers

        trail_marker.colors = []
        N = len(self.pose_markers)
        for i in range(N):
            ratio = float(i) / max(1, N - 1)
            color = ColorRGBA(1.0 - ratio, ratio, 0.0, 0.6)
            trail_marker.colors.append(color)

        marker_array = MarkerArray()
        marker_array.markers.append(trail_marker)
        self.trail_pub.publish(marker_array)

    def publish_triangle_marker(self, pose):
        triangle = Marker()
        triangle.header.frame_id = "odom"
        triangle.header.stamp = rospy.Time.now()
        triangle.ns = "drop_triangles"
        triangle.id = self.drop_marker_id
        triangle.type = Marker.TRIANGLE_LIST
        triangle.action = Marker.ADD

        q = tf.transformations.quaternion_from_euler(math.pi, 0, 0)
        triangle.pose.orientation.x = q[0]
        triangle.pose.orientation.y = q[1]
        triangle.pose.orientation.z = q[2]
        triangle.pose.orientation.w = q[3]

        triangle.scale.x = 0.3
        triangle.scale.y = 0.3
        triangle.scale.z = 0.3

        s = 0.2
        p0 = Point(0.0, s / math.sqrt(3), 0.0)
        p1 = Point(-s / 2.0, -s / (2.0 * math.sqrt(3)), 0.0)
        p2 = Point(s / 2.0, -s / (2.0 * math.sqrt(3)), 0.0)
        triangle.points = [p0, p1, p2]

        triangle.color = ColorRGBA(1.0, 1.0, 1.0, 1.0)
        triangle.pose.position = pose.pose.position

        self.drop_pub.publish(MarkerArray(markers=[triangle]))
        self.drop_marker_id += 1

    def publish_cloned_marker(self, msg):
        pt = Point()
        pt.x = msg.pose.pose.position.x
        pt.y = msg.pose.pose.position.y
        pt.z = 0.0
        self.clone_points.append(pt)

        marker = Marker()
        marker.header.frame_id = "world_ned"
        marker.header.stamp = rospy.Time.now()
        marker.ns = "cloned_path"
        marker.id = 0
        marker.type = Marker.LINE_STRIP
        marker.action = Marker.ADD
        marker.scale.x = 0.02
        marker.color = ColorRGBA(0.0, 1.0, 1.0, 1.0)
        marker.pose.orientation.w = 1.0
        marker.points = self.clone_points

        self.clone_path_pub.publish(marker)

    def publish_icp_marker(self, msg):
        pt = Point()
        pt.x = msg.pose.pose.position.x
        pt.y = msg.pose.pose.position.y
        pt.z = 0.0
        self.icp_points.append(pt)

        marker = Marker()
        marker.header.frame_id = "world_ned"
        marker.header.stamp = rospy.Time.now()
        marker.ns = "icp_corrected_path"
        marker.id = 0
        marker.type = Marker.LINE_STRIP
        marker.action = Marker.ADD
        marker.scale.x = 0.02
        marker.color = ColorRGBA(0.8, 0.3, 0.1, 1.0)
        marker.pose.orientation.w = 1.0
        marker.points = self.icp_points

        self.icp_path_pub.publish(marker)

    def publish_ekf_prediction_marker(self, msg):
        pt = Point()
        pt.x = msg.pose.position.x
        pt.y = msg.pose.position.y
        pt.z = 0.0
        self.ekf_prediction_points.append(pt)

        marker = Marker()
        marker.header.frame_id = "world_ned"
        marker.header.stamp = rospy.Time.now()
        marker.ns = "ekf_prediction_path"
        marker.id = 0
        marker.type = Marker.LINE_STRIP
        marker.action = Marker.ADD
        marker.scale.x = 0.02
        marker.color = ColorRGBA(0.0, 0.0, 1.0, 1.0)
        marker.pose.orientation.w = 1.0
        marker.points = self.ekf_prediction_points

        self.ekf_cov_pub.publish(marker)


if __name__ == '__main__':
    Visualizer()
    rospy.spin()


# #!/usr/bin/env python3

# import rospy
# import math
# from nav_msgs.msg import Odometry, Path
# from geometry_msgs.msg import PoseStamped, Point
# from visualization_msgs.msg import Marker, MarkerArray
# from std_msgs.msg import ColorRGBA
# from geometry_msgs.msg import PoseWithCovarianceStamped
# import tf
# import numpy as np


# class Visualizer:
#     def __init__(self):
#         rospy.init_node('trajectory_visualizer', anonymous=True)

#         self.path_pub = rospy.Publisher('/trajectory_path', Path, queue_size=10)
#         # Corrected: Use MarkerArray as the message type here.
#         self.trail = rospy.Publisher('/trail', MarkerArray, queue_size=10)

#         self.path = Path()
#         self.path.header.frame_id = "odom"
#         self.last_pose = None
#         self.max_trail_length = 20
#         self.pose_markers = []  # List of geometry_msgs/Point
#         self.trail_marker = Marker() 
#         rospy.Subscriber('/turtlebot/kobuki/base_footprint', Odometry, self.odom_callback)

#         self.drop_pub = rospy.Publisher('/drop_markers', MarkerArray, queue_size=10)
#         self.drop_marker_id = 0   # to assign unique IDs to successive markers
#         self.last_triangle_time = rospy.Time.now()
#         self.triangle_drop_interval = rospy.Duration(3.0)  # 1 second

#         ################
#         rospy.Subscriber('/slam/cloned_pose_cov', PoseWithCovarianceStamped, self.clone_callback)
#         self.clone_id = 0
#         self.clone_pub = rospy.Publisher('/slam/cloned_pose_marker', MarkerArray, queue_size=10)
#         self.cov_pub = rospy.Publisher('/slam/cloned_cov_ellipse', MarkerArray, queue_size=10)
#         ############

#         ##########
#         rospy.Subscriber('/slam/icp_corrected_pose', PoseWithCovarianceStamped, self.corrected_pose_cb)
#         self.icp_marker_pub = rospy.Publisher('/slam/icp_corrected_markers', MarkerArray, queue_size=10)
#         self.icp_cov_pub = rospy.Publisher('/slam/icp_covariance_ellipses', MarkerArray, queue_size=10)
#         self.icp_id = 0
#         #################

#         self.cloned_path_pub = rospy.Publisher('/slam/cloned_path', Marker, queue_size=10)
#         self.cloned_path_points = []



    
#     def odom_callback(self, msg):
#         pose = PoseStamped()
#         pose.header = msg.header
#         pose.pose = msg.pose.pose

#         if self.has_moved_enough(pose.pose):
#             self.last_pose = pose.pose
#             self.path.poses.append(pose)

#             # Check time condition for dropping triangle
#             current_time = rospy.Time.now()
#             if current_time - self.last_triangle_time >= self.triangle_drop_interval:
#                 self.publish_triangle_marker(pose)
#                 self.last_triangle_time = current_time  # update timestamp

#             self.path.header.stamp = current_time
#             self.path_pub.publish(self.path)

#             self.publish_pose_marker(pose)


#     def has_moved_enough(self, new_pose, threshold=0.03):
#         if self.last_pose is None:
#             return True
#         dx = new_pose.position.x - self.last_pose.position.x
#         dy = new_pose.position.y - self.last_pose.position.y
#         return math.hypot(dx, dy) > threshold

#     def publish_pose_marker(self, pose):
#         point = Point()
#         point.x = pose.pose.position.x
#         point.y = pose.pose.position.y
#         point.z = pose.pose.position.z
#         self.pose_markers.append(point)

#         if len(self.pose_markers) > self.max_trail_length:
#             self.pose_markers.pop(0)

#         self.trail_marker.header.frame_id = "odom"
#         self.trail_marker.header.stamp = rospy.Time.now()
#         self.trail_marker.ns = "pose_trail"
#         self.trail_marker.id = 0
#         self.trail_marker.type = Marker.LINE_STRIP
#         self.trail_marker.action = Marker.ADD
#         self.trail_marker.scale.x = 0.1
#         self.trail_marker.pose.orientation.w = 1.0
#         self.trail_marker.lifetime = rospy.Duration(0)
#         self.trail_marker.points = self.pose_markers

#         # Gradient color for each point in the line
#         self.trail_marker.colors = []
#         N = len(self.pose_markers)
#         for i in range(N):
#             ratio = float(i) / max(1, N - 1)
#             color = ColorRGBA()
#             color.r = 1.0 - ratio  # Oldest = Red (1.0), Newest = Green (0.0)
#             color.g = ratio        # Oldest = 0.0, Newest = Green (1.0)
#             color.b = 0.0
#             color.a = 0.6
#             self.trail_marker.colors.append(color)

#         # Wrap in a MarkerArray and publish
#         marker_array = MarkerArray()
#         marker_array.markers.append(self.trail_marker)
#         self.trail.publish(marker_array)

#     def publish_triangle_marker(self, pose):
#         import math
#         from geometry_msgs.msg import Point
#         from visualization_msgs.msg import Marker, MarkerArray
#         from std_msgs.msg import ColorRGBA
#         import tf  # for quaternion conversion

#         # Create the triangle marker.
#         triangle_marker = Marker()
#         triangle_marker.header.frame_id = "odom"
#         triangle_marker.header.stamp = rospy.Time.now()
#         triangle_marker.ns = "drop_triangles"
#         triangle_marker.id = self.drop_marker_id  # assign unique id
#         triangle_marker.type = Marker.TRIANGLE_LIST  # triangle list type
#         triangle_marker.action = Marker.ADD

#         # Rotate marker by 180 degrees about the X-axis.
#         # This quaternion corresponds to Euler angles (pi, 0, 0)
#         q = tf.transformations.quaternion_from_euler(math.pi, 0, 0)
#         triangle_marker.pose.orientation.x = q[0]
#         triangle_marker.pose.orientation.y = q[1]
#         triangle_marker.pose.orientation.z = q[2]
#         triangle_marker.pose.orientation.w = q[3]

#         triangle_marker.lifetime = rospy.Duration(0)  # persist indefinitely

#         # Set a nonzero scale.
#         triangle_marker.scale.x = 0.3
#         triangle_marker.scale.y = 0.3
#         triangle_marker.scale.z = 0.3

#         # Define the size of the equilateral triangle.
#         s = 0.2  # side length
#         # Compute vertices (triangle defined in its local frame)
#         p0 = Point(0.0, s / math.sqrt(3), 0.0)
#         p1 = Point(-s / 2.0, -s / (2.0 * math.sqrt(3)), 0.0)
#         p2 = Point(s / 2.0, -s / (2.0 * math.sqrt(3)), 0.0)
#         triangle_marker.points = [p0, p1, p2]

#         # Set the triangle's color (white in this example)
#         triangle_marker.color.r = 1.0
#         triangle_marker.color.g = 1.0
#         triangle_marker.color.b = 1.0
#         triangle_marker.color.a = 1.0  # Fully opaque

#         # Place the marker at the pose's location.
#         triangle_marker.pose.position = pose.pose.position

#         # Wrap in a MarkerArray.
#         marker_array = MarkerArray()
#         marker_array.markers.append(triangle_marker)

#         # Publish the MarkerArray.
#         self.drop_pub.publish(marker_array)

#         # Increment the drop marker id for uniqueness.
#         self.drop_marker_id += 1
    
#     # def clone_callback(self, msg):
#     #     x = msg.pose.pose.position.x
#     #     y = msg.pose.pose.position.y
#     #     q = msg.pose.pose.orientation
#     #     _, _, theta = tf.transformations.euler_from_quaternion([q.x, q.y, q.z, q.w])

#     #     cov = np.array(msg.pose.covariance).reshape(6, 6)
#     #     cov3 = cov[np.ix_([0,1,5],[0,1,5])]

#     #     # Pose marker
#     #     marker = Marker()
#     #     marker.header.frame_id = "world_ned"
#     #     marker.header.stamp = rospy.Time.now()
#     #     marker.ns = "cloned_pose"
#     #     marker.id = self.clone_id
#     #     marker.type = Marker.SPHERE
#     #     marker.action = Marker.ADD
#     #     marker.pose.position.x = x
#     #     marker.pose.position.y = y
#     #     marker.pose.position.z = 0.0
#     #     marker.pose.orientation = msg.pose.pose.orientation
#     #     marker.scale.x = 0.05
#     #     marker.scale.y = 0.05
#     #     marker.scale.z = 0.05
#     #     marker.color = ColorRGBA(0.1, 0.1, 0.8, 1.0)

#     #     # Covariance ellipse
#     #     eigvals, eigvecs = np.linalg.eig(cov3[:2, :2])
#     #     a = 0.1 * np.sqrt(eigvals[0])
#     #     b = 0.1 * np.sqrt(eigvals[1])
#     #     angle = math.atan2(eigvecs[1, 0], eigvecs[0, 0])
#     #     q_cov = tf.transformations.quaternion_from_euler(0, 0, angle)

#     #     ell = Marker()
#     #     ell.header.frame_id = "world_ned"
#     #     ell.header.stamp = rospy.Time.now()
#     #     ell.ns = "cov_ellipse"
#     #     ell.id = self.clone_id
#     #     ell.type = Marker.CYLINDER
#     #     ell.action = Marker.ADD
#     #     ell.pose.position.x = x
#     #     ell.pose.position.y = y
#     #     ell.pose.position.z = 0.01
#     #     ell.pose.orientation.x = q_cov[0]
#     #     ell.pose.orientation.y = q_cov[1]
#     #     ell.pose.orientation.z = q_cov[2]
#     #     ell.pose.orientation.w = q_cov[3]
#     #     ell.scale.x = a
#     #     ell.scale.y = b
#     #     ell.scale.z = 0.01
#     #     ell.color = ColorRGBA(0.2, 0.8, 0.2, 0.6)

#     #     self.clone_pub.publish(MarkerArray(markers=[marker]))
#     #     self.cov_pub.publish(MarkerArray(markers=[ell]))
#     #     self.clone_id += 1

#     def clone_callback(self, msg):
#         x = msg.pose.pose.position.x
#         y = msg.pose.pose.position.y
#         q = msg.pose.pose.orientation
#         _, _, theta = tf.transformations.euler_from_quaternion([q.x, q.y, q.z, q.w])

#         cov = np.array(msg.pose.covariance).reshape(6, 6)
#         cov3 = cov[np.ix_([0,1,5],[0,1,5])]

#         # Pose marker
#         marker = Marker()
#         marker.header.frame_id = "world_ned"
#         marker.header.stamp = rospy.Time.now()
#         marker.ns = "cloned_pose"
#         marker.id = self.clone_id
#         marker.type = Marker.SPHERE
#         marker.action = Marker.ADD
#         marker.pose.position.x = x
#         marker.pose.position.y = y
#         marker.pose.position.z = 0.0
#         marker.pose.orientation = msg.pose.pose.orientation
#         marker.scale.x = 0.05
#         marker.scale.y = 0.05
#         marker.scale.z = 0.05
#         marker.color = ColorRGBA(0.1, 0.1, 0.8, 1.0)

#         # Covariance ellipse
#         eigvals, eigvecs = np.linalg.eig(cov3[:2, :2])
#         a = 0.1 * np.sqrt(eigvals[0])
#         b = 0.1 * np.sqrt(eigvals[1])
#         angle = math.atan2(eigvecs[1, 0], eigvecs[0, 0])
#         q_cov = tf.transformations.quaternion_from_euler(0, 0, angle)

#         ell = Marker()
#         ell.header.frame_id = "world_ned"
#         ell.header.stamp = rospy.Time.now()
#         ell.ns = "cov_ellipse"
#         ell.id = self.clone_id
#         ell.type = Marker.CYLINDER
#         ell.action = Marker.ADD
#         ell.pose.position.x = x
#         ell.pose.position.y = y
#         ell.pose.position.z = 0.01
#         ell.pose.orientation.x = q_cov[0]
#         ell.pose.orientation.y = q_cov[1]
#         ell.pose.orientation.z = q_cov[2]
#         ell.pose.orientation.w = q_cov[3]
#         ell.scale.x = a
#         ell.scale.y = b
#         ell.scale.z = 0.01
#         ell.color = ColorRGBA(0.2, 0.8, 0.2, 0.6)

#         self.clone_pub.publish(MarkerArray(markers=[marker]))
#         self.cov_pub.publish(MarkerArray(markers=[ell]))
#         self.clone_id += 1

#         # ===========================
#         # Append to path and publish
#         pt = Point()
#         pt.x = x
#         pt.y = y
#         pt.z = 0.0
#         self.cloned_path_points.append(pt)

#         path_marker = Marker()
#         path_marker.header.frame_id = "world_ned"
#         path_marker.header.stamp = rospy.Time.now()
#         path_marker.ns = "cloned_path"
#         path_marker.id = 0
#         path_marker.type = Marker.LINE_STRIP
#         path_marker.action = Marker.ADD
#         path_marker.scale.x = 0.02
#         path_marker.color.r = 1.0
#         path_marker.color.g = 1.0
#         path_marker.color.b = 0.0
#         path_marker.color.a = 1.0
#         path_marker.pose.orientation.w = 1.0
#         path_marker.points = self.cloned_path_points

#         self.cloned_path_pub.publish(path_marker)
#         # ===========================

    
#     ###########ICP##############
#     def corrected_pose_cb(self, msg):
#         x = msg.pose.pose.position.x
#         y = msg.pose.pose.position.y
#         q = msg.pose.pose.orientation
#         _, _, theta = tf.transformations.euler_from_quaternion([q.x, q.y, q.z, q.w])

#         cov = np.array(msg.pose.covariance).reshape(6, 6)
#         cov3 = cov[np.ix_([0, 1, 5], [0, 1, 5])]

#         # Pose marker
#         marker = Marker()
#         marker.header.frame_id = "world_ned"
#         marker.header.stamp = rospy.Time.now()
#         marker.ns = "icp_pose"
#         marker.id = self.icp_id
#         marker.type = Marker.CUBE
#         marker.action = Marker.ADD
#         marker.pose.position.x = x
#         marker.pose.position.y = y
#         marker.pose.position.z = 0.0
#         marker.pose.orientation = q
#         marker.scale.x = 0.05
#         marker.scale.y = 0.05
#         marker.scale.z = 0.05
#         marker.color = ColorRGBA(0.8, 0.3, 0.1, 1.0)

#         # Covariance ellipse
#         eigvals, eigvecs = np.linalg.eig(cov3[:2, :2])
#         a = 0.1 * np.sqrt(eigvals[0])
#         b = 0.1 * np.sqrt(eigvals[1])
#         angle = math.atan2(eigvecs[1, 0], eigvecs[0, 0])
#         q_cov = tf.transformations.quaternion_from_euler(0, 0, angle)

#         ell = Marker()
#         ell.header.frame_id = "world_ned"
#         ell.header.stamp = rospy.Time.now()
#         ell.ns = "icp_cov"
#         ell.id = self.icp_id
#         ell.type = Marker.CYLINDER
#         ell.action = Marker.ADD
#         ell.pose.position.x = x
#         ell.pose.position.y = y
#         ell.pose.position.z = 0.01
#         ell.pose.orientation.x = q_cov[0]
#         ell.pose.orientation.y = q_cov[1]
#         ell.pose.orientation.z = q_cov[2]
#         ell.pose.orientation.w = q_cov[3]
#         ell.scale.x = a
#         ell.scale.y = b
#         ell.scale.z = 0.01
#         ell.color = ColorRGBA(0.9, 0.4, 0.0, 0.6)

#         self.icp_marker_pub.publish(MarkerArray(markers=[marker]))
#         self.icp_cov_pub.publish(MarkerArray(markers=[ell]))
#         self.icp_id += 1



# if __name__ == '__main__':
#     vis = Visualizer()
#     rospy.spin()