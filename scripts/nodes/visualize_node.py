#!/usr/bin/env python3

import rospy
import math
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseStamped, Point
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import ColorRGBA
from geometry_msgs.msg import PoseWithCovarianceStamped
from tf.transformations import euler_from_quaternion, quaternion_from_euler
import tf
import numpy as np


class Visualizer:
    def __init__(self, init_node=False):
        if init_node:
            rospy.init_node('trajectory_visualizer', anonymous=True)

        self.path_pub = rospy.Publisher('/trajectory_path', Path, queue_size=10)
        # Corrected: Use MarkerArray as the message type here.
        self.trail = rospy.Publisher('/trail', MarkerArray, queue_size=10)

        self.path = Path()
        self.path.header.frame_id = "odom"
        self.last_pose = None
        self.max_trail_length = 20
        self.pose_markers = []  # List of geometry_msgs/Point
        self.trail_marker = Marker() 
        rospy.Subscriber('/turtlebot/kobuki/base_footprint', Odometry, self.odom_callback)

        self.drop_pub = rospy.Publisher('/drop_markers', MarkerArray, queue_size=10)
        self.drop_marker_id = 0   # to assign unique IDs to successive markers
        self.last_triangle_time = rospy.Time.now()
        self.triangle_drop_interval = rospy.Duration(3.0)  # 1 second

        ################
        # rospy.Subscriber('/slam/cloned_pose_cov', PoseWithCovarianceStamped, self.clone_callback)
        self.clone_id = 0
        self.clone_pub = rospy.Publisher('/slam/cloned_pose_marker', MarkerArray, queue_size=10)
        self.cov_pub = rospy.Publisher('/slam/cloned_cov_ellipse', MarkerArray, queue_size=10)
        # rospy.Subscriber('/current_pose_cov', PoseWithCovarianceStamped, self.DR_cbk)
        rospy.Subscriber('/scan_pose_cov', PoseWithCovarianceStamped, self.SLAM_scan_cbk)
        rospy.Subscriber('/slam/updated_cov', PoseWithCovarianceStamped, self.updated_cov_cbk)
        
        #enable visualization of covariance ellipse for DeadReckoning
        self.enable_vis_covar = rospy.get_param("~enable_covar_vis", True)

        self.last_clone_time = rospy.Time.now().to_sec()
        self.clone_interval = rospy.get_param("~vis_cov_interval", 30.0)
        self.clone_markers = []  # inside __init__
        self.cov_markers = []    # inside __init__

        ############

        ##########
        # rospy.Subscriber('/slam/icp_corrected_pose', PoseWithCovarianceStamped, self.corrected_pose_cb)
        self.icp_marker_pub = rospy.Publisher('/slam/icp_corrected_markers', MarkerArray, queue_size=10)
        self.icp_cov_pub = rospy.Publisher('/slam/icp_covariance_ellipses', MarkerArray, queue_size=10)
        self.icp_id = 0
        #################


    def vis_pose_covar(self, pose, cov3, color=ColorRGBA(0.2, 0.8, 0.2, 0.3)):
        x = pose[0]
        y = pose[1]
        theta = pose[2]

        # Convert theta to quaternion
        q = quaternion_from_euler(0, 0, theta)

        # Pose marker (optional)
        marker = Marker()
        marker.header.frame_id = "world_ned"
        marker.header.stamp = rospy.Time.now()
        marker.ns = "cloned_pose"
        marker.id = self.clone_id
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position.x = x
        marker.pose.position.y = y
        marker.pose.position.z = 0.0
        marker.pose.orientation.x = q[0]
        marker.pose.orientation.y = q[1]
        marker.pose.orientation.z = q[2]
        marker.pose.orientation.w = q[3]
        marker.scale.x = 0.05
        marker.scale.y = 0.05
        marker.scale.z = 0.05
        marker.color = ColorRGBA(0.1, 0.1, 0.8, 1.0)



        # Covariance ellipse
        eigvals, eigvecs = np.linalg.eig(cov3[:2, :2])
        # Ensure correct ordering of eigenvalues (descending)
        idx = eigvals.argsort()[::-1]
        eigvals = eigvals[idx]
        eigvecs = eigvecs[:, idx]

        a = 0.1 * np.sqrt(eigvals[0])
        b = 0.1 * np.sqrt(eigvals[1])
        angle = math.atan2(eigvecs[1, 0], eigvecs[0, 0])

        # Rotate to XY plane — RViz cylinders lie along Z by default
        q_cov = quaternion_from_euler(0, 0, angle)

        ell = Marker()
        ell.header.frame_id = "world_ned"
        ell.header.stamp = rospy.Time.now()
        ell.ns = "cov_ellipse"
        ell.id = self.clone_id
        ell.type = Marker.CYLINDER
        ell.action = Marker.ADD
        ell.pose.position.x = x
        ell.pose.position.y = y
        ell.pose.position.z = 0.1
        ell.pose.orientation.x = q_cov[0]
        ell.pose.orientation.y = q_cov[1]
        ell.pose.orientation.z = q_cov[2]
        ell.pose.orientation.w = q_cov[3]
        ell.scale.x =  a  # Diameter
        ell.scale.y = b
        ell.scale.z = 0.1
        ell.color = color

        self.clone_pub.publish(MarkerArray(markers=[marker]))
        self.cov_pub.publish(MarkerArray(markers=[ell]))
        self.clone_id += 1
















    def imu_update_cov_cbk(self,x,P):
        msg = self.publish_pose_vector(x[0], x[1], x[2], P)
        self.clone_callback(msg,ColorRGBA(1.0, 1.0, 0.6, 0.3))

    def updated_cov_cbk(self,msg):
        pose_data = self.pose_callback(msg)
        if pose_data is None:
            return  # skip if pose_callback decided not to clone

        x, y, theta, cov3 = pose_data
        msg = self.publish_pose_vector(x, y, theta, cov3)
        self.clone_callback(msg,ColorRGBA(1.0, 1.0, 0.0, 0.7) )

    def SLAM_scan_cbk(self,msg):
        pose_data = self.pose_callback(msg)
        if pose_data is None:
            return  # skip if pose_callback decided not to clone

        x, y, theta, cov3 = pose_data
        msg = self.publish_pose_vector(x, y, theta, cov3)
        self.clone_callback(msg,ColorRGBA(1.0, 0.0, 0.0, 0.7))

    def DR_cbk(self, msg):
        if not self.enable_vis_covar:
             return
        t_now = rospy.Time.now().to_sec()
        if t_now - self.last_clone_time < self.clone_interval:
            return
        
        self.last_clone_time = t_now
        pose_data = self.pose_callback(msg)
        if pose_data is None:
            return  # skip if pose_callback decided not to clone

        x, y, theta, cov3 = pose_data
        msg = self.publish_pose_vector(x, y, theta, cov3)
        self.clone_callback(msg)


    def pose_callback(self, msg):
        
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        _, _, theta = euler_from_quaternion([q.x, q.y, q.z, q.w])
        pose_vec = np.array([[x], [y], [theta]])

        full_cov = np.array(msg.pose.covariance).reshape(6, 6)
        cov3 = full_cov[np.ix_([0, 1, 5], [0, 1, 5])]
        return x, y, theta, cov3
        
        
    def publish_pose_vector(self, x, y, theta, cov3):
        msg = PoseWithCovarianceStamped()
        msg.header.stamp = rospy.Time.now()
        msg.header.frame_id = "world_ned"
        msg.pose.pose.position.x = x
        msg.pose.pose.position.y = y
        msg.pose.pose.position.z = 0.0
        q = quaternion_from_euler(0, 0, theta)
        msg.pose.pose.orientation.x = q[0]
        msg.pose.pose.orientation.y = q[1]
        msg.pose.pose.orientation.z = q[2]
        msg.pose.pose.orientation.w = q[3]

        cov6 = np.zeros((6, 6))
        cov6[0, 0] = cov3[0, 0]
        cov6[0, 1] = cov3[0, 1]
        cov6[1, 0] = cov3[1, 0]
        cov6[1, 1] = cov3[1, 1]
        cov6[5, 5] = cov3[2, 2]
        msg.pose.covariance = cov6.flatten().tolist()

        # self.clone_pub.publish(msg)
        rospy.loginfo("Published cloned pose at (%.2f, %.2f, %.2f)", x, y, theta)
        return msg
    
    def odom_callback(self, msg):
        pose = PoseStamped()
        pose.header = msg.header
        pose.pose = msg.pose.pose

        if self.has_moved_enough(pose.pose):
            self.last_pose = pose.pose
            self.path.poses.append(pose)

            # Check time condition for dropping triangle
            current_time = rospy.Time.now()
            if current_time - self.last_triangle_time >= self.triangle_drop_interval:
                self.publish_triangle_marker(pose)
                self.last_triangle_time = current_time  # update timestamp

            self.path.header.stamp = current_time
            self.path_pub.publish(self.path)

            self.publish_pose_marker(pose)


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

        self.trail_marker.header.frame_id = "odom"
        self.trail_marker.header.stamp = rospy.Time.now()
        self.trail_marker.ns = "pose_trail"
        self.trail_marker.id = 0
        self.trail_marker.type = Marker.LINE_STRIP
        self.trail_marker.action = Marker.ADD
        self.trail_marker.scale.x = 0.1
        self.trail_marker.pose.orientation.w = 1.0
        self.trail_marker.lifetime = rospy.Duration(0)
        self.trail_marker.points = self.pose_markers

        # Gradient color for each point in the line
        self.trail_marker.colors = []
        N = len(self.pose_markers)
        for i in range(N):
            ratio = float(i) / max(1, N - 1)
            color = ColorRGBA()
            color.r = 1.0 - ratio  # Oldest = Red (1.0), Newest = Green (0.0)
            color.g = ratio        # Oldest = 0.0, Newest = Green (1.0)
            color.b = 0.0
            color.a = 0.6
            self.trail_marker.colors.append(color)

        # Wrap in a MarkerArray and publish
        marker_array = MarkerArray()
        marker_array.markers.append(self.trail_marker)
        self.trail.publish(marker_array)

    def publish_triangle_marker(self, pose):
        import math
        from geometry_msgs.msg import Point
        from visualization_msgs.msg import Marker, MarkerArray
        from std_msgs.msg import ColorRGBA
        import tf  # for quaternion conversion

        # Create the triangle marker.
        triangle_marker = Marker()
        triangle_marker.header.frame_id = "odom"
        triangle_marker.header.stamp = rospy.Time.now()
        triangle_marker.ns = "drop_triangles"
        triangle_marker.id = self.drop_marker_id  # assign unique id
        triangle_marker.type = Marker.TRIANGLE_LIST  # triangle list type
        triangle_marker.action = Marker.ADD

        # Rotate marker by 180 degrees about the X-axis.
        # This quaternion corresponds to Euler angles (pi, 0, 0)
        q = tf.transformations.quaternion_from_euler(math.pi, 0, 0)
        triangle_marker.pose.orientation.x = q[0]
        triangle_marker.pose.orientation.y = q[1]
        triangle_marker.pose.orientation.z = q[2]
        triangle_marker.pose.orientation.w = q[3]

        triangle_marker.lifetime = rospy.Duration(0)  # persist indefinitely

        # Set a nonzero scale.
        triangle_marker.scale.x = 0.3
        triangle_marker.scale.y = 0.3
        triangle_marker.scale.z = 0.3

        # Define the size of the equilateral triangle.
        s = 0.2  # side length
        # Compute vertices (triangle defined in its local frame)
        p0 = Point(0.0, s / math.sqrt(3), 0.0)
        p1 = Point(-s / 2.0, -s / (2.0 * math.sqrt(3)), 0.0)
        p2 = Point(s / 2.0, -s / (2.0 * math.sqrt(3)), 0.0)
        triangle_marker.points = [p0, p1, p2]

        # Set the triangle's color (white in this example)
        triangle_marker.color.r = 1.0
        triangle_marker.color.g = 1.0
        triangle_marker.color.b = 1.0
        triangle_marker.color.a = 1.0  # Fully opaque

        # Place the marker at the pose's location.
        triangle_marker.pose.position = pose.pose.position

        # Wrap in a MarkerArray.
        marker_array = MarkerArray()
        marker_array.markers.append(triangle_marker)

        # Publish the MarkerArray.
        self.drop_pub.publish(marker_array)

        # Increment the drop marker id for uniqueness.
        self.drop_marker_id += 1
    
    def clone_callback(self, msg,color=ColorRGBA(0.2, 0.8, 0.2, 0.3)):
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        _, _, theta = tf.transformations.euler_from_quaternion([q.x, q.y, q.z, q.w])

        cov = np.array(msg.pose.covariance).reshape(6, 6)
        cov3 = cov[np.ix_([0,1,5],[0,1,5])]

        # Pose marker
        marker = Marker()
        marker.header.frame_id = "world_ned"
        marker.header.stamp = rospy.Time.now()
        marker.ns = "cloned_pose"
        marker.id = self.clone_id
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position.x = x
        marker.pose.position.y = y
        marker.pose.position.z = 0.0
        marker.pose.orientation = msg.pose.pose.orientation
        marker.scale.x = 0.05
        marker.scale.y = 0.05
        marker.scale.z = 0.05
        marker.color = ColorRGBA(0.1, 0.1, 0.8, 1.0)

        # Covariance ellipse
        eigvals, eigvecs = np.linalg.eig(cov3[:2, :2])
        a = 0.1 * np.sqrt(eigvals[0])
        b = 0.1 * np.sqrt(eigvals[1])
        angle = math.atan2(eigvecs[1, 0], eigvecs[0, 0])
        q_cov = tf.transformations.quaternion_from_euler(0, 0, angle)

        ell = Marker()
        ell.header.frame_id = "world_ned"
        ell.header.stamp = rospy.Time.now()
        ell.ns = "cov_ellipse"
        ell.id = self.clone_id
        ell.type = Marker.CYLINDER
        ell.action = Marker.ADD
        ell.pose.position.x = x
        ell.pose.position.y = y
        ell.pose.position.z = 0.001
        ell.pose.orientation.x = q_cov[0]
        ell.pose.orientation.y = q_cov[1]
        ell.pose.orientation.z = q_cov[2]
        ell.pose.orientation.w = q_cov[3]
        ell.scale.x = a
        ell.scale.y = b
        ell.scale.z = 0.01
        ell.color = color 

        self.clone_pub.publish(MarkerArray(markers=[marker]))
        self.cov_pub.publish(MarkerArray(markers=[ell]))
        self.clone_id += 1

    # def imu_update_clone(self,cov,color=ColorRGBA(1.0, 1.0, 0.6, 0.3)):
    #     ell = Marker()
    #     ell.header.frame_id = "world_ned"
    #     ell.header.stamp = rospy.Time.now()
    #     ell.ns = "cov_ellipse"
    #     ell.id = self.clone_id
    #     ell.type = Marker.CYLINDER
    #     ell.action = Marker.ADD
    #     ell.pose.position.x = x
    #     ell.pose.position.y = y
    #     ell.pose.position.z = 0.001
    #     ell.pose.orientation.x = q_cov[0]
    #     ell.pose.orientation.y = q_cov[1]
    #     ell.pose.orientation.z = q_cov[2]
    #     ell.pose.orientation.w = q_cov[3]
    #     ell.scale.x = a
    #     ell.scale.y = b
    #     ell.scale.z = 0.01
    #     ell.color = color 

    #     self.clone_pub.publish(MarkerArray(markers=[marker]))
    #     self.cov_pub.publish(MarkerArray(markers=[ell]))
    #     self.clone_id += 1
    ###########ICP##############
    # def corrected_pose_cb(self, msg):
    #     x = msg.pose.pose.position.x
    #     y = msg.pose.pose.position.y
    #     q = msg.pose.pose.orientation
    #     _, _, theta = tf.transformations.euler_from_quaternion([q.x, q.y, q.z, q.w])

    #     cov = np.array(msg.pose.covariance).reshape(6, 6)
    #     cov3 = cov[np.ix_([0, 1, 5], [0, 1, 5])]

    #     # Pose marker
    #     marker = Marker()
    #     marker.header.frame_id = "world_ned"
    #     marker.header.stamp = rospy.Time.now()
    #     marker.ns = "icp_pose"
    #     marker.id = self.icp_id
    #     marker.type = Marker.CUBE
    #     marker.action = Marker.ADD
    #     marker.pose.position.x = x
    #     marker.pose.position.y = y
    #     marker.pose.position.z = 0.0
    #     marker.pose.orientation = q
    #     marker.scale.x = 0.05
    #     marker.scale.y = 0.05
    #     marker.scale.z = 0.05
    #     marker.color = ColorRGBA(0.8, 0.3, 0.1, 1.0)

    #     # Covariance ellipse
    #     eigvals, eigvecs = np.linalg.eig(cov3[:2, :2])
    #     a = 0.1 * np.sqrt(eigvals[0])
    #     b = 0.1 * np.sqrt(eigvals[1])
    #     angle = math.atan2(eigvecs[1, 0], eigvecs[0, 0])
    #     q_cov = tf.transformations.quaternion_from_euler(0, 0, angle)

    #     ell = Marker()
    #     ell.header.frame_id = "world_ned"
    #     ell.header.stamp = rospy.Time.now()
    #     ell.ns = "icp_cov"
    #     ell.id = self.icp_id
    #     ell.type = Marker.CYLINDER
    #     ell.action = Marker.ADD
    #     ell.pose.position.x = x
    #     ell.pose.position.y = y
    #     ell.pose.position.z = 0.01
    #     ell.pose.orientation.x = q_cov[0]
    #     ell.pose.orientation.y = q_cov[1]
    #     ell.pose.orientation.z = q_cov[2]
    #     ell.pose.orientation.w = q_cov[3]
    #     ell.scale.x = a
    #     ell.scale.y = b
    #     ell.scale.z = 0.01
    #     ell.color = ColorRGBA(0.9, 0.4, 0.0, 0.6)

    #     self.icp_marker_pub.publish(MarkerArray(markers=[marker]))
    #     self.icp_cov_pub.publish(MarkerArray(markers=[ell]))
    #     self.icp_id += 1



if __name__ == '__main__':
    vis = Visualizer(init_node=True)
    rospy.spin()