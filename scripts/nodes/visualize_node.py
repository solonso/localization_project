#!/usr/bin/env python3

"""
@file visualizer.py
@brief Node for visualizing robot state, trajectories, and sensor data (e.g., in RViz).

Responsibilities:
- Subscribe to pose or map topics from the SLAM pipeline
- Publish interactive markers, shapes, or paths for debugging
- Optionally display laser scans, point clouds, or the entire map
"""


import rospy
import math
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseStamped, Point
from visualization_msgs.msg import Marker, MarkerArray
from std_msgs.msg import ColorRGBA

class Visualizer:
    def __init__(self):
        rospy.init_node('visualizer', anonymous=True)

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

if __name__ == '__main__':
    vis = Visualizer()
    rospy.spin()