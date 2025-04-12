#!/usr/bin/env python3

import rospy
import tf2_ros
from tf2_sensor_msgs.tf2_sensor_msgs import do_transform_cloud
import sensor_msgs.point_cloud2 as pc2
from sensor_msgs.msg import LaserScan, PointCloud2, PointField
from laser_geometry import LaserProjection

class LidarProjectorNode:
    def __init__(self):
        rospy.init_node("lidar_projector_node")

        self.laser_projector = LaserProjection()
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)

        self.pub = rospy.Publisher("/projected_lidar_world", PointCloud2, queue_size=1)
        rospy.Subscriber("/turtlebot/kobuki/sensors/rplidar", LaserScan, self.scan_callback)

        # rospy.loginfo("Lidar projector node initialized.")

    def scan_callback(self, scan_msg):
        # rospy.loginfo("Scan callback triggered. Ranges: %d", len(scan_msg.ranges))
        # rospy.loginfo("Scan frame: %s", scan_msg.header.frame_id)

        try:
            # Project laser scan into sensor frame point cloud
            cloud_sensor = self.laser_projector.projectLaser(scan_msg)
            raw_points = list(pc2.read_points(cloud_sensor, field_names=["x", "y", "z"], skip_nans=True))

            if len(raw_points) == 0:
                # rospy.logwarn("Point cloud is empty.")
                return

            # rospy.loginfo("Projected %d points from laser", len(raw_points))

            # Transform cloud into odometry frame (was 'world' before)
            transform = self.tf_buffer.lookup_transform(
                "odom", cloud_sensor.header.frame_id,
                rospy.Time(0), rospy.Duration(0.5)
            )

            cloud_odom = do_transform_cloud(cloud_sensor, transform)

            # Add constant intensity value
            world_points = list(pc2.read_points(cloud_odom, field_names=["x", "y", "z"], skip_nans=True))
            cloud_with_intensity = [list(p) + [0.5] for p in world_points]

            fields = [
                PointField('x', 0, PointField.FLOAT32, 1),
                PointField('y', 4, PointField.FLOAT32, 1),
                PointField('z', 8, PointField.FLOAT32, 1),
                PointField('intensity', 12, PointField.FLOAT32, 1)
            ]

            msg_out = pc2.create_cloud(cloud_odom.header, fields, cloud_with_intensity)
            msg_out.header.frame_id = "odom"
            self.pub.publish(msg_out)

            # rospy.loginfo("Published transformed cloud.")

        except (tf2_ros.LookupException, tf2_ros.ExtrapolationException) as e:
            rospy.logwarn("TF lookup failed: %s", str(e))

if __name__ == "__main__":
    try:
        node = LidarProjectorNode()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
