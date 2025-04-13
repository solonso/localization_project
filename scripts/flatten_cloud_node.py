#!/usr/bin/env python3

import rospy
import sensor_msgs.point_cloud2 as pc2
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import Header
import numpy as np

class FlattenPointCloud:
    def __init__(self):
        rospy.init_node("flatten_cloud_node")
        self.sub = rospy.Subscriber("/filtered_cloud", PointCloud2, self.callback, queue_size=1)
        self.pub = rospy.Publisher("/cloud_2d", PointCloud2, queue_size=1)

    def callback(self, msg):
        # Read and filter points
        raw_points = list(pc2.read_points(msg, field_names=("x", "y", "z"), skip_nans=True))
        points = np.array(raw_points, dtype=np.float32)

        if points.size == 0:
            rospy.logwarn("Empty or invalid point cloud received.")
            return

        # Flatten: set z = 0.0
        points[:, 2] = 0.0

        # Final check: remove any non-finite points (safety redundancy)
        valid_mask = np.all(np.isfinite(points), axis=1)
        flat_points = points[valid_mask]

        if flat_points.shape[0] == 0:
            rospy.logwarn("All points invalid after flattening.")
            return

        # Create PointCloud2
        header = Header()
        header.stamp = rospy.Time.now()
        header.frame_id = msg.header.frame_id

        fields = [
            PointField('x', 0, PointField.FLOAT32, 1),
            PointField('y', 4, PointField.FLOAT32, 1),
            PointField('z', 8, PointField.FLOAT32, 1)
        ]

        cloud_msg = pc2.create_cloud(header, fields, flat_points)
        self.pub.publish(cloud_msg)


if __name__ == "__main__":
    FlattenPointCloud()
    rospy.spin()
