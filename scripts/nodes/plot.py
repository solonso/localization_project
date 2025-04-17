import rospy
import os
import numpy as np
from sensor_msgs.msg import PointCloud2
import sensor_msgs.point_cloud2 as pc2
import matplotlib.pyplot as plt

def plot_pc(topic="/octomap_point_cloud_centers", save_path="snapshot_cloud.png"):
    try:
        msg = rospy.wait_for_message(topic, PointCloud2)
        rospy.loginfo("Point cloud message received.")

        # Extract x and y (horizontal plane) for top-down 2D map
        points = []
        for point in pc2.read_points(msg, field_names=["x", "y", "z"], skip_nans=True):
            x, y, _ = point
            points.append([y,x])

        if not points:
            rospy.logwarn("No valid points received from the point cloud.")
            return

        points_array = np.array(points)

        # Plot the x-y projection (top-down)
        plt.figure(figsize=(8, 6))
        plt.scatter(points_array[:, 0], points_array[:, 1], s=1, c='blue')
        plt.xlabel('X [m]')
        plt.ylabel('Y [m]')
        plt.title('2D X-Y Projection of Octomap Point Cloud')
        plt.axis('equal')
        # plt.grid(True)
        plt.savefig(save_path)
        rospy.loginfo(f"Saved 2D map to {save_path}")

    except rospy.ROSException as e:
        rospy.logerr(f"Error while waiting for point cloud message: {e}")
