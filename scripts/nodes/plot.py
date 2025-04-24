import rospy
import os
import numpy as np
from sensor_msgs.msg import PointCloud2
import sensor_msgs.point_cloud2 as pc2
import matplotlib.pyplot as plt

def plot_pc(msg, save_path="snapshot_cloud.png"):
    try: 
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

def plot_np_pc(msg, save_path="snapshot_cloud.png"):
    try: 
        points_array = np.array(msg)

        # Plot the x-y projection (top-down)
        plt.figure(figsize=(8, 6))
        plt.scatter(points_array[:, 1], points_array[:, 0], s=1, c='blue')
        plt.xlabel('X [m]')
        plt.ylabel('Y [m]')
        plt.title('2D X-Y Projection of Octomap Point Cloud')
        plt.axis('equal')
        # plt.grid(True)
        plt.savefig(save_path)
        rospy.loginfo(f"Saved 2D map to {save_path}")

    except rospy.ROSException as e:
        rospy.logerr(f"Error while waiting for point cloud message: {e}")

def plot_two_np_pcs(current_pc, old_pc, save_path="compare_clouds.png"):
    try:
        if current_pc.shape[1] < 2 or old_pc.shape[1] < 2:
            raise ValueError("Each point cloud must have at least 2 columns (X and Y).")

        plt.figure(figsize=(8, 6))
        plt.scatter(old_pc[:, 1], old_pc[:, 0], s=1, c='blue', label='Old (reference)')
        plt.scatter(current_pc[:, 1], current_pc[:, 0], s=1, c='red', label='Current')
        plt.xlabel('X [m]')
        plt.ylabel('Y [m]')
        plt.title('Overlay of Current and Old Point Clouds')
        plt.axis('equal')
        plt.legend()
        plt.savefig(save_path)
        plt.close()
        rospy.loginfo(f"Saved comparison plot to {save_path}")
    except Exception as e:
        rospy.logerr(f"Error plotting point clouds: {e}")
