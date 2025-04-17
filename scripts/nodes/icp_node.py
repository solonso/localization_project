#!/usr/bin/env python3
"""
@file icp_node.py
@brief Implements ICP alignment to refine robot pose given consecutive sensor frames.

Responsibilities:
- Subscribe to or receive processed 2D or 3D cloud data
- Run Iterative Closest Point to compute the transform between scans
- Publish or return the transformation for pose updates (e.g., to EKF)
"""

import rospy
import numpy as np
import open3d as o3d
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Float32MultiArray
import sensor_msgs.point_cloud2 as pc2
from plot import plot_np_pc  # Assuming this plots the point cloud
class ICPNode:
    def __init__(self):
        rospy.init_node("icp_node")

        self.prev_cloud = None
        self.curr_cloud = None

        self.icp_covariance = rospy.get_param("~icp_covariance", [0.05, 0.05, 0.02])


        self.registration_thresh = rospy.get_param("~registration_thresh", 0.1)

        rospy.Subscriber("/slam/scan_prev", PointCloud2, self.prev_cb)
        rospy.Subscriber("/slam/scan_curr", PointCloud2, self.curr_cb)

        self.icp_result_pub = rospy.Publisher("/slam/icp_result", Float32MultiArray, queue_size=1)

    def prev_cb(self, msg):
        self.prev_cloud = self.convert_pc2_to_np(msg)

    def curr_cb(self, msg):
        self.curr_cloud = self.convert_pc2_to_np(msg)

        if self.prev_cloud is None or self.curr_cloud is None:
            return
        plot_np_pc(self.prev_cloud, "prev_cloud.png")
        plot_np_pc(self.curr_cloud, "curr_cloud.png")
        displacement, error = self.run_icp(self.curr_cloud, self.prev_cloud)
        rospy.loginfo("ICP displacement: dx=%.3f dy=%.3f dtheta=%.3f RMSE=%.4f",
              displacement[0], displacement[1], displacement[2], error)

        if error > self.registration_thresh:
            rospy.logwarn("ICP error above threshold: %.3f", error)
            return

        # Rk = [0.05, 0.05, 0.02]
        # self.publish_result(displacement, Rk)
        self.publish_result(displacement, self.icp_covariance)


    def run_icp(self, A_np, B_np):
        source = o3d.geometry.PointCloud()
        target = o3d.geometry.PointCloud()
        source.points = o3d.utility.Vector3dVector(A_np)
        target.points = o3d.utility.Vector3dVector(B_np)

        reg = o3d.pipelines.registration.registration_icp(
            source, target, self.registration_thresh,
            np.identity(4),
            o3d.pipelines.registration.TransformationEstimationPointToPoint()
        )

        T = reg.transformation
        dx, dy = T[0, 3], T[1, 3]
        theta = np.arctan2(T[1, 0], T[0, 0])
        return (dx, dy, theta), reg.inlier_rmse

    def convert_pc2_to_np(self, msg):
        return np.array([p[:3] for p in pc2.read_points(msg, field_names=["x", "y", "z"], skip_nans=True)])

    def publish_result(self, displacement, Rk_diag):
        msg = Float32MultiArray()
        msg.data = list(displacement) + list(Rk_diag)
        self.icp_result_pub.publish(msg)

if __name__ == "__main__":
    ICPNode()
    rospy.spin()