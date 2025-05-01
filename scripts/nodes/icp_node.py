#!/usr/bin/env python3

import rospy
import numpy as np
import open3d as o3d
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Float32MultiArray, Header
from sensor_msgs.msg import PointField
import sensor_msgs.point_cloud2 as pc2 
from plot import plot_np_pc, plot_two_np_pcs

class ICP:
    def __init__(self, registration_thresh=1.0):
        self.registration_thresh = registration_thresh
        
    def icp_reg(self, curr_scan, prev_scan):
        source = o3d.geometry.PointCloud()
        target = o3d.geometry.PointCloud()
        source.points = o3d.utility.Vector3dVector(curr_scan)
        target.points = o3d.utility.Vector3dVector(prev_scan)

        criteria = o3d.pipelines.registration.ICPConvergenceCriteria(
            max_iteration=50, relative_fitness=1e-6, relative_rmse=1e-6
        )
        reg = o3d.pipelines.registration.registration_icp(
            source, target, self.registration_thresh, np.identity(4),
            o3d.pipelines.registration.TransformationEstimationPointToPoint(),
            criteria
        )

        T = reg.transformation
        dx, dy = T[0, 3], T[1, 3]
        theta = np.arctan2(T[1, 0], T[0, 0])
        aligned = source.transform(T)
        aligned_np = np.asarray(aligned.points)

        return (dx, dy, theta), reg.fitness, aligned_np

    def convert_pc2_to_np(self, msg):
        return np.array([
            [p[0], p[1], p[2]] 
            for p in pc2.read_points(msg, field_names=["x", "y", "z"], skip_nans=True)
        ])
