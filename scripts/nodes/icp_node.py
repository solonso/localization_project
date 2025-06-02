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
    

    def icp_reg(self, curr_scan, prev_scan, T_rel, mode="point_to_point"):
        source = o3d.geometry.PointCloud()
        target = o3d.geometry.PointCloud()
        source.points = o3d.utility.Vector3dVector(curr_scan)
        target.points = o3d.utility.Vector3dVector(prev_scan)

        # Optional voxel downsampling
        voxel_size = 0.02
        source = source.voxel_down_sample(voxel_size)
        target = target.voxel_down_sample(voxel_size)

        # Select estimation method
        if mode == "point_to_plane":
            radius = voxel_size * 2
            source.estimate_normals(
                search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=30))
            target.estimate_normals(
                search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=30))
            estimation = o3d.pipelines.registration.TransformationEstimationPointToPlane()
        elif mode == "point_to_point":
            estimation = o3d.pipelines.registration.TransformationEstimationPointToPoint()
        else:
            raise ValueError(f"Unsupported ICP mode: {mode}")

        # ICP parameters
        avg_nn_dist = np.mean(source.compute_nearest_neighbor_distance())
        distance_threshold = 0.25
        criteria = o3d.pipelines.registration.ICPConvergenceCriteria(
            max_iteration=200,
            relative_fitness=1e-4,
            relative_rmse=1e-4
        )

        # Perform ICP
        reg = o3d.pipelines.registration.registration_icp(
            source, target, distance_threshold, T_rel,
            estimation, criteria
        )

        # Extract final result
        # T = reg.transformation
        # dx, dy = T[0, 3], T[1, 3]
        # theta = np.arctan2(T[1, 0], T[0, 0])
        # theta = np.arctan2(np.sin(theta), np.cos(theta))
        # aligned_np = np.asarray(source.transform(T).points)

        # return (dx, dy, theta), reg.fitness, aligned_np

        T = reg.transformation
        dx, dy = T[0, 3], T[1, 3]
        theta = np.arctan2(T[1, 0], T[0, 0])
        theta = np.arctan2(np.sin(theta), np.cos(theta))  # ← wrapped angle

        aligned_np = np.asarray(source.transform(T).points)
        return (dx, dy, theta), reg.fitness, aligned_np


        
    # def icp_reg(self, curr_scan, prev_scan,T_rel):
    #     source = o3d.geometry.PointCloud()
    #     target = o3d.geometry.PointCloud()
    #     source.points = o3d.utility.Vector3dVector(curr_scan)
    #     target.points = o3d.utility.Vector3dVector(prev_scan)

    #     criteria = o3d.pipelines.registration.ICPConvergenceCriteria(
    #         max_iteration=200, relative_fitness=1e-4, relative_rmse=1e-4
    #     )
    #     reg = o3d.pipelines.registration.registration_icp(
    #         source, target, 0.25, T_rel,
    #         o3d.pipelines.registration.TransformationEstimationPointToPoint(),
    #         criteria
    #     )

    #     T = reg.transformation
    #     dx, dy = T[0, 3], T[1, 3]
    #     theta = np.arctan2(T[1, 0], T[0, 0])
    #     aligned = source.transform(T)
    #     aligned_np = np.asarray(aligned.points)

    #     return (dx, dy, theta), reg.fitness, aligned_np
    
    # def icp_reg(self, curr_scan, prev_scan, T_rel, mode="point_to_point"):
 
    #     source = o3d.geometry.PointCloud()
    #     target = o3d.geometry.PointCloud()
    #     source.points = o3d.utility.Vector3dVector(curr_scan)
    #     target.points = o3d.utility.Vector3dVector(prev_scan)

    #     # Downsample
    #     voxel_size = 0.02
    #     source = source.voxel_down_sample(voxel_size)
    #     target = target.voxel_down_sample(voxel_size)

    #     if mode == "point_to_plane":
    #         # Estimate normals for both
    #         radius = voxel_size * 2
    #         source.estimate_normals(
    #             search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=30))
    #         target.estimate_normals(
    #             search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=30))
    #         estimation = o3d.pipelines.registration.TransformationEstimationPointToPlane()
    #     elif mode == "point_to_point":
    #         estimation = o3d.pipelines.registration.TransformationEstimationPointToPoint()
    #     else:
    #         raise ValueError(f"Unsupported ICP mode: {mode}")

    #     # ICP parameters
    #     distance_threshold = voxel_size * 5
    #     criteria = o3d.pipelines.registration.ICPConvergenceCriteria(
    #         max_iteration=200, relative_fitness=1e-4, relative_rmse=1e-4
    #     )

    #     # ICP
    #     reg = o3d.pipelines.registration.registration_icp(
    #         source, target, distance_threshold, T_rel, estimation, criteria
    #     )

    #     T = reg.transformation

    #     dx, dy = T[0, 3], T[1, 3]
    #     theta = np.arctan2(T[1, 0], T[0, 0])

    #     aligned_np = np.asarray(source.transform(T).points)

    #     # Debug view
    #     o3d.visualization.draw_geometries([
    #         source.transform(T), target
    #     ], window_name=f"ICP ({mode}) - Fitness: {reg.fitness:.2f}")

    #     return (dx, dy, theta), reg.fitness, aligned_np

    def convert_pc2_to_np(self, msg):
        return np.array([
            [p[0], p[1], p[2]] 
            for p in pc2.read_points(msg, field_names=["x", "y", "z"], skip_nans=True)
        ])
