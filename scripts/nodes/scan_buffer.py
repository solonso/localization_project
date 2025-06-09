#!/usr/bin/env python3

import numpy as np
import rospy

class ScanBuffer:
    def __init__(self, max_scans):
        self.scans = []       # list of np.array Nx3
        self.poses = []       # list of np.array 3x1
        self.max_scans = rospy.get_param("~max_scans", 11)

    def add(self, cloud_np, pose_np):
        """
        Add a new scan and corresponding pose.

        Args:
            cloud_np: (N,3) numpy array point cloud
            pose_np:  (3,1) numpy array robot pose
        """
        assert cloud_np.ndim == 2 and cloud_np.shape[1] == 3
        assert pose_np.shape == (3, 1)

        self.scans.append(cloud_np)
        self.poses.append(pose_np)

        if len(self.scans) > self.max_scans:
            print("len scans: ", len(self.scans))
            self.scans.pop(0)
            self.poses.pop(0)

    def size(self):
        return len(self.scans)

    def get_last_pair(self):
        """
        Get the latest two scans and poses.

        Returns:
            (prev_cloud, curr_cloud, prev_pose, curr_pose)
        """
        if self.size() < 2:
            return None, None, None, None
        return (self.scans[-2], self.scans[-1], self.poses[-2], self.poses[-1])

    def get(self, i):
        return self.scans[i], self.poses[i]

    def all(self):
        return list(zip(self.scans, self.poses))

    def clear(self):
        self.scans = []
        self.poses = []

