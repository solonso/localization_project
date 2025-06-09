#!/usr/bin/env python3

import numpy as np
import rospy

class ScanBuffer:
    def __init__(self, max_scans):
        self.scans = []       # list of np.array Nx3
        self.poses = []       # list of np.array 3x1
        self.max_scans = max_scans  # Use the passed parameter, not ROS param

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

        # Automatic trimming disabled - scans will not be automatically removed
        # if len(self.scans) > self.max_scans:
        #     self.scans.pop(0)
        #     self.poses.pop(0)

    def pop_oldest(self):
        """
        Remove the oldest scan and pose from the buffer.
        """
        if len(self.scans) > 0:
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

