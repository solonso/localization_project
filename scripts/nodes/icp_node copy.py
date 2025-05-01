#!/usr/bin/env python3

import rospy
import numpy as np
import open3d as o3d
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Float32MultiArray, Header
from sensor_msgs.msg import PointField
import sensor_msgs.point_cloud2 as pc2
from scan_buffer import ScanBuffer
from plot import plot_np_pc, plot_two_np_pcs

class ICPNodeold(ScanBuffer):
    def __init__(self, max_scans=11):
        super().__init__(max_scans=max_scans)
        rospy.init_node("icp_node")

        # Parameters
        self.icp_covariance = rospy.get_param("~icp_covariance", [0.05, 0.05, 0.02])
        self.registration_thresh = rospy.get_param("~registration_thresh", 0.7)

        # ROS topics
        rospy.Subscriber("/slam/scan_prev", PointCloud2, self.prev_cb)
        rospy.Subscriber("/slam/scan_curr", PointCloud2, self.curr_cb)

        self.icp_result_pub = rospy.Publisher("/slam/icp_result", Float32MultiArray, queue_size=1)
        self.aligned_pub = rospy.Publisher("/slam/scan_icp_aligned", PointCloud2, queue_size=1)

    def prev_cb(self, msg):
        prev_np = self.convert_pc2_to_np(msg) 

    def curr_cb(self, msg):
        curr_np = self.convert_pc2_to_np(msg) 

        if len(self.scans) < 2:
            return

        plot_two_np_pcs(current_pc=self.get(-1)[0], old_pc=self.get(-2)[0])
        displacement, fitness, aligned_np = self.icp_reg(-1, -2)

        rospy.loginfo("ICP displacement: dx=%.3f dy=%.3f dtheta=%.3f fitness=%.4f",
                      displacement[0], displacement[1], displacement[2], fitness)

        if fitness < self.registration_thresh:
            rospy.logwarn("ICP fitness below threshold %.3f", self.registration_thresh)
            return

        self.publish_result(displacement, self.icp_covariance)
        self.publish_cloud(aligned_np)

    def icp_reg(self, idx_curr, idx_prev):
        A_np = self.get(idx_curr)[0]
        B_np = self.get(idx_prev)[0]

        source = o3d.geometry.PointCloud()
        target = o3d.geometry.PointCloud()
        source.points = o3d.utility.Vector3dVector(A_np)
        target.points = o3d.utility.Vector3dVector(B_np)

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
        return np.array([p[:3] for p in pc2.read_points(msg, field_names=["x", "y", "z"], skip_nans=True)])

    def publish_result(self, displacement, Rk_diag):
        msg = Float32MultiArray()
        msg.data = list(displacement) + list(Rk_diag)
        self.icp_result_pub.publish(msg)

    def publish_cloud(self, cloud_np):
        header = Header()
        header.stamp = rospy.Time.now()
        header.frame_id = "world_ned"
        fields = [
            PointField('x', 0, PointField.FLOAT32, 1),
            PointField('y', 4, PointField.FLOAT32, 1),
            PointField('z', 8, PointField.FLOAT32, 1)
        ]
        cloud_msg = pc2.create_cloud(header, fields, cloud_np.tolist())
        self.aligned_pub.publish(cloud_msg)

if __name__ == "__main__":
    node = ICPNode()
    rospy.spin()
