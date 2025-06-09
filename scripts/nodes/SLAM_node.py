#!/usr/bin/env python3
import rospy
import numpy as np
from std_msgs.msg import Float32MultiArray, Float64, Header
from sensor_msgs.msg import PointCloud2, JointState, PointField
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseWithCovarianceStamped
from sensor_msgs import point_cloud2 as pc2
from tf.transformations import quaternion_from_euler
from SLAM_core import SLAM
from visualize_node import Visualizer

from std_msgs.msg import Float64MultiArray

import tf2_ros
import tf
from geometry_msgs.msg import TransformStamped
from sensor_msgs.msg import Imu
from dead_reckoning_full_core import DeadReckoningFullCore

import matplotlib
matplotlib.use("Agg")

from plot import plot_two_np_pcs,plot_pc


class SLAMNode:
    def __init__(self):
        rospy.init_node("slam_node")

        # SLAM core and visualization
        self.slam = SLAM(max_poses=rospy.get_param("~max_poses", 11))
        self.visualize = Visualizer(init_node=False)

        # Prediction state
        self.latest_joint_state = None
        self.latest_imu_yaw = None
        self.latest_imu_time = None
        
        # Subscribers
        rospy.Subscriber("/final_scan", PointCloud2, self.scan_cbk)
        # rospy.Subscriber("/slam/icp_result", Float32MultiArray, self.icp_result_cb)
        rospy.Subscriber("/turtlebot/joint_states", JointState, self.joint_state_cb)
        rospy.Subscriber("/imu_yaw", Float64, self.imu_yaw_cb)

        # Publishers
        self.scan_pub_prev = rospy.Publisher("/slam/scan_prev", PointCloud2, queue_size=1)
        self.scan_pub_curr = rospy.Publisher("/slam/scan_curr", PointCloud2, queue_size=1)
        self.corrected_pose_pub = rospy.Publisher("/slam/pose_corrected", Odometry, queue_size=1)
        self.vis_aug_cov = rospy.Publisher("/scan_pose_cov", PoseWithCovarianceStamped, queue_size=1)
        self.vis_updated_cov = rospy.Publisher("/slam/updated_cov", PoseWithCovarianceStamped, queue_size=1)
        self.vis_loop_close_cov = rospy.Publisher("/slam/loop_close_cov", PoseWithCovarianceStamped, queue_size=1)
        self.pose_cov_pub = rospy.Publisher("/current_pose_cov", PoseWithCovarianceStamped, queue_size=1)
        self.aligned_pub = rospy.Publisher("/slam/scan_icp_aligned", PointCloud2, queue_size=1)
        self.imu_update_pub = rospy.Publisher("/slam/imu_update", PoseWithCovarianceStamped, queue_size=1)

        ######
        self.state_log_pub = rospy.Publisher("/slam/state_log", Float64MultiArray, queue_size=10)
        self.slam_traj_pub = rospy.Publisher("/slam/trajectory", PoseWithCovarianceStamped, queue_size=10)
        self.dr_traj_pub = rospy.Publisher("/dr/trajectory", PoseWithCovarianceStamped, queue_size=10)
        rospy.Timer(rospy.Duration(0.2), self.publish_trajectories_cb)

        self.map_pub = rospy.Publisher("/slam/global_map", PointCloud2, queue_size=1)
        rospy.Timer(rospy.Duration(3.0), self.publish_stitched_scan_cb)

        self.global_map_points = []





        # Timers
        # rospy.Timer(rospy.Duration(2), self.predict_and_update_cb)  # 10 Hz
        rospy.Timer(rospy.Duration(2), self.imu_update_cb)
        self.listener = tf.TransformListener()
         
        ############
        # Dead Reckoning Core (moved from DR_node.py)
        self.dr_core = DeadReckoningFullCore(
            wheel_radius=rospy.get_param("~wheel_radius", 0.033),
            wheel_base=rospy.get_param("~wheel_base", 0.23),
            use_imu=rospy.get_param("~use_imu", True)
        )

        # TF Broadcaster (moved from DR_node.py)
        self.tf_broadcaster = tf2_ros.TransformBroadcaster()

    #########FOR TRAJECTORY PUBLISHING##########
    def publish_trajectories_cb(self, event):
        # DR prediction
        if self.latest_joint_state is None:
            return

        pose_vec, cov = self.slam.predict_computation(self.latest_joint_state, self.latest_imu_yaw)
        self.dr_traj_pub.publish(self._build_cov_msg(pose_vec.flatten(), cov))

        # SLAM posterior
        pose_vec, cov = self.slam.get_current_pose_n_cov()
        self.slam_traj_pub.publish(self._build_cov_msg(pose_vec.flatten(), cov))

    ######

    def publish_stitched_scan_cb(self, event):
        if not self.global_map_points:
            return

        all_pts = np.vstack(self.global_map_points)
        header = Header()
        header.stamp = rospy.Time.now()
        header.frame_id = "odom"
        fields = [
            PointField('x', 0, PointField.FLOAT32, 1),
            PointField('y', 4, PointField.FLOAT32, 1),
            PointField('z', 8, PointField.FLOAT32, 1)
        ]
        cloud_msg = pc2.create_cloud(header, fields, all_pts.tolist())
        self.map_pub.publish(cloud_msg)



    def predict_and_update_cb(self, event):
        if self.latest_joint_state is None:
            return

        pose_vec, cov = self.slam.predict_computation(self.latest_joint_state, self.latest_imu_yaw)
        x, y, theta = pose_vec.flatten()

        # Publish DR TF and Odometry
        self.publish_dr_odometry(x, y, theta, cov)
        self.publish_dr_tf(x, y, theta)

        use_pred = rospy.get_param("/visualize_dr_cov", True)
        if use_pred:
            self.publish_pose_cov(pose_vec, cov)

        # Do IMU update if recent
        if self.latest_imu_yaw is not None:
            if rospy.Time.now() - self.latest_imu_time < rospy.Duration(0.2):
                noisy_imu = self.latest_imu_yaw.data
                success = self.slam.update_with_imu(noisy_imu)
                if success:
                    pose_vec, cov = self.slam.get_current_pose_n_cov()
                    self.imu_update_pub.publish(self._build_cov_msg(pose_vec.flatten(), cov))

    # def imu_yaw_cb(self, msg):
    #     self.latest_imu_yaw = msg   #noise
    #     self.latest_imu_time = rospy.Time.now()

    def predict_and_publish(self):
        if self.latest_joint_state is None:
            return

        pose_vec, cov = self.slam.predict_computation(self.latest_joint_state, self.latest_imu_yaw)
        x, y, theta = pose_vec.flatten()

        self.publish_dr_odometry(x, y, theta, cov)
        self.publish_dr_tf(x, y, theta)
        self.publish_pose_cov(pose_vec, cov)


    def imu_update_cb(self, event):
        if self.latest_joint_state is None:
            return

        pose_vec, cov = self.slam.predict_computation(self.latest_joint_state, self.latest_imu_yaw)
        x, y, theta = pose_vec.flatten()

        self.publish_dr_odometry(x, y, theta, cov)
        self.publish_dr_tf(x, y, theta)

        use_pred = rospy.get_param("/visualize_dr_cov", True)
        if use_pred:
            self.publish_pose_cov(pose_vec, cov)

        if self.latest_imu_yaw is not None:
            if rospy.Time.now() - self.latest_imu_time < rospy.Duration(0.2):
                noisy_imu = self.latest_imu_yaw.data
                success = self.slam.update_with_imu(noisy_imu)
                if success:
                    pose_vec, cov = self.slam.get_current_pose_n_cov()
                    self.imu_update_pub.publish(self._build_cov_msg(pose_vec.flatten(), cov))
                    #####
                    msg = Float64MultiArray()
                    msg.data = np.concatenate([pose_vec.flatten(), np.diag(cov)]).tolist()
                    self.state_log_pub.publish(msg)

                     # 🔁 Reset DR state here
                    self.slam.dr_core.reset_to(*pose_vec.flatten(), cov)



    def imu_yaw_cb(self, msg):
        self.latest_imu_yaw = msg
        self.latest_imu_time = rospy.Time.now()
        self.dr_core.process_imu_yaw(msg)


    def joint_state_cb(self, msg):
        self.latest_joint_state = msg
        self.predict_and_publish()
    ######################################
    # def displacement_guess(self, prev_pose, curr_pose):
    #     T_prev = self.slam.pose_to_transform_matrix(*prev_pose.flatten())
    #     T_curr = self.slam.pose_to_transform_matrix(*curr_pose.flatten())
    #     T = np.linalg.inv(T_prev) @ T_curr
    #     x = T[0,-1] 
    #     y =T[1,-1]
    #     T[0,-1] = y
    #     T[1,-1] = x
    #     return  T
    def displacement_guess(self, prev_pose, curr_pose):
        """
        Returns relative transform T_rel such that:
        T_curr ≈ T_prev @ T_rel
        So T_rel = inv(T_prev) @ T_curr
        """
        T_prev = self.slam.pose_to_transform_matrix(*prev_pose.flatten())
        T_curr = self.slam.pose_to_transform_matrix(*curr_pose.flatten())
        T_rel = np.linalg.inv(T_prev) @ T_curr
        return T_rel

    def get_transform(self,src='/odom', trg='/turtlebot/kobuki/base_footprint', timeout=1.0):
        
        # wait for the transform to become available
        self.listener.waitForTransform(trg,src , rospy.Time(0), rospy.Duration(timeout))
        # lookupTransform(target, source, time) → transform of source in target
        trans, rot = self.listener.lookupTransform(trg,src,  rospy.Time(0))

        # build 4×4 matrix
        T = tf.transformations.quaternion_matrix(rot)  # fills top‐left 3×3
        T[0:3, 3] = np.array(trans)                    # set translation

        return T
    
    def transform_cloud(self, cloud_odom,src,tgt):
        """
        :param cloud_odom: Nx3 numpy array of points in the odom frame
        :returns:          Nx3 numpy array of points in the camera frame
        """
        # 1) get T_cam_odom
        T_cam_odom = self.get_transform(src,tgt)

        # 2) make homogeneous (Nx4)
        N = cloud_odom.shape[0]
        hom = np.hstack((cloud_odom, np.ones((N,1))))  # [x,y,z,1]
        # plot_two_np_pcs(cloud_odom, cloud_odom, "transformed1.png")
        # 3) apply transform
        cam_hom = (hom @ T_cam_odom.T)                # Nx4
        
        # plot_two_np_pcs(cam_hom, cam_hom, "transformed1.png")
        # 4) drop w coordinate
        return cam_hom[:, :3]
    
    def transform_pcd(self, pcd, xk):
        """
        this function applies a transformation on a numpy array of point clouds and returns the 
        transformed point cloud in the new frame

        :param pcd: the cloud of points to be transformed
        :type pcd: 2D numpy array
        :param xk: rthe robot's current pose
        :type xk: 2D numpy array
        """

        augmented_array = np.ones((pcd.shape[0], 4))
        augmented_array[:,:-1] = pcd

        # compute the transformation matrix btw between the robot and the lidar
        wTr = np.array([[np.cos(xk[2,0]), -np.sin(xk[2,0]), 0, xk[0,0] ], 
                [np.sin(xk[2,0]), np.cos(xk[2,0]), 0, xk[1,0]] , 
                [0, 0, 1, 0], 
                [0, 0, 0, 1]])

        transformed_array = np.dot(np.linalg.inv(wTr), augmented_array.T).T

        # Select all rows and all but the last column
        transformed_array = transformed_array[:, :-1]

        return transformed_array
     

    def scan_cbk(self, msg):
        # === Augment SLAM state with new scan ===
        scan_np = np.array([p[:3] for p in pc2.read_points(msg, field_names=["x", "y", "z"], skip_nans=True)])
        scan_np_xk = self.transform_cloud(scan_np, "/turtlebot/kobuki/base_footprint", "/odom") # NOTE
        updated, pose_cov = self.slam.augment_scan(scan_np)
        
        pose, cov = pose_cov[:3], pose_cov[3]
        self.publish_pose_with_cov(pose, cov)

        if not updated:
            return

        # === Prepare scans and poses ===
        prev_cloud_np, prev_pose = self.slam.scan_buffer.get(-2)
        curr_cloud_np, curr_pose = self.slam.scan_buffer.get(-1)

        curr_cloud_odom = self.transform_pcd(curr_cloud_np, curr_pose)
        prev_cloud_odom = self.transform_pcd(prev_cloud_np, prev_pose)
        plot_two_np_pcs(curr_cloud_odom, prev_cloud_odom, "transformed1.png")
        self.publish_scans(prev_cloud_odom, curr_cloud_odom)

        T_rel = self.displacement_guess(curr_pose,prev_pose)

        # === Run ICP registration ===
        (dx, dy, dtheta), fitness, aligned_rel = self.slam.icp_reg(
            curr_scan=curr_cloud_np,
            prev_scan=prev_cloud_np,
            T_rel=T_rel,
            mode="point_to_point"
        )
        
        # aligned_rel_odom = self.transform_pcd(aligned_rel, prev_pose)
        # plot_two_np_pcs(aligned_rel_odom, prev_cloud_odom, "ICP Aligned in Odom")
        aligned_rel_odom = aligned_rel

        rospy.loginfo(f"ICP Results:")
        rospy.loginfo(f"  dx: {dx}, dy: {dy}, dtheta: {dtheta}")
        rospy.loginfo(f"  Fitness: {fitness}")

        if fitness > 0.75: # NOTE: it was 0.75
            self.publish_aligned_cloud(aligned_rel_odom)
            self.global_map_points.append(aligned_rel_odom)

            theta = self.slam.wrap_angle(np.arctan2(np.sin(curr_pose[2, 0]), np.cos(curr_pose[2, 0])))
            R = np.array([[np.cos(theta), np.sin(theta)],
                        [-np.sin(theta), np.cos(theta)]])
            dx_odom, dy_odom = R @ np.array([dx, dy])
            zp_odom = (dx_odom, dy_odom, self.slam.wrap_angle(dtheta))

            NxK, NPk = self.slam.scan_update(zp=zp_odom)
            self.publish_updated_pose_with_cov(NxK, NPk)
            self.slam_traj_pub.publish(self._build_cov_msg(NxK.flatten(), NPk))

            msg = Float64MultiArray()
            msg.data = np.concatenate([NxK.flatten(), np.diag(NPk)]).tolist()
            self.state_log_pub.publish(msg)

            self.slam.dr_core.reset_to(*NxK, NPk)

        # === Loop closure ===
        if self.slam.scan_buffer.size() < 3:
            return

        loop_pose, loop_cov, score, idx = self.try_loop_closure(curr_cloud_np, curr_pose)
        
        if loop_pose is not None:
            rospy.loginfo(f"[Loop Closure] Match with scan {idx} — score {score:.2f}")
            self.publish_loop_close_cov(loop_pose, loop_cov)
            self.slam_traj_pub.publish(self._build_cov_msg(loop_pose.flatten(), loop_cov))

            msg = Float64MultiArray()
            msg.data = np.concatenate([loop_pose.flatten(), np.diag(loop_cov)]).tolist()
            self.state_log_pub.publish(msg)
 
        else:
            rospy.loginfo(f"[Loop Closure] No match found (best score: {score:.2f})")
        #################################################################################################
    
 
    
    def try_loop_closure(self, current_scan, current_pose):
        best_score = 0
        best_idx = -1
        best_T_icp = None  # Store the best ICP transformation

        # Search nearby candidates  
        candidate_indices = list(range(self.slam.scan_buffer.size()-1))
        
        for i in candidate_indices:
            past_scan, past_pose = self.slam.scan_buffer.get(i)
            T_rel = self.displacement_guess(current_pose,past_pose)
            T_icp, score, _ = self.slam.icp_reg(current_scan, past_scan, T_rel, "point_to_point")
            
            if score > best_score:
                best_score = score
                best_idx = i
                best_T_icp = T_icp  # Retain refined transformation
 
        threshold = 0.8

        if best_score > threshold and best_T_icp is not None:
            dx, dy = best_T_icp[0], best_T_icp[1]
            dtheta = self.slam.wrap_angle(best_T_icp[2])
            zp = np.array([[dx], [dy], [dtheta]])

            # Pass best_idx to link poses correctly
            NxK, NPk = self.slam.scan_update(zp, loop_index=best_idx)
            return NxK, NPk, best_score, best_idx

        return None, None, best_score, None

    def publish_aligned_cloud(self, cloud_np):
        header = Header()
        header.stamp = rospy.Time.now()
        header.frame_id = "turtlebot/kobuki/rplidar"
        fields = [
            PointField('x', 0, PointField.FLOAT32, 1),
            PointField('y', 4, PointField.FLOAT32, 1),
            PointField('z', 8, PointField.FLOAT32, 1)
        ]
        cloud_msg = pc2.create_cloud(header, fields, cloud_np.tolist())
        self.aligned_pub.publish(cloud_msg)

    def publish_corrected_pose(self, pose):
        odom = Odometry()
        odom.header.stamp = rospy.Time.now()
        odom.header.frame_id = "odom"
        odom.child_frame_id = "turtlebot/base_footprint"
        odom.pose.pose.position.x = pose[0]
        odom.pose.pose.position.y = pose[1]
        odom.pose.pose.position.z = 0.0
        theta = np.arctan2(np.sin(theta), np.cos(theta))

        q = quaternion_from_euler(0, 0, pose[2])
        odom.pose.pose.orientation.x = q[0]
        odom.pose.pose.orientation.y = q[1]
        odom.pose.pose.orientation.z = q[2]
        odom.pose.pose.orientation.w = q[3]
        self.corrected_pose_pub.publish(odom)

    def publish_pose_with_cov(self, pose, cov):
        msg = self._build_cov_msg(pose, cov)
        self.vis_aug_cov.publish(msg)

    def publish_loop_close_cov(self, pose, cov):
        msg = self._build_cov_msg(pose, cov)
        self.vis_loop_close_cov.publish(msg)

    def publish_updated_pose_with_cov(self, pose, cov):
        msg = self._build_cov_msg(pose, cov)
        self.vis_updated_cov.publish(msg)

    def publish_pose_cov(self, pose_vec, cov):
        msg = self._build_cov_msg(pose_vec.flatten(), cov)
        self.pose_cov_pub.publish(msg)
        # rospy.loginfo("Published /current_pose_cov")
        # rospy.loginfo("Published red DR prediction")


    def _build_cov_msg(self, pose, cov):
        msg = PoseWithCovarianceStamped()
        msg.header.stamp = rospy.Time.now()
        msg.header.frame_id = "odom"
        x, y, theta = pose
        ####
        theta = np.arctan2(np.sin(theta), np.cos(theta))

        msg.pose.pose.position.x = x
        msg.pose.pose.position.y = y
        q = quaternion_from_euler(0, 0, theta)
        msg.pose.pose.orientation.x = q[0]
        msg.pose.pose.orientation.y = q[1]
        msg.pose.pose.orientation.z = q[2]
        msg.pose.pose.orientation.w = q[3]
        cov6 = np.zeros((6, 6))
        cov6[0, 0] = cov[0, 0]
        cov6[1, 1] = cov[1, 1]
        cov6[5, 5] = cov[2, 2]
        msg.pose.covariance = cov6.flatten().tolist()
        return msg

    def publish_scans(self, scan1, scan2, frame="turtlebot/kobuki/rplidar"):
        def make_cloud(points):
            header = Header(stamp=rospy.Time.now(), frame_id=frame)
            fields = [
                PointField('x', 0, PointField.FLOAT32, 1),
                PointField('y', 4, PointField.FLOAT32, 1),
                PointField('z', 8, PointField.FLOAT32, 1)
            ]
            return pc2.create_cloud(header, fields, points)

        self.scan_pub_prev.publish(make_cloud(scan1.tolist()))
        self.scan_pub_curr.publish(make_cloud(scan2.tolist()))

    def publish_dr_odometry(self, x, y, theta, P):
        odom = Odometry()
        odom.header.stamp = rospy.Time.now()
        odom.header.frame_id = "odom"
        odom.child_frame_id = "turtlebot/kobuki/base_footprint"
        odom.pose.pose.position.x = x
        odom.pose.pose.position.y = y
        odom.pose.pose.position.z = 0.0

        theta = np.arctan2(np.sin(theta), np.cos(theta))


        q = quaternion_from_euler(0, 0, theta)
        odom.pose.pose.orientation.x = q[0]
        odom.pose.pose.orientation.y = q[1]
        odom.pose.pose.orientation.z = q[2]
        odom.pose.pose.orientation.w = q[3]

        pose_cov = np.zeros((6, 6))
        pose_cov[0, 0] = P[0, 0]
        pose_cov[1, 1] = P[1, 1]
        pose_cov[5, 5] = P[2, 2]
        odom.pose.covariance = pose_cov.flatten().tolist()

        odom.twist.twist.linear.x = 0.0
        odom.twist.twist.angular.z = 0.0
        odom.twist.covariance = np.zeros(36).tolist()

        self.corrected_pose_pub.publish(odom)

    def publish_dr_tf(self, x, y, theta):
        tf_msg = TransformStamped()
        tf_msg.header.stamp = rospy.Time.now()
        tf_msg.header.frame_id = 'odom'
        tf_msg.child_frame_id = 'turtlebot/kobuki/base_footprint'
        tf_msg.transform.translation.x = x
        tf_msg.transform.translation.y = y
        tf_msg.transform.translation.z = 0.0

        theta = np.arctan2(np.sin(theta), np.cos(theta))


        q = quaternion_from_euler(0, 0, theta)
        tf_msg.transform.rotation.x = q[0]
        tf_msg.transform.rotation.y = q[1]
        tf_msg.transform.rotation.z = q[2]
        tf_msg.transform.rotation.w = q[3]

        self.tf_broadcaster.sendTransform(tf_msg)
    
    def publish_pose_covariance(self, x, y, theta, P):
        msg = PoseWithCovarianceStamped()
        msg.header.stamp = rospy.Time.now()
        msg.header.frame_id = 'odom'
        msg.pose.pose.position.x = x
        msg.pose.pose.position.y = y
        msg.pose.pose.position.z = 0.0

        theta = np.arctan2(np.sin(theta), np.cos(theta))


        q = quaternion_from_euler(0, 0, theta)
        msg.pose.pose.orientation.x = q[0]
        msg.pose.pose.orientation.y = q[1]
        msg.pose.pose.orientation.z = q[2]
        msg.pose.pose.orientation.w = q[3]

        cov = np.zeros((6, 6))
        cov[0, 0] = P[0, 0]
        cov[1, 1] = P[1, 1]
        cov[5, 5] = P[2, 2]
        msg.pose.covariance = cov.flatten().tolist()

        self.pose_cov_pub.publish(msg)




if __name__ == "__main__":
    SLAMNode()
    rospy.spin()