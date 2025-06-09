#!/usr/bin/env python3
import rospy
import numpy as np
from geometry_msgs.msg import Twist
from std_msgs.msg import Bool
from sensor_msgs.msg import PointCloud2, LaserScan
from std_srvs.srv import Empty
from plot import plot_pc  # Assuming this plots the point cloud

class Explorer:
    def __init__(self):
        rospy.init_node("explore_node")
        
        # === Publishers ===
        self.cmd_pub = rospy.Publisher("/turtlebot/kobuki/commands/velocity", Twist, queue_size=1)
        self.bridge_pub = rospy.Publisher("/bridge_activation", Bool, queue_size=1, latch=True)
        
        # === Parameters ===
        self.scan_interval = rospy.get_param("~scan_interval", 15)  # How often to scan (in seconds)
        self.stitch_time = rospy.get_param("~stitch_time", 2)     # How often to stitch while scanning
        self.rate = rospy.Rate(10)  # Loop rate

        # === PointCloud Handling ===
        self.sub = rospy.Subscriber("/filtered_cloud", PointCloud2, self.cloud_cb, queue_size=1)
        self.exploration_cloud_pub = rospy.Publisher('/exploration_cloud_in', PointCloud2, queue_size=1)
        self.latest_cloud_msg = None
        rospy.Timer(rospy.Duration(self.stitch_time), self.stitch_cb)
 
        self.octomap_sub = rospy.Subscriber("/octomap_point_cloud_centers", PointCloud2, self.octomap_cb, queue_size=1)
        self.stitched_pc = None
        self.final_scan = rospy.Publisher("/final_scan", PointCloud2, queue_size=1)

        # === NEW FEATURE: lidar Handling ===
        self.lidar_pc_sub = rospy.Subscriber("/lidar_pointcloud", PointCloud2, self.lidar_pc_cb)
        self.last_lidar_pc = None
        self.last_lidar_time = None

        # scan only on demand
        rospy.Subscriber("/teleop_scan", Bool, self.scan_trigger_cb)

        rospy.set_param("/scan_mode", False)

    def lidar_pc_cb(self, pc_msg):
        self.last_lidar_pc = pc_msg
        # current_time = pc_msg.header.stamp.to_sec()
        # if self.last_lidar_time is None or (current_time - self.last_lidar_time > 1):
        #     self.last_lidar_pc = pc_msg
        #     self.final_scan.publish(pc_msg)
        #     self.last_lidar_time = current_time
        

    def scan_trigger_cb(self, msg):
        if msg.data:
            # Fire off one full scan
            rospy.loginfo("Teleop scan msg received")
            # self.start_scan()
            # self.rotate_in_place()
            # self.stop_scan()
            self.final_scan.publish(self.last_lidar_pc)

    def octomap_cb(self, msg):
        self.stitched_pc = msg

    def cloud_cb(self, msg):
        # if rospy.get_param("scan_mode"):
        if rospy.get_param("/scan_mode", False):
            self.latest_cloud_msg = msg

    def stitch_cb(self, event):
        if rospy.get_param("/scan_mode", False) and self.latest_cloud_msg is not None:
            rospy.loginfo("Explorer: Stitching and publishing point cloud to OctoMap.")
            self.exploration_cloud_pub.publish(self.latest_cloud_msg)
             

    # def rotate_in_place(self):
    #     angular_speed = rospy.get_param("~scan_speed", -0.3)  # rad/s
    #     rospy.loginfo("Explorer: Starting 360° rotation for scanning.")
        
    #     rotation_time = 2 * np.pi / abs(angular_speed)
    #     rospy.set_param("/scan_mode", True)

    #     cmd = Twist(); cmd.angular.z = angular_speed
    #     start_time = rospy.Time.now()

    #     while not rospy.is_shutdown() and (rospy.Time.now() - start_time).to_sec() < rotation_time:
    #         self.cmd_pub.publish(cmd)
    #         self.rate.sleep()
    #     rospy.set_param("/scan_mode", False)

    #     # Stop rotation
    #     cmd.angular.z = 0
    #     self.cmd_pub.publish(cmd)
    #     rospy.sleep(0.5)
    #     if self.stitched_pc is not None:
    #         plot_pc(self.stitched_pc) 

    #     self.final_scan.publish(self.stitched_pc)
    #     rospy.loginfo("Explorer: Scan rotation complete.")
    def rotate_in_place(self):
        angular_speed = rospy.get_param("~scan_speed", -0.3)  # rad/s
        angle_step = 2 * np.pi / 5  # 72 degrees in radians
        rospy.loginfo("Explorer: Starting segmented 360° rotation (5 steps of 72° each).")

        cmd = Twist()
        cmd.angular.z = angular_speed

        rospy.set_param("/scan_mode", True)
        for i in range(5):
            rospy.loginfo(f"Explorer: Rotating to pose {i+1}/5")
            
            # Calculate time needed to rotate 72° at current angular speed
            step_duration = angle_step / abs(angular_speed)
            start_time = rospy.Time.now()

            # Rotate for computed time
            while not rospy.is_shutdown() and (rospy.Time.now() - start_time).to_sec() < step_duration:
                self.cmd_pub.publish(cmd)
                self.rate.sleep()

            # Stop briefly after each segment to stabilize before scanning
            stop_cmd = Twist()
            self.cmd_pub.publish(stop_cmd)
            rospy.sleep(0.5)

            # Publish scan for this orientation
            if self.latest_cloud_msg is not None:
                self.exploration_cloud_pub.publish(self.latest_cloud_msg)
                rospy.loginfo("Explorer: Published intermediate point cloud segment.")
            else:
                rospy.logwarn("Explorer: No point cloud received for this segment.")

        rospy.set_param("/scan_mode", False)

        # Final stop
        cmd.angular.z = 0
        self.cmd_pub.publish(cmd)
        # rospy.sleep(0.5)

        # Plot and publish final stitched point cloud (optional)
        if self.stitched_pc is not None:
            plot_pc(self.stitched_pc)
            self.final_scan.publish(self.stitched_pc)
            rospy.loginfo("Explorer: Final stitched point cloud published.")

        rospy.loginfo("Explorer: Segmented 360° scan complete.")

    def start_scan(self):
        self.reset_octomap()
        rospy.sleep(0.5)
        rospy.set_param("scan_mode", True)
        rospy.loginfo("Scan mode enabled.")

    def stop_scan(self):
        rospy.set_param("scan_mode", False)
        rospy.loginfo("Scan mode disabled.")
        # rospy.sleep(5)
        self.reset_octomap()
        rospy.sleep(0.5)

    def conti_scan(self, event):
        self.start_scan()
        self.rotate_in_place()
        self.stop_scan()

    def reset_octomap(self):
        rospy.loginfo("Waiting for /octomap/reset service...")
        rospy.wait_for_service("/octomap/reset")
        try:
            reset_service = rospy.ServiceProxy("/octomap/reset", Empty)
            reset_service()
            rospy.loginfo("OctoMap reset successfully.")
        except rospy.ServiceException as e:
            rospy.logerr(f"Failed to reset OctoMap: {e}")

    def shutdown(self):
        cmd = Twist(); cmd.angular.z = 0
        self.cmd_pub.publish(cmd)
        rospy.loginfo("Explorer: Shutdown - stopped rotation.")

if __name__ == "__main__":
    explorer = Explorer()
    explorer.reset_octomap()

    if not rospy.get_param("~teleop", False):
        rospy.Timer(rospy.Duration(explorer.scan_interval), explorer.conti_scan)

    try:
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
    finally:
        explorer.shutdown()
