#!/usr/bin/env python3
import os
import rospy
import numpy as np
from geometry_msgs.msg import Twist
from std_msgs.msg import Bool
from sensor_msgs.msg import PointCloud2 
from std_srvs.srv import Empty
from plot import plot_pc

class Explorer:
    def __init__(self):
        rospy.init_node("explore_node")
        
        # === Publishers ===
        self.cmd_pub = rospy.Publisher("/turtlebot/kobuki/commands/velocity", Twist, queue_size=1)
        self.exploration_cloud_pub = rospy.Publisher("/exploration_cloud_in", PointCloud2, queue_size=1)
        self.bridge_pub = rospy.Publisher("/bridge_activation", Bool, queue_size=1, latch=True)
        
        # === State ===
        self.rate = rospy.Rate(10)  # 10 Hz
        self.scan_interval = rospy.get_param("~scan_interval", 20) 
        self.stitch_time = rospy.get_param("~stitch_time",2.5)
        
        # Subscribe always, but only forward when scanning==True
        self.sub = rospy.Subscriber("/filtered_cloud", PointCloud2, self.cloud_cb, queue_size=1)
        self.latest_cloud_msg = None
        rospy.Timer(rospy.Duration(self.stitch_time), self.stitch_cb)

        # rospy.Timer(rospy.timer)
        rospy.loginfo("Explorer: Waiting for first valid point cloud...")
    
    def stitch_cb(self, event):  # Now takes TimerEvent
        if rospy.get_param("scan_mode") and self.latest_cloud_msg is not None:
            rospy.loginfo("Explorer: Stitching and publishing point cloud to OctoMap.")
            # self.bridge_pub.publish(Bool(data=True))
            self.exploration_cloud_pub.publish(self.latest_cloud_msg)
        # else:
            # self.bridge_pub.publish(Bool(data=False))

    def cloud_cb(self, msg):
        # rospy.loginfo("Explorer: Received point cloud, storing...")
        if rospy.get_param("scan_mode"):
            self.latest_cloud_msg = msg  # Save for later periodic publish
        
 
    def rotate_in_place(self, angular_speed=-0.5):
        rospy.loginfo("Explorer: Starting 360° rotation for scanning.")
        # 
        self.scanning = True  # <-- start gating clouds into OctoMap
        rotation_time = 2 * np.pi / abs(angular_speed)
        
        cmd = Twist(); cmd.angular.z = angular_speed
        start_time = rospy.Time.now()
        while not rospy.is_shutdown() and (rospy.Time.now() - start_time).to_sec() < rotation_time:
            self.cmd_pub.publish(cmd)
            self.rate.sleep()

        # Stop rotation
        cmd.angular.z = 0
        self.cmd_pub.publish(cmd)
        self.scanning =False
        self.latest_cloud_msg = None
        plot_pc()
        # self.bridge_pub.publish(Bool(data=False))
        rospy.loginfo("Explorer: Scan rotation complete.")

    def start_scan(self):
        rospy.set_param("/scan_mode", True)
        rospy.loginfo("Scan mode enabled.")
        self.reset_octomap()
    
    def stop_scan(self):
        rospy.set_param("/scan_mode", False)
        rospy.loginfo("Scan mode disabled.")
        rospy.sleep(5)
        self.reset_octomap()
        rospy.sleep(5)

    def conti_scan(self, event):
        self.start_scan()
        self.rotate_in_place()
        self.stop_scan()

    def shutdown(self):
        cmd = Twist(); cmd.angular.z = 0
        self.cmd_pub.publish(cmd)
        rospy.loginfo("Explorer: Shutdown - stopped rotation.")
    
    def reset_octomap(self):
        """
        Calls the /octomap_server/reset service to clear the OctoMap.
        """
        service_name = '/octomap/reset'
        rospy.loginfo(f"Waiting for service: {service_name}")
        rospy.wait_for_service(service_name)
        try:
            reset_service = rospy.ServiceProxy(service_name, Empty)
            reset_service()
            rospy.loginfo("OctoMap has been successfully reset.")
        except rospy.ServiceException as e:
            rospy.logerr(f"Failed to reset OctoMap: {e}")


if __name__ == "__main__":
    explorer = Explorer()
    explorer.reset_octomap()
    # Trigger a 360° scan every scan_interval seconds:
    rospy.Timer(rospy.Duration(explorer.scan_interval), explorer.conti_scan)
    
    try:
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
    finally:
        explorer.shutdown()
