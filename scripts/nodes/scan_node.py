#!/usr/bin/env python3
import rospy
from geometry_msgs.msg import Twist
from std_msgs.msg import Bool
import numpy as np

class Explorer:
    def __init__(self):
        rospy.init_node("explore_node")
        
        self.cmd_pub = rospy.Publisher("/turtlebot/kobuki/commands/velocity", Twist, queue_size=1)
        self.bridge_pub = rospy.Publisher("/bridge_activation", Bool, queue_size=1, latch=True)
        self.rate = rospy.Rate(10)  # 10 Hz
        self.scan_interval = rospy.get_param("~scan_interval", 5)
        

    def rotate_in_place(self, angular_speed=-0.5):
        rospy.loginfo("Explorer: Initializing rotation behavior.")

        # Activate point cloud bridge
        self.bridge_pub.publish(Bool(data=True))
        rospy.loginfo("Explorer: Activated point cloud bridge.")

        # Compute time needed for 360-degree rotation
        rotation_time = 2 * np.pi / abs(angular_speed)
        rospy.loginfo(f"Explorer: Rotating for {rotation_time:.2f} seconds.")

        cmd = Twist()
        cmd.angular.z = angular_speed

        start_time = rospy.Time.now()
        while not rospy.is_shutdown() and (rospy.Time.now() - start_time).to_sec() < rotation_time:
            self.cmd_pub.publish(cmd)
            self.rate.sleep()

        # Stop rotation
        cmd.angular.z = 0
        self.cmd_pub.publish(cmd)
        rospy.loginfo("Explorer: Rotation completed.")

        # Deactivate point cloud bridge
        self.bridge_pub.publish(Bool(data=False))
        rospy.loginfo("Explorer: Deactivated point cloud bridge.")

    def shutdown(self):
        cmd = Twist()
        cmd.angular.z = 0
        self.cmd_pub.publish(cmd)
        rospy.loginfo("Explorer: Shutdown - stopped rotation.")

    def start_scan(self):
        rospy.set_param("/scan_mode", True)
        rospy.loginfo("Scan mode enabled via ROS param.")

    def stop_scan(self):
        rospy.set_param("/scan_mode", False)
        rospy.loginfo("Scan mode disabled via ROS param.")

    def conti_scan(self,event):
        self.start_scan()
        self.rotate_in_place()
        self.stop_scan()

if __name__ == "__main__":
   
    explorer = Explorer() 
    rospy.Timer(rospy.Duration(30), explorer.conti_scan) 
    try:
        rospy.spin()  # Keeps the node alive to let the timer run
    except rospy.ROSInterruptException:
        pass
    finally:
        explorer.shutdown()
