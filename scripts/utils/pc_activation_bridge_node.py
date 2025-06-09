#!/usr/bin/env python
import rospy
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Bool

class BridgeActivationNode:
    def __init__(self):
        rospy.init_node('bridge_activation_node')
        self.activate = False  # Initially inactive

        # Subscribers
        self.pc_sub = rospy.Subscriber('/filtered_cloud', PointCloud2, self.cbk_bridge_pointcloud)
        self.activation_sub = rospy.Subscriber('/bridge_activation', Bool, self.cbk_bridge_activation)

        # Publisher
        self.pc_pub = rospy.Publisher('/exploration_cloud_in', PointCloud2, queue_size=10)

        rospy.loginfo("BridgeActivationNode initialized.")
        rospy.spin()

    def cbk_bridge_pointcloud(self, msg):
        """
        Callback to relay PointCloud2 data only when bridge is activated.
        """
        if self.activate:
            rospy.loginfo_once("Bridge is active. Forwarding point cloud.")
            self.pc_pub.publish(msg)
        else:
            pass
            # rospy.loginfo_throttle(5, "Bridge inactive. Skipping point cloud forwarding.")

    def cbk_bridge_activation(self, msg):
        """
        Callback to receive activation signal via Bool message.
        """
        self.activate = msg.data
        state = "activated" if self.activate else "deactivated"
        rospy.loginfo(f"Bridge has been {state}.")

if __name__ == '__main__':
    try:
        BridgeActivationNode()
    except rospy.ROSInterruptException:
        pass
