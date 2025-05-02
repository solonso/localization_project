#!/usr/bin/env python

"""
@file imu_node.py
@brief Node for reading IMU sensor data and providing filtered orientation/acceleration.

Responsibilities:
- Subscribe to IMU messages (sensor_msgs/Imu)
- (Optional) Filter or calibrate raw IMU data
- Publish or hand off orientation data to the main SLAM pipeline
"""

import rospy
from sensor_msgs.msg import Imu
from tf.transformations import euler_from_quaternion
from std_msgs.msg import Float64 

class ImuFuser:
    def __init__(self):
        rospy.init_node('imu_fuser')
        
        # Subscribe to IMU data
        rospy.Subscriber('/turtlebot/kobuki/sensors/imu_data', Imu, self.imu_callback)
        self.yaw_pub = rospy.Publisher('/imu_yaw', Float64, queue_size=10)
       
        # Parameters for filter
        # self.alpha = 0.5
        
        # Current orientation
        self.current_yaw = 0.0
        
    def imu_callback(self, msg: Imu):
        # Get orientation from IMU
        orientation_q = msg.orientation
        orientation_list = [orientation_q.x, orientation_q.y, orientation_q.z, orientation_q.w]
        (roll, pitch, yaw) = euler_from_quaternion(orientation_list)
        
        # Update current yaw with filter
        # self.current_yaw = self.alpha * self.current_yaw + (1 - self.alpha) * yaw
        self.current_yaw = yaw
        # Publish the current yaw
        self.yaw_pub.publish(self.current_yaw)
        # Here you would typically publish the fused odometry
        # or update the dead reckoning node's orientation
         
        
        
if __name__ == '__main__':
    node = ImuFuser()
    rospy.spin()