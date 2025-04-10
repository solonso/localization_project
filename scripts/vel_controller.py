#!/usr/bin/env python

import rospy
from geometry_msgs.msg import Twist
from std_msgs.msg import Float64

class VelocityController:
    def __init__(self):
        rospy.init_node('velocity_controller')
        
        # Parameters
        self.wheelbase = 0.23
        self.wheel_radius = 0.066
        
        # Publishers for wheel velocities
        self.left_wheel_pub = rospy.Publisher('/turtlebot/left_wheel/command', Float64, queue_size=10)
        self.right_wheel_pub = rospy.Publisher('/turtlebot/right_wheel/command', Float64, queue_size=10)
        
        # Subscribe to cmd_vel
        rospy.Subscriber('/turtlebot/kobuki/commands/velocity', Twist, self.cmd_vel_callback)
        
    def cmd_vel_callback(self, msg: Twist):
        # Extract linear and angular velocities
        linear_vel = msg.linear.x
        angular_vel = msg.angular.z
        
        # Calculate wheel velocities
        left_vel = (linear_vel - angular_vel * self.wheelbase / 2.0) / self.wheel_radius
        right_vel = (linear_vel + angular_vel * self.wheelbase / 2.0) / self.wheel_radius
        
        # Publish wheel commands
        self.left_wheel_pub.publish(left_vel)
        self.right_wheel_pub.publish(right_vel)

if __name__ == '__main__':
    node = VelocityController()
    rospy.spin()