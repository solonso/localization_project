#!/usr/bin/env python3

import rospy
import sys
import tty
import termios
from geometry_msgs.msg import Twist
from std_msgs.msg import Bool
import time

class TeleopRobot:
    def __init__(self):
        rospy.init_node('teleop_robot')
        self.publisher = rospy.Publisher('/turtlebot/kobuki/commands/velocity', Twist, queue_size=1)

        self.linear_speed = 0.2
        self.angular_speed = 1.0
        self.turn_duration = 1.0  # seconds for in-place rotation before moving forward
        self.scan_pub = rospy.Publisher("/teleop_scan", Bool, queue_size=1)

    def get_key(self):
        fd = sys.stdin.fileno()
        old_settings = termios.tcgetattr(fd)

        try:
            tty.setraw(fd)
            key = sys.stdin.read(1)
            if key == '\x1b':
                key += sys.stdin.read(2)
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)

        return key

    def publish_twist(self, linear, angular, duration=None):
        cmd = Twist()
        cmd.linear.x = linear
        cmd.angular.z = angular
        print(rospy.get_param('/scan_mode'))
        if rospy.get_param('/scan_mode')==False:
            self.publisher.publish(cmd)

        if duration:
            rospy.sleep(duration)
            self.stop()

    def stop(self):
        self.publish_twist(0.0, 0.0)

    def run(self):
        print("\nArrow Key Teleop + Turn-Then-Forward Mode")
        print("----------------------------------------------")
        print("↑    : move forward")
        print("↓    : move backward")
        print("←    : turn left in place, then move forward")
        print("→    : turn right in place, then move forward")
        print("s    : stop")
        print("+ / - : adjust linear/angular speed")
        print("q    : quit")
        print("----------------------------------------------\n")

        rate = rospy.Rate(10)

        while not rospy.is_shutdown():
            key = self.get_key()

            if key == '\x1b[A':      # ↑ forward
                self.publish_twist(self.linear_speed, 0.0)
            elif key == '\x1b[B':    # ↓ backward
                self.publish_twist(-self.linear_speed, 0.0)
            elif key == '\x1b[D':    # ← turn left + forward
                self.publish_twist(0.0, self.angular_speed, duration=self.turn_duration)
                self.publish_twist(self.linear_speed, 0.0)
            elif key == '\x1b[C':    # → turn right + forward
                self.publish_twist(0.0, -self.angular_speed, duration=self.turn_duration)
                self.publish_twist(self.linear_speed, 0.0)
            elif key == 'space':
                self.stop()
            elif key == 's':
                self.stop()  
                rospy.set_param("scan_interval",1)
                self.scan_pub.publish(Bool(data=True)) 
                self.stop()
            elif key == '+':
                self.linear_speed += 0.05
                self.angular_speed += 0.1
                print(f"[+] Speed increased: linear={self.linear_speed:.2f}, angular={self.angular_speed:.2f}")
            elif key == '-':
                self.linear_speed = max(0.05, self.linear_speed - 0.05)
                self.angular_speed = max(0.1, self.angular_speed - 0.1)
                print(f"[-] Speed decreased: linear={self.linear_speed:.2f}, angular={self.angular_speed:.2f}")
            elif key == 'q':
                self.stop()
                break
            else:
                self.stop()

            rate.sleep()

if __name__ == '__main__':
    teleop = TeleopRobot()
    teleop.run()
