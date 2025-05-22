#!/usr/bin/env python3

import rospy
import sys
import tty
import termios
import select
from geometry_msgs.msg import Twist
from std_msgs.msg import Bool
import time

class TeleopRobot:
    def __init__(self):
        rospy.init_node('teleop_robot')
        self.publisher = rospy.Publisher('/turtlebot/kobuki/commands/velocity', Twist, queue_size=1)
        self.scan_pub = rospy.Publisher("/teleop_scan", Bool, queue_size=1)

        self.linear_speed = 0.2
        self.angular_speed = 1.0
        self.turn_duration = 1.0  # seconds for in-place rotation before moving forward

        self.settings = termios.tcgetattr(sys.stdin)

    def get_key(self):
        tty.setraw(sys.stdin.fileno())
        rlist, _, _ = select.select([sys.stdin], [], [], 0.1)
        if rlist:
            key = sys.stdin.read(1)
            if key == '\x1b':
                key += sys.stdin.read(2)
        else:
            key = ''
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.settings)
        return key

    def publish_twist(self, linear, angular):
        if not rospy.get_param('/scan_mode', False):
            cmd = Twist()
            cmd.linear.x = linear
            cmd.angular.z = angular
            self.publisher.publish(cmd)

    def stop(self):
        self.publish_twist(0.0, 0.0)

    def rotate_360(self):
        self.stop()
        print("[INFO] Executing 360° scan...")
        self.scan_pub.publish(Bool(data=True))
        duration = 2 * 3.1416 / self.angular_speed
        start_time = rospy.Time.now().to_sec()
        while rospy.Time.now().to_sec() - start_time < duration:
            self.publish_twist(0.0, self.angular_speed)
            rospy.sleep(0.01)
        self.stop()

    def run(self):
        print("\nArrow Key Teleop (continuous) + Scan Mode")
        print("----------------------------------------------")
        print("↑    : move forward (hold to continue)")
        print("↓    : move backward")
        print("←    : rotate left")
        print("→    : rotate right")
        print("s    : stop and trigger scan (single snapshot)")
        print("r    : rotate 360° and trigger scan")
        print("+/-  : change speed")
        print("q    : quit")
        print("----------------------------------------------\n")

        try:
            while not rospy.is_shutdown():
                key = self.get_key()

                if key == '\x1b[A':  # forward
                    self.publish_twist(self.linear_speed, 0.0)
                elif key == '\x1b[B':  # backward
                    self.publish_twist(-self.linear_speed, 0.0)
                elif key == '\x1b[D':  # rotate left
                    self.publish_twist(0.0, self.angular_speed)
                elif key == '\x1b[C':  # rotate right
                    self.publish_twist(0.0, -self.angular_speed)
                elif key == 's':  # stop and scan
                    self.stop()
                    rospy.set_param("scan_interval", 1)
                    self.scan_pub.publish(Bool(data=True))
                elif key == 'r':  # full 360° scan
                    self.rotate_360()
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
                elif key == '':
                    self.stop()
                else:
                    self.stop()

        except Exception as e:
            print(e)
        finally:
            self.stop()
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.settings)

if __name__ == '__main__':
    teleop = TeleopRobot()
    teleop.run()