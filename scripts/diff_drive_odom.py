#!/usr/bin/python

import numpy as np
import rospy
from nav_msgs.msg import Odometry 
from sensor_msgs.msg import JointState, Imu
from tf.broadcaster import TransformBroadcaster
from tf.transformations import quaternion_from_euler
from geometry_msgs.msg import Twist, TransformStamped
from std_msgs.msg import Float64 

class DifferentialDrive:
    def __init__(self) -> None:
        # robot constants
        self.wheel_radius = 0.035
        self.wheel_base_distance = 0.230
        self.wheel_vel_noise = np.array([0.01, 0.01])

        # get params
        self.odom_frame = rospy.get_param("~odom_frame", "odom")
        self.base_frame = rospy.get_param("~base_frame", "base_footprint")

        self.left_wheel_name = rospy.get_param("~wheel_left_joint_name", "kobuki/wheel_left_joint")
        self.right_wheel_name = rospy.get_param("~wheel_right_joint_name", "kobuki/wheel_right_joint")

        rospy.loginfo("Left wheel joint name: %s", self.left_wheel_name)
        rospy.loginfo("Right wheel joint name: %s", self.right_wheel_name)
        rospy.loginfo("Odom frame: %s", self.odom_frame)
        rospy.loginfo("Base frame: %s", self.base_frame)

        self.x = 0.0
        self.y = 0.0
        self.th = 0.0
        self.P = np.diag([0.1, 0.001, 0.01])

        self.left_wheel_velocity = 0.0
        self.right_wheel_velocity = 0.0

        self.imu_angular_velocity_z = 0.0
        self.imu_received = False
        self.left_wheel_received = False
        self.first_received = False
        self.last_time = rospy.Time.now()

        self.js_sub = rospy.Subscriber("joint_states", JointState, self.joint_state_callback)
        self.imu_sub = rospy.Subscriber("/imu_yaw", Float64, self.imu_callback)

        self.odom_pub = rospy.Publisher("turtlebot/kobuki/base_footprint", Odometry, queue_size=20)
        self.tf_br = TransformBroadcaster()

    def f(self, dt, wheel_velocities):
        lin_vel = wheel_velocities * self.wheel_radius
        v = (lin_vel[0] + lin_vel[1]) / 2.0
        w = self.imu_angular_velocity_z if self.imu_received else (lin_vel[0] - lin_vel[1]) / self.wheel_base_distance

        x_k = self.x + np.cos(self.th) * v * dt
        y_k = self.y + np.sin(self.th) * v * dt
        th_k = self.th + w * dt
        return np.array([x_k, y_k, th_k])

    def Jfx(self, dt, wheel_velocities):
        lin_vel = wheel_velocities * self.wheel_radius
        v = (lin_vel[0] + lin_vel[1]) / 2.0
        return np.array([[1, 0, -v * np.sin(self.th) * dt],
                         [0, 1, v * np.cos(self.th) * dt],
                         [0, 0, 1]])

    def Jfw(self, dt):
        return np.array([[np.cos(self.th) * dt / 2.0, np.cos(self.th) * dt / 2.0],
                         [np.sin(self.th) * dt / 2.0, np.sin(self.th) * dt / 2.0],
                         [dt / self.wheel_base_distance, -dt / self.wheel_base_distance]])

    def imu_callback(self, msg):
        self.imu_angular_velocity_z = msg.data
        self.imu_received = True

    def joint_state_callback(self, msg):
        if msg.name[0] == self.left_wheel_name:
            self.left_wheel_velocity = msg.velocity[0]
            self.left_wheel_received = True
            return

        elif msg.name[0] == self.right_wheel_name:
            self.right_wheel_velocity = msg.velocity[0]
            if self.left_wheel_received:
                if not self.first_received:
                    self.first_received = True
                    self.last_time = rospy.Time.from_sec(msg.header.stamp.secs + msg.header.stamp.nsecs * 1e-9)
                    return

                current_time = rospy.Time.from_sec(msg.header.stamp.secs + msg.header.stamp.nsecs * 1e-9)
                dt = (current_time - self.last_time).to_sec()
                self.last_time = current_time

                wheel_velocities = np.array([self.left_wheel_velocity, self.right_wheel_velocity])
                self.x, self.y, self.th = self.f(dt, wheel_velocities)

                self.P = self.Jfx(dt, wheel_velocities) @ self.P @ self.Jfx(dt, wheel_velocities).T + \
                         self.Jfw(dt) @ np.diag(self.wheel_vel_noise) @ self.Jfw(dt).T

                lin_vel = wheel_velocities * self.wheel_radius
                v = (lin_vel[0] + lin_vel[1]) / 2.0
                w = self.imu_angular_velocity_z if self.imu_received else (lin_vel[0] - lin_vel[1]) / self.wheel_base_distance

                self.left_wheel_received = False

                odom = Odometry()
                 
                odom.header.stamp = current_time
                odom.header.frame_id = 'world_ned'
                odom.child_frame_id = 'turtlebot/kobuki/base_footprint'

                # odom.header.frame_id = self.odom_frame
                # odom.child_frame_id = self.base_frame

                odom.pose.pose.position.x = self.x
                odom.pose.pose.position.y = self.y
                odom.pose.pose.position.z = 0.0

                q = quaternion_from_euler(0, 0, self.th)
                odom.pose.pose.orientation.x = q[0]
                odom.pose.pose.orientation.y = q[1]
                odom.pose.pose.orientation.z = q[2]
                odom.pose.pose.orientation.w = q[3]

                odom.pose.covariance = np.array([self.P[0, 0], self.P[0, 1], 0, 0, 0, self.P[0, 2],
                                                 self.P[1, 0], self.P[1, 1], 0, 0, 0, self.P[1, 2],
                                                 0, 0, 0, 0, 0, 0,
                                                 0, 0, 0, 0, 0, 0,
                                                 0, 0, 0, 0, 0, 0,
                                                 self.P[2, 0], self.P[2, 1], 0, 0, 0, self.P[2, 2]])

                odom.twist.twist.linear.x = v
                odom.twist.twist.angular.z = w

                self.odom_pub.publish(odom)
                self.tf_br.sendTransform((self.x, self.y, 0.0), q, current_time, odom.child_frame_id, odom.header.frame_id)

    def move_in_circle(self):
        cmd_pub = rospy.Publisher('/turtlebot/kobuki/commands/velocity', Twist, queue_size=10)
        rate = rospy.Rate(10)

        cmd = Twist()
        cmd.linear.x = 0.1
        cmd.angular.z = 0.13

        while not rospy.is_shutdown():
            cmd_pub.publish(cmd)
            rate.sleep()
if __name__ == '__main__':
    rospy.init_node("differential_drive")
    node = DifferentialDrive()
    try:
        node.move_in_circle()
    except rospy.ROSInterruptException:
        pass
    rospy.spin()