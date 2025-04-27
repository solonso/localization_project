import numpy as np
import math
import rospy

class DeadReckoningFullCore:
    def __init__(self, wheel_radius=0.033, wheel_base=0.23, use_imu=True):
        self.wheel_radius = wheel_radius
        self.wheel_base = wheel_base
        self.use_imu = use_imu

        self.x = 0.0
        self.y = 0.0
        self.theta = 0.0
        self.P = np.eye(3) * 1e-3
        
        # Process noise for simple mode (state space)
        self.Q_simple = np.diag([0.0001, 0.0001, 0.0005])   # (3×3)

        # Process noise for full mode (wheel space)
        self.Q_full = np.diag([0.0001, 0.0001])             # (2×2)


        self.left_wheel_vel = 0.0
        self.right_wheel_vel = 0.0
        self.prev_t = rospy.Time.now()

    def process_joint_state(self, msg):
        """Extract left and right wheel velocities from joint state."""
        for i, name in enumerate(msg.name):
            if name == 'turtlebot/kobuki/wheel_left_joint':
                self.left_wheel_vel = msg.velocity[i]
            elif name == 'turtlebot/kobuki/wheel_right_joint':
                self.right_wheel_vel = msg.velocity[i]

    def process_imu_yaw(self, msg):
        """Update theta if using IMU."""
        if self.use_imu:
            self.theta = msg.data

    def update_internal_state(self, mode='simple'):
        """Update x, y, theta and covariance."""
        t_now = rospy.Time.now()
        dt = (t_now - self.prev_t).to_sec()
        self.prev_t = t_now

        v = (self.left_wheel_vel + self.right_wheel_vel) * self.wheel_radius / 2.0
        w = (self.right_wheel_vel - self.left_wheel_vel) * self.wheel_radius / self.wheel_base

        if not self.use_imu:
            self.theta += w * dt
            self.theta = math.atan2(math.sin(self.theta), math.cos(self.theta))

        # Update position
        self.x += v * dt * math.cos(self.theta)
        self.y += v * dt * math.sin(self.theta)
        self.theta += w * dt
        self.theta = math.atan2(math.sin(self.theta), math.cos(self.theta))

        # Compute Jacobians
        Fx = np.array([
            [1, 0, -v * dt * math.sin(self.theta)],
            [0, 1,  v * dt * math.cos(self.theta)],
            [0, 0, 1]
        ])

        Fw = np.array([
            [self.wheel_radius * np.cos(self.theta) * dt / 2, self.wheel_radius * np.cos(self.theta) * dt / 2],
            [self.wheel_radius * np.sin(self.theta) * dt / 2, self.wheel_radius * np.sin(self.theta) * dt / 2],
            [self.wheel_radius * dt / self.wheel_base, -self.wheel_radius * dt / self.wheel_base]
        ])

        # Update covariance
        if mode == 'simple':
            self.P = Fx @ self.P @ Fx.T + self.Q_simple
        elif mode == 'full':
            self.P = Fx @ self.P @ Fx.T + Fw @ self.Q_full @ Fw.T
        else:
            raise ValueError("Unknown prediction mode.")

        return self.x, self.y, self.theta, self.P

    def reset(self, x=0.0, y=0.0, theta=0.0):
        """Reset pose and covariance."""
        self.x = x
        self.y = y
        self.theta = theta
        self.P = np.eye(3) * 1e-3
        self.prev_t = rospy.Time.now()
