

#!/usr/bin/env python
import rospy
import tf
import math

import tf.transformations

def quaternion_to_yaw(q):
    """Convert quaternion to yaw (theta in radians)."""
    _, _, yaw = tf.transformations.euler_from_quaternion(q)
    return yaw

def main():
    rospy.init_node('find_transform', anonymous=True)
    listener = tf.TransformListener()

    rate = rospy.Rate(10.0)
    while not rospy.is_shutdown():
        try:
            (trans, rot) = listener.lookupTransform('/turtlebot/kobuki/realsense_color', '/turtlebot/kobuki/base_footprint', rospy.Time(0))
            x, y, z = trans
            R = tf.transformations.quaternion_matrix(rot)  # 4x4


            print(f"Transform from source_frame to target_frame:")
            print(f"  Translation: x = {x:.3f}, y = {y:.3f},z {z:.3f}")
            print(f"  Rotation (theta): {R} radians")
        except (tf.LookupException, tf.ConnectivityException, tf.ExtrapolationException):
            continue
        rate.sleep()

if __name__ == '__main__':
    main()
# Translation: x = 0.033, y = -0.082,z -0.122
#   Rotation (theta): [[-9.99999989e-01 -1.51519358e-04 -2.65358979e-06  0.00000000e+00]
#  [-2.65358976e-06 -4.02069822e-10  1.00000000e+00  0.00000000e+00]
#  [-1.51519358e-04  9.99999989e-01 -3.33066907e-16  0.00000000e+00]
#  [ 0.00000000e+00  0.00000000e+00  0.00000000e+00  1.00000000e+00]] radians

