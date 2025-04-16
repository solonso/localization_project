"""
@file DR.py
@brief Main node that integrates all submodules (IMU, ICP, EKF, etc.) to perform dead-reckoning SLAM.

This script coordinates:
- Subscribing to sensor data (joint_states, IMU, point clouds)
- Running ICP and EKF predictions/corrections
- Managing poses through PoseManager
- Publishing final poses/markers via the Visualizer

Usage:
    rosrun your_package DR.py
"""
