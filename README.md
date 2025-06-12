# Localization Project

This project implements various localization techniques including Dead Reckoning and ICP (Iterative Closest Point) for robot localization in ROS environment.

## Project Structure
```
localization_project/
├── config/         # Configuration files
├── launch/         # Launch files for different scenarios
├── resources/      # Project resources
│   ├── meshes/    # 3D mesh files
│   └── textures/  # Texture files
├── rviz/          # RViz configuration files
├── scenarios/     # Different test scenarios
├── scripts/       # Python scripts
│   ├── nodes/     # ROS nodes
│   └── utils/     # Utility functions
└── urdf/          # Robot URDF files
```

## Prerequisites

- ROS (tested on ROS Noetic)
- Python 3
- stonefish_ros

## Installation

1. Clone this repository into your catkin workspace's src directory:
```bash
cd ~/catkin_ws/src
git clone https://github.com/mfa006/localization_project.git
```

2. Build the package:
```bash
cd ~/catkin_ws
catkin_make
```

3. Source your workspace:
```bash
source ~/catkin_ws/devel/setup.bash
```

## Running the Project

### Main Simulation
For the main simulation environment:
```bash
roslaunch localization_project test.launch
```
 

Then run teleop using:
```bash
rosrun localization_project teleop_robot.py
```
Read the instruction from terminal how to operate the robot.


## Camera Configuration

The system uses a camera with the following specifications:
- Horizontal FOV: 87°
- For full 360° coverage: Requires 5 images (with minimal overlap)

## Demo Video

[Watch the Demo Video](https://youtu.be/9PV2ao3s7H8)

## Visualization Guide

### Visualization Description

The visualization provides a spatio-temporal and probabilistic view of the robot's SLAM process. It distinguishes between multiple types of point cloud data and covariance ellipses using distinct color encodings.

### Point Cloud Color Legend

* <span style="color:white">**White**</span>: Point cloud segments currently being stitched into the global map. These represent accumulated aligned scans during exploration.
* <span style="color:red">**Red**</span>: The most recently acquired point cloud. It is pending alignment and not yet fused with the global map.
* <span style="color:blue">**Blue**</span>: Past (older) point cloud data that has already been incorporated into the stitched map.
* <span style="color:green">**Green**</span>: The result of the latest ICP alignment between the current scan and the reference. It is the transformed scan in the world frame.

### Covariance Ellipse Color Legend

* <span style="color:red">**Red**</span>: The predicted covariance based on scan-based odometry. This reflects the uncertainty propagated through the motion model.
* <span style="color:blue">**Blue**</span>: The predicted covariance from IMU-only propagation. It reflects inertial motion prediction before any correction.
* <span style="color:green">**Green**</span>: The corrected covariance after incorporating IMU prediction with an external update (e.g., from a landmark or fused observation).
* <span style="color:gold">**Yellow**</span>: The updated covariance after applying ICP-based scan correction. This shows the reduction in uncertainty due to scan matching.
* <span style="color:purple">**Purple**</span>: The final covariance after loop closure adjustment. It accounts for the global correction introduced by revisiting a previously mapped area.

## Results

The project includes several visualization results:
- Before and after ICP alignment
- Point cloud comparisons
- Frame transformations

## Project Structure Visualization
![Project Structure](proj_structure.png)

