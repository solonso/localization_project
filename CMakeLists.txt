cmake_minimum_required(VERSION 3.0.2)
project(localization_project)

find_package(catkin REQUIRED COMPONENTS
  rospy
  sensor_msgs
  std_msgs
  cv_bridge
  # geometry_msgs  # for service messages
  # message_generation  # for service messages
)

 
catkin_package(
  CATKIN_DEPENDS rospy sensor_msgs std_msgs cv_bridge geometry_msgs message_runtime
)

catkin_python_setup()

# Install Python scripts
catkin_install_python(PROGRAMS
 
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY
  launch
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
