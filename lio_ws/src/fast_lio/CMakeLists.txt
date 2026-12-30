cmake_minimum_required(VERSION 3.8)
project(fast_lio)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
# Self-contained ament package: sources live next to this CMakeLists.txt.
set(FAST_LIO_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}")
set(FAST_LIO_OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/runtime")
file(MAKE_DIRECTORY "${FAST_LIO_OUTPUT}/Log" "${FAST_LIO_OUTPUT}/PCD")

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(pcl_conversions REQUIRED)
find_package(livox_ros_driver2 REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(PCL REQUIRED COMPONENTS common io filters kdtree)
find_package(OpenMP REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Development)

rosidl_generate_interfaces(${PROJECT_NAME} "${FAST_LIO_SOURCE}:msg/Pose6D.msg")
rosidl_get_typesupport_target(cpp_typesupport_target ${PROJECT_NAME} "rosidl_typesupport_cpp")
ament_export_dependencies(rosidl_default_runtime)

add_executable(fastlio_mapping
  "${FAST_LIO_SOURCE}/src/laserMapping.cpp"
  "${FAST_LIO_SOURCE}/src/preprocess.cpp"
  "${FAST_LIO_SOURCE}/include/ikd-Tree/ikd_Tree.cpp")
target_compile_definitions(fastlio_mapping PRIVATE
  FAST_LIO_ROS2 MP_PROC_NUM=1 ROOT_DIR="${FAST_LIO_OUTPUT}/")
target_include_directories(fastlio_mapping PRIVATE
  "${FAST_LIO_SOURCE}/include" ${PCL_INCLUDE_DIRS})
target_link_libraries(fastlio_mapping
  ${cpp_typesupport_target} ${PCL_LIBRARIES}
  Eigen3::Eigen OpenMP::OpenMP_CXX Python3::Python)
ament_target_dependencies(fastlio_mapping
  rclcpp sensor_msgs nav_msgs geometry_msgs std_srvs tf2_ros pcl_conversions livox_ros_driver2)

install(TARGETS fastlio_mapping DESTINATION lib/${PROJECT_NAME})
install(FILES LICENSE DESTINATION share/${PROJECT_NAME})
ament_package()
