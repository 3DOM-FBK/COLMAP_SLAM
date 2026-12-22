cmake_minimum_required(VERSION 3.16)
project(cslam_ros LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(message_filters REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(visualization_msgs REQUIRED)

# ---------------------------------------------------------- C++ modules --
# The COLMAP-SLAM C++ libraries are used from the C++ build folder (c++/build),
# the same one the C++ executables are built in: nothing is copied or built
# twice. c++/CMakeLists.txt exports them there (cslamConfig.cmake).
#   - configure: if c++/build has no cslamConfig.cmake yet, it is configured.
#   - build: every colcon build first runs "cmake --build c++/build" for the
#     modules the nodes link (incremental), so changes in c++/ are compiled and
#     the nodes relinked.
set(CSLAM_CPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../c++" CACHE PATH "Folder of the COLMAP-SLAM C++ code")
get_filename_component(CSLAM_CPP_DIR "${CSLAM_CPP_DIR}" REALPATH)
set(CSLAM_CPP_BUILD_DIR "${CSLAM_CPP_DIR}/build" CACHE PATH "Build folder of the COLMAP-SLAM C++ code")
if(NOT EXISTS "${CSLAM_CPP_BUILD_DIR}/cslamConfig.cmake")
  message(STATUS "Configuring the COLMAP-SLAM C++ code in ${CSLAM_CPP_BUILD_DIR}")
  execute_process(COMMAND ${CMAKE_COMMAND} -S "${CSLAM_CPP_DIR}" -B "${CSLAM_CPP_BUILD_DIR}"
                  RESULT_VARIABLE result)
  if(NOT result EQUAL 0)
    message(FATAL_ERROR "Cannot configure ${CSLAM_CPP_DIR} in ${CSLAM_CPP_BUILD_DIR}")
  endif()
endif()
find_package(cslam REQUIRED CONFIG PATHS "${CSLAM_CPP_BUILD_DIR}" NO_DEFAULT_PATH)

# The C++ libraries the nodes use
set(CSLAM_CPP_TARGETS cslam_odometry_module cslam_vloop_module cslam_pgo_module)
# JOB_SERVER_AWARE: the sub-build runs in parallel with colcon's make jobs.
add_custom_target(cslam_cpp ALL
  COMMAND ${CMAKE_COMMAND} --build "${CSLAM_CPP_BUILD_DIR}" --target ${CSLAM_CPP_TARGETS}
  JOB_SERVER_AWARE TRUE
  COMMENT "Building the COLMAP-SLAM C++ modules in ${CSLAM_CPP_BUILD_DIR}"
  VERBATIM)

# ------------------------------------------------------------------ nodes --
# Odometry + loop detection + pose graph (loop_closure: false = odometry only).
add_executable(slam_node src/slam_node.cpp)
add_dependencies(slam_node cslam_cpp)
target_link_libraries(slam_node
  cslam::cslam_odometry_module cslam::cslam_vloop_module cslam::cslam_pgo_module
  rclcpp::rclcpp
  ${sensor_msgs_TARGETS} ${nav_msgs_TARGETS} ${geometry_msgs_TARGETS} ${visualization_msgs_TARGETS}
  tf2_ros::tf2_ros
  message_filters::message_filters
  cv_bridge::cv_bridge)
# NetVLAD model of the vloop-detector, in the C++ folder (not in git, see c++/README.md)
target_compile_definitions(slam_node PRIVATE
  CSLAM_DEFAULT_NETVLAD_MODEL="${CSLAM_CPP_DIR}/models/netvlad_pitts30k.onnx")

# ---------------------------------------------------------------- install --
install(TARGETS slam_node DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch rviz config DESTINATION share/${PROJECT_NAME})
install(PROGRAMS scripts/images_to_bag.py DESTINATION lib/${PROJECT_NAME})

ament_package()
