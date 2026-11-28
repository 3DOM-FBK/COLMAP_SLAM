cmake_minimum_required(VERSION 3.16)
project(colmap_slam LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# colmap-odometry C++ sources, used in place from the git submodule.
set(COLMAP_ODOMETRY_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/colmap-odometry/c++"
    CACHE PATH "Folder of the colmap-odometry C++ version")
set(COLMAP_ODOMETRY_SOURCE "${COLMAP_ODOMETRY_DIR}/src/orb_matching.cpp")
if(NOT EXISTS "${COLMAP_ODOMETRY_SOURCE}")
  message(FATAL_ERROR "${COLMAP_ODOMETRY_SOURCE} not found. "
                      "Run: git submodule update --init --recursive")
endif()

find_package(OpenCV REQUIRED)
find_package(Threads REQUIRED)
find_package(Eigen3 REQUIRED NO_MODULE)  # PoseLib needs it but does not find it itself
find_package(PoseLib REQUIRED)

# ---------------------------------------------------------------- libraries --
# Shared types (keyframes, loop candidates), channels and file I/O. Every
# module depends on this and only on this, so modules can be wired in one
# process or run as separate executables that exchange files.
add_library(cslam_core src/core/io.cpp)
target_include_directories(cslam_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(cslam_core PUBLIC ${OpenCV_LIBS} Threads::Threads)

# Module 1: visual odometry (wraps colmap-odometry), publishes keyframes.
add_library(cslam_odometry_module src/odometry/odometry_module.cpp)
target_include_directories(cslam_odometry_module PRIVATE "${COLMAP_ODOMETRY_DIR}/src")
target_link_libraries(cslam_odometry_module PUBLIC cslam_core PRIVATE PoseLib::PoseLib)
# Rebuild when the submodule source changes (it is #included, not compiled).
set_property(SOURCE src/odometry/odometry_module.cpp APPEND PROPERTY
             OBJECT_DEPENDS "${COLMAP_ODOMETRY_SOURCE}")

# Module 2 (vloop-detector) and module 3 (pose-graph optimization): to do.

# -------------------------------------------------------------- executables --
# Upstream colmap-odometry executable, built unchanged from the submodule.
add_executable(colmap_odometry "${COLMAP_ODOMETRY_SOURCE}")
target_link_libraries(colmap_odometry PRIVATE ${OpenCV_LIBS} Threads::Threads PoseLib::PoseLib)

# Module 1 standalone: odometry -> trajectory + keyframes on disk.
add_executable(cslam_odometry apps/cslam_odometry.cpp)
target_link_libraries(cslam_odometry PRIVATE cslam_odometry_module)

# Full pipeline: all modules in one process, on parallel threads.
add_executable(colmap_slam apps/colmap_slam.cpp)
target_link_libraries(colmap_slam PRIVATE cslam_odometry_module)
