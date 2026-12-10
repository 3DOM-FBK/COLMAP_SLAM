cmake_minimum_required(VERSION 3.22.1)
project(cslam_vo LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# AGP's Debug configuration builds with no optimization, which makes Eigen/PoseLib
# and the geometry code far too slow to test with. Always optimize.
set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -O2")

# ------------------------------------------------------------ dependencies --
# OpenCV: Maven AAR (org.opencv:opencv) through Prefab. Used for ORB, matching,
# the essential matrix and image loading.
find_package(OpenCV REQUIRED CONFIG)

# Eigen (header only) and PoseLib are downloaded at configure time. The SDK's
# CMake 3.22 has no find_package redirection for FetchContent, so Eigen is
# exposed to PoseLib through a small generated Eigen3 package config.
include(FetchContent)
FetchContent_Declare(eigen
  URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.zip)
FetchContent_Declare(poselib
  URL https://github.com/PoseLib/PoseLib/archive/refs/tags/v2.0.4.zip)

FetchContent_GetProperties(eigen)
if(NOT eigen_POPULATED)
  FetchContent_Populate(eigen)
endif()

set(EIGEN_STUB_DIR "${CMAKE_BINARY_DIR}/eigen3_stub")
file(WRITE "${EIGEN_STUB_DIR}/Eigen3Config.cmake" "
if(NOT TARGET Eigen3::Eigen)
  add_library(Eigen3::Eigen INTERFACE IMPORTED GLOBAL)
  set_target_properties(Eigen3::Eigen PROPERTIES INTERFACE_INCLUDE_DIRECTORIES \"${eigen_SOURCE_DIR}\")
endif()
set(EIGEN3_INCLUDE_DIR \"${eigen_SOURCE_DIR}\")
set(EIGEN3_INCLUDE_DIRS \"${eigen_SOURCE_DIR}\")
set(Eigen3_VERSION 3.4.0)
set(EIGEN3_VERSION_STRING 3.4.0)
set(Eigen3_FOUND TRUE)
")
file(WRITE "${EIGEN_STUB_DIR}/Eigen3ConfigVersion.cmake" "
set(PACKAGE_VERSION 3.4.0)
set(PACKAGE_VERSION_COMPATIBLE TRUE)
set(PACKAGE_VERSION_EXACT FALSE)
")
set(Eigen3_DIR "${EIGEN_STUB_DIR}" CACHE PATH "" FORCE)
find_package(Eigen3 REQUIRED CONFIG)

set(MARCH_NATIVE OFF CACHE BOOL "" FORCE)  # never -march=native when cross-compiling
set(PYTHON_PACKAGE OFF CACHE BOOL "" FORCE)
set(WITH_BENCHMARK OFF CACHE BOOL "" FORCE)
FetchContent_GetProperties(poselib)
if(NOT poselib_POPULATED)
  FetchContent_Populate(poselib)
  add_subdirectory(${poselib_SOURCE_DIR} ${poselib_BINARY_DIR} EXCLUDE_FROM_ALL)
endif()

# Ceres Solver (bundle adjustment for the focal length self-calibration). 2.1.0 is the
# last release that can use its own minimal glog (MINIGLOG), so Android needs neither
# glog, gflags nor Abseil. Dense Eigen solvers only: no SuiteSparse, no LAPACK.
FetchContent_Declare(ceres
  URL https://github.com/ceres-solver/ceres-solver/archive/refs/tags/2.1.0.zip)
set(MINIGLOG ON CACHE BOOL "" FORCE)
set(GFLAGS OFF CACHE BOOL "" FORCE)
set(SUITESPARSE OFF CACHE BOOL "" FORCE)
set(CXSPARSE OFF CACHE BOOL "" FORCE)
set(LAPACK OFF CACHE BOOL "" FORCE)
set(EIGENSPARSE OFF CACHE BOOL "" FORCE)
set(SCHUR_SPECIALIZATIONS OFF CACHE BOOL "" FORCE)  # much faster build, generic Schur solver
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
set(BUILD_DOCUMENTATION OFF CACHE BOOL "" FORCE)
set(PROVIDE_UNINSTALL_TARGET OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
FetchContent_GetProperties(ceres)
if(NOT ceres_POPULATED)
  FetchContent_Populate(ceres)
  add_subdirectory(${ceres_SOURCE_DIR} ${ceres_BINARY_DIR} EXCLUDE_FROM_ALL)
endif()

# ---------------------------------------------------------------- library --
add_library(cslam_vo SHARED
  mono_odometry.cpp
  focal_calibration.cpp
  colmap_ba_check.cpp
  window_ba.cpp
  pose_filter.cpp
  imu.cpp
  calibration_sfm.cpp
  vi_window_ba.cpp
  preview.cpp
  trajectory_eval.cpp
  jni_bridge.cpp)
target_link_libraries(cslam_vo PRIVATE OpenCV::opencv_java4 PoseLib::PoseLib ceres log)
# Android 15+ devices use 16 KB pages
target_link_options(cslam_vo PRIVATE -Wl,-z,max-page-size=16384)
