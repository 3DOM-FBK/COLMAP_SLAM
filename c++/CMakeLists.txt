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
set(COLMAP_ODOMETRY_SOURCE "${COLMAP_ODOMETRY_DIR}/src/matching.cpp")
if(NOT EXISTS "${COLMAP_ODOMETRY_SOURCE}")
  message(FATAL_ERROR "${COLMAP_ODOMETRY_SOURCE} not found. "
                      "Run: git submodule update --init --recursive")
endif()

find_package(OpenCV REQUIRED)
find_package(Threads REQUIRED)
find_package(Eigen3 REQUIRED NO_MODULE)  # PoseLib needs it but does not find it itself
find_package(PoseLib REQUIRED)

# ONNX Runtime C++ (installed by the Dockerfile in /usr/local)
find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h PATH_SUFFIXES onnxruntime REQUIRED)
find_library(ONNXRUNTIME_LIBRARY onnxruntime REQUIRED)

find_package(GTSAM REQUIRED)  # Ubuntu package libgtsam-dev (Dockerfile)

# ---------------------------------------------------------------- libraries --
# Shared types (keyframes, loop candidates), channels, file I/O and the
# trajectory viewer. Every module depends on this and only on this, so modules
# can be wired in one process or run as separate executables that exchange files.
add_library(cslam_core src/core/io.cpp src/core/viewer.cpp)
target_include_directories(cslam_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(cslam_core PUBLIC ${OpenCV_LIBS} Threads::Threads)

# Module 1: visual odometry (wraps colmap-odometry), publishes keyframes.
add_library(cslam_odometry_module src/odometry/odometry_module.cpp)
target_include_directories(cslam_odometry_module PRIVATE "${COLMAP_ODOMETRY_DIR}/src")
target_link_libraries(cslam_odometry_module PUBLIC cslam_core
                      PRIVATE PoseLib::PoseLib ${ONNXRUNTIME_LIBRARY} ${CMAKE_DL_LIBS})
# Learned features (ALIKED, XFeat) in colmap-odometry, with ONNX Runtime; the
# ONNX models are in the submodule (exported by its models/export_models.sh).
set(COLMAP_ODOMETRY_ONNX_DEFINITIONS COLMAP_ODOMETRY_WITH_ONNX
    COLMAP_ODOMETRY_MODELS_DIR="${COLMAP_ODOMETRY_DIR}/models")
target_compile_definitions(cslam_odometry_module PRIVATE ${COLMAP_ODOMETRY_ONNX_DEFINITIONS})
target_include_directories(cslam_odometry_module PRIVATE ${ONNXRUNTIME_INCLUDE_DIR})
# Rebuild when the submodule sources change (they are #included, not compiled).
set_property(SOURCE src/odometry/odometry_module.cpp APPEND PROPERTY
             OBJECT_DEPENDS "${COLMAP_ODOMETRY_SOURCE};${COLMAP_ODOMETRY_DIR}/src/deep_features.h")

# Module 2: vloop-detector (NetVLAD retrieval, tentative loops, verification
# by resection with PoseLib).
add_library(cslam_vloop_module src/vloop/netvlad.cpp src/vloop/vloop_detector.cpp)
target_include_directories(cslam_vloop_module PRIVATE ${ONNXRUNTIME_INCLUDE_DIR})
target_link_libraries(cslam_vloop_module PUBLIC cslam_core
                      PRIVATE ${ONNXRUNTIME_LIBRARY} ${CMAKE_DL_LIBS} PoseLib::PoseLib)

# Module 3: pose-graph optimization (GTSAM iSAM2, relative poses only).
add_library(cslam_pgo_module src/pgo/pose_graph.cpp)
target_link_libraries(cslam_pgo_module PUBLIC cslam_core PRIVATE gtsam)

# -------------------------------------------------------------- executables --
# Upstream colmap-odometry executable, built unchanged from the submodule.
add_executable(colmap_odometry "${COLMAP_ODOMETRY_SOURCE}")
target_compile_definitions(colmap_odometry PRIVATE ${COLMAP_ODOMETRY_ONNX_DEFINITIONS})
target_include_directories(colmap_odometry PRIVATE ${ONNXRUNTIME_INCLUDE_DIR})
target_link_libraries(colmap_odometry PRIVATE ${OpenCV_LIBS} Threads::Threads PoseLib::PoseLib
                      ${ONNXRUNTIME_LIBRARY} ${CMAKE_DL_LIBS})

# Module 1 standalone: odometry -> trajectory + keyframes on disk.
add_executable(cslam_odometry apps/cslam_odometry.cpp)
target_link_libraries(cslam_odometry PRIVATE cslam_odometry_module)

# Module 2 standalone: keyframes of an odometry run -> loops.txt.
add_executable(cslam_vloop apps/cslam_vloop.cpp)
target_link_libraries(cslam_vloop PRIVATE cslam_vloop_module)

# Module 3 standalone: trajectory.txt + loops.txt -> trajectory_optimized.txt.
add_executable(cslam_pgo apps/cslam_pgo.cpp)
target_link_libraries(cslam_pgo PRIVATE cslam_pgo_module)

# Full pipeline: all modules in one process, on parallel threads.
add_executable(colmap_slam apps/colmap_slam.cpp)
target_link_libraries(colmap_slam PRIVATE cslam_odometry_module cslam_vloop_module cslam_pgo_module)
