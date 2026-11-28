# COLMAP-SLAM, C++ version: build container with OpenCV, Eigen and PoseLib.
# Based on third_party/colmap-odometry/c++/Dockerfile (the ROS version will
# have its own image, colmap-slam-ros, in ros/).
#
# Build (from inside the c++/ folder):
#   docker build -t colmap-slam-cpp .
#
# Run with ./run_docker.sh. It mounts the whole repository (the C++ code needs
# third_party/colmap-odometry) at /workspace and starts in /workspace/c++.

FROM ubuntu:24.04

# Avoid interactive prompts during apt installs
ENV DEBIAN_FRONTEND=noninteractive

# 1. Compiler, build tools, OpenCV and Eigen (PoseLib depends on Eigen)
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        git \
        ca-certificates \
        libeigen3-dev \
        libopencv-dev \
    && rm -rf /var/lib/apt/lists/*

# 2. Build and install PoseLib from source (pinned release)
ARG POSELIB_VERSION=v2.0.4
RUN git clone --depth 1 --branch ${POSELIB_VERSION} https://github.com/PoseLib/PoseLib.git /tmp/PoseLib \
    && cmake -S /tmp/PoseLib -B /tmp/PoseLib/build \
        -DCMAKE_BUILD_TYPE=Release \
        -DMARCH_NATIVE=OFF \
    && cmake --build /tmp/PoseLib/build -j"$(nproc)" \
    && cmake --install /tmp/PoseLib/build \
    && rm -rf /tmp/PoseLib

# 3. Dependencies of the loop-detection and pose-graph modules go here when
#    they are implemented.

# 4. Work folder: the repository is mounted at /workspace by run_docker.sh
WORKDIR /workspace/c++

CMD ["bash"]
