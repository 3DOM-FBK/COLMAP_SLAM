# COLMAP-SLAM, ROS 2 version (Jazzy, same ROS version as colmap-odometry/ros).
#
# The image is built on top of the C++ image (c++/Dockerfile, colmap-slam-cpp),
# so it has the same dependencies (OpenCV, Eigen, PoseLib, ONNX Runtime CUDA,
# GTSAM, libE57Format) defined in one place, and adds ROS 2 Jazzy, rviz2 and
# rosbag2. Both images are Ubuntu 24.04 (noble), the platform of ROS 2 Jazzy.
#
# The code is not copied in the image: run_docker.sh mounts the whole
# repository at /workspace, and the ROS package (ros/cslam_ros) links the C++
# libraries from the C++ build folder, /workspace/c++/build (colcon build
# rebuilds them there first). A change in c++/ is picked up by the next
# "colcon build".
#
# Build (from inside the ros/ folder):  ./build_docker.sh
# Run:                                  ./run_docker.sh

ARG BASE_IMAGE=colmap-slam-cpp
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive

# 1. ROS 2 apt repository (official ros2-apt-source package, pinned release)
ARG ROS_APT_SOURCE_VERSION=1.3.0
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl ca-certificates locales software-properties-common \
    && add-apt-repository -y universe \
    && curl -sSL -o /tmp/ros2-apt-source.deb \
        "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ROS_APT_SOURCE_VERSION}/ros2-apt-source_${ROS_APT_SOURCE_VERSION}.noble_all.deb" \
    && apt-get install -y /tmp/ros2-apt-source.deb \
    && rm /tmp/ros2-apt-source.deb \
    && locale-gen en_US.UTF-8 \
    && rm -rf /var/lib/apt/lists/*
ENV LANG=en_US.UTF-8 LC_ALL=en_US.UTF-8

# 2. ROS 2 Jazzy: core, build tools, rviz2, rosbag2 (sqlite3 + mcap) and the
#    image transport plugins (to play bags with compressed images).
RUN apt-get update && apt-get install -y --no-install-recommends \
        ros-jazzy-ros-base \
        ros-jazzy-rviz2 \
        ros-jazzy-rosbag2 \
        ros-jazzy-rosbag2-storage-mcap \
        ros-jazzy-cv-bridge \
        ros-jazzy-image-transport-plugins \
        ros-jazzy-rqt-image-view \
        ros-dev-tools \
        python3-opencv \
        python3-pip \
    && rm -rf /var/lib/apt/lists/*

# 3. rosbags, to convert ROS 1 bags (e.g. EuRoC .bag) to ROS 2:
#    rosbags-convert --src MH_01_easy.bag --dst MH_01_easy
RUN pip install --no-cache-dir --break-system-packages rosbags

# 4. rviz2 needs the NVIDIA graphics libraries too, not only compute (the CUDA
#    base image sets compute,utility).
ENV NVIDIA_DRIVER_CAPABILITIES=all

# 5. Source ROS (and the workspace, once built) in every shell, also when the
#    container runs as the host user (run_docker.sh).
COPY docker/entrypoint.sh /usr/local/bin/cslam_entrypoint.sh
RUN chmod +x /usr/local/bin/cslam_entrypoint.sh \
    && echo '. /opt/ros/jazzy/setup.bash' >> /etc/bash.bashrc \
    && echo '[ -f /workspace/ros/install/setup.bash ] && . /workspace/ros/install/setup.bash' >> /etc/bash.bashrc

WORKDIR /workspace/ros
ENTRYPOINT ["/usr/local/bin/cslam_entrypoint.sh"]
CMD ["bash"]
