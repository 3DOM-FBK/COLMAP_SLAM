# syntax=docker/dockerfile:1
# ROS Noetic + FAST-LIO (+ laspy to convert the raw LAZ/CSV data into a rosbag)
FROM ros:noetic-perception

RUN apt-get update && apt-get install -y --no-install-recommends \
        git python3-pip libeigen3-dev libpcl-dev \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m pip install --no-cache-dir -U pip \
    && python3 -m pip install --no-cache-dir --only-binary lazrs laspy lazrs

WORKDIR /ws/src
# FAST-LIO only needs the livox CustomMsg definition, not the full driver/SDK.
RUN mkdir -p livox_ros_driver/msg && cd livox_ros_driver && \
    printf 'uint32 offset_time\nfloat32 x\nfloat32 y\nfloat32 z\nuint8 reflectivity\nuint8 tag\nuint8 line\n' > msg/CustomPoint.msg && \
    printf 'Header header\nuint64 timebase\nuint32 point_num\nuint8 lidar_id\nuint8[3] rsvd\nCustomPoint[] points\n' > msg/CustomMsg.msg && \
    printf 'cmake_minimum_required(VERSION 3.0.2)\nproject(livox_ros_driver)\nfind_package(catkin REQUIRED COMPONENTS message_generation std_msgs)\nadd_message_files(FILES CustomPoint.msg CustomMsg.msg)\ngenerate_messages(DEPENDENCIES std_msgs)\ncatkin_package(CATKIN_DEPENDS message_runtime std_msgs)\n' > CMakeLists.txt && \
    printf '<package format="2"><name>livox_ros_driver</name><version>0.0.0</version><description>msgs</description><maintainer email="none@example.com">none</maintainer><license>MIT</license><buildtool_depend>catkin</buildtool_depend><depend>std_msgs</depend><build_depend>message_generation</build_depend><exec_depend>message_runtime</exec_depend></package>\n' > package.xml

RUN git clone --recursive --depth 1 https://github.com/hku-mars/FAST_LIO.git

WORKDIR /ws
RUN . /opt/ros/noetic/setup.sh && catkin_make -DCMAKE_BUILD_TYPE=Release -j4 \
    && echo "source /ws/devel/setup.bash" >> /root/.bashrc
