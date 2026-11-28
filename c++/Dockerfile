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

# 3. ONNX Runtime (CPU) C++ library, for NetVLAD in the vloop-detector. Taken
#    from the official NuGet package (pinned version and checksum), which ships
#    the Linux x64 library and the C/C++ headers.
ARG ONNXRUNTIME_VERSION=1.20.1
ARG ONNXRUNTIME_SHA256=9c32108e9a1c78b090a95c2a219f244dd5f067d4caf68fb0f967103f3f20839c
RUN apt-get update && apt-get install -y --no-install-recommends curl unzip \
    && rm -rf /var/lib/apt/lists/* \
    && curl -sSL -o /tmp/ort.nupkg \
        https://www.nuget.org/api/v2/package/Microsoft.ML.OnnxRuntime/${ONNXRUNTIME_VERSION} \
    && echo "${ONNXRUNTIME_SHA256}  /tmp/ort.nupkg" | sha256sum -c - \
    && unzip -q /tmp/ort.nupkg 'build/native/include/*' 'runtimes/linux-x64/native/*' -d /tmp/ort \
    && mkdir -p /usr/local/include/onnxruntime \
    && cp /tmp/ort/build/native/include/*.h /usr/local/include/onnxruntime/ \
    && cp /tmp/ort/runtimes/linux-x64/native/*.so /usr/local/lib/ \
    && ldconfig \
    && rm -rf /tmp/ort /tmp/ort.nupkg

# 4. Dependencies of the pose-graph module go here when it is implemented.

# 5. Work folder: the repository is mounted at /workspace by run_docker.sh
WORKDIR /workspace/c++

CMD ["bash"]
