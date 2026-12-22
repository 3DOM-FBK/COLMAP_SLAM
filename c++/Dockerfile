# COLMAP-SLAM, C++ version: build container with OpenCV, Eigen, PoseLib and
# ONNX Runtime with CUDA (NetVLAD on the GPU, CPU fallback without a GPU).
# Based on third_party/colmap-odometry/c++/Dockerfile (the ROS version will
# have its own image, colmap-slam-ros, in ros/).
#
# Build (from inside the c++/ folder):
#   docker build -t colmap-slam-cpp .
#
# Run with ./run_docker.sh. It mounts the whole repository (the C++ code needs
# third_party/colmap-odometry) at /workspace and starts in /workspace/c++, and
# passes the GPU to the container when the host has one.

# CUDA 12 + cuDNN 9 runtime: what the ONNX Runtime 1.20 CUDA provider needs.
# The image also works without a GPU (NetVLAD then runs on the CPU).
FROM nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04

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

# 3. ONNX Runtime C++ library with the CUDA provider, for NetVLAD in the
#    vloop-detector. Taken from the official NuGet package (pinned version and
#    checksum), which ships the Linux x64 libraries and the C/C++ headers. The
#    package is ~260 MB and NuGet can be slow: if deps/ holds a copy
#    (deps/Microsoft.ML.OnnxRuntime.Gpu.Linux.<version>.nupkg), it is used
#    instead of downloading it. The checksum is verified either way.
ARG ONNXRUNTIME_VERSION=1.20.1
ARG ONNXRUNTIME_SHA256=02b829019e5624d4464b0debc7b484d2ef9b4b4015a07ed02f48e183a845d4ea
COPY deps/ /tmp/deps/
RUN apt-get update && apt-get install -y --no-install-recommends curl unzip \
    && rm -rf /var/lib/apt/lists/* \
    && PKG=/tmp/deps/Microsoft.ML.OnnxRuntime.Gpu.Linux.${ONNXRUNTIME_VERSION}.nupkg \
    && if [ ! -f "$PKG" ]; then \
           curl -sSL -o "$PKG" \
               https://www.nuget.org/api/v2/package/Microsoft.ML.OnnxRuntime.Gpu.Linux/${ONNXRUNTIME_VERSION}; \
       fi \
    && echo "${ONNXRUNTIME_SHA256}  $PKG" | sha256sum -c - \
    && unzip -q "$PKG" 'buildTransitive/native/include/*' \
        'runtimes/linux-x64/native/libonnxruntime.so' \
        'runtimes/linux-x64/native/libonnxruntime_providers_shared.so' \
        'runtimes/linux-x64/native/libonnxruntime_providers_cuda.so' -d /tmp/ort \
    && mkdir -p /usr/local/include/onnxruntime \
    && cp /tmp/ort/buildTransitive/native/include/*.h /usr/local/include/onnxruntime/ \
    && cp /tmp/ort/runtimes/linux-x64/native/*.so /usr/local/lib/ \
    && ldconfig \
    && rm -rf /tmp/ort /tmp/deps

# 4. GTSAM, for the pose-graph module (Ubuntu 24.04 package, 4.2.0, built
#    with the system Eigen like PoseLib).
#    GTSAMConfig.cmake looks for these Boost components, TBB, METIS and
#    SuiteSparse (ccolamd, linked by the gtsam target). The
#    package's CMake exports also list libCppUnitLite.a (GTSAM's unit-test
#    library), which the package does not ship: an empty archive stands in for
#    it so find_package(GTSAM) works. It is never linked.
RUN apt-get update && apt-get install -y --no-install-recommends libgtsam-dev \
        libboost-serialization-dev libboost-system-dev libboost-filesystem-dev \
        libboost-thread-dev libboost-program-options-dev libboost-date-time-dev \
        libboost-timer-dev libboost-chrono-dev libboost-regex-dev libtbb-dev libmetis-dev \
        libsuitesparse-dev \
    && rm -rf /var/lib/apt/lists/* \
    && ar rc /usr/lib/x86_64-linux-gnu/libCppUnitLite.a

# 5. libE57Format (pinned release, built from source; Ubuntu has no package)
#    and Xerces-C, which it needs: the relocalization module reads E57 point
#    clouds (and LAS, with its own reader).
ARG E57FORMAT_VERSION=v3.4.1
RUN apt-get update && apt-get install -y --no-install-recommends libxerces-c-dev \
    && rm -rf /var/lib/apt/lists/* \
    && git clone --depth 1 --branch ${E57FORMAT_VERSION} https://github.com/asmaloney/libE57Format.git /tmp/libE57Format \
    && cmake -S /tmp/libE57Format -B /tmp/libE57Format/build -DCMAKE_BUILD_TYPE=Release \
        -DE57_BUILD_TEST=OFF -DE57_BUILD_SHARED=ON -DCMAKE_INSTALL_PREFIX=/usr/local \
    && cmake --build /tmp/libE57Format/build -j"$(nproc)" \
    && cmake --install /tmp/libE57Format/build \
    && ldconfig \
    && rm -rf /tmp/libE57Format

# 6. Work folder: the repository is mounted at /workspace by run_docker.sh
WORKDIR /workspace/c++

CMD ["bash"]
