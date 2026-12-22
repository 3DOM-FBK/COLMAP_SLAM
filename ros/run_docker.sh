#!/usr/bin/env bash
# Start the colmap-slam-ros container with the whole repository mounted at
# /workspace (the ROS package compiles the C++ modules from /workspace/c++),
# X11 forwarding for rviz2 and, optionally, a data folder (rosbags) at /data.
#
# Usage: DATA_DIR=/path/to/bags ./run_docker.sh [command ...]   (default: bash)
#
# Build the image first with:  ./build_docker.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
IMAGE="${IMAGE:-colmap-slam-ros}"

# Allow the container to open windows on the host X server (rviz2).
xhost +local:docker >/dev/null 2>&1 || true

# Interactive terminal only when there is one (so scripts and CI work too).
TTY_FLAGS=()
if [ -t 0 ] && [ -t 1 ]; then TTY_FLAGS=(-it); fi

# GPU (ONNX Runtime CUDA, rviz2 OpenGL) when the host has an NVIDIA driver.
# Needs the NVIDIA Container Toolkit. Override with GPU_FLAGS, e.g.
# GPU_FLAGS="--gpus all" for older Docker versions, or GPU_FLAGS="" for CPU only.
if [ -z "${GPU_FLAGS+x}" ]; then
  GPU_FLAGS=""
  if command -v nvidia-smi >/dev/null 2>&1; then GPU_FLAGS="--device nvidia.com/gpu=all"; fi
fi
read -r -a GPU_ARGS <<< "$GPU_FLAGS"

EXTRA_ARGS=()
# Intel/AMD GPUs for OpenGL (rviz2) when there is no NVIDIA one.
if [ -d /dev/dri ]; then EXTRA_ARGS+=(--device /dev/dri); fi
# Data folder (rosbags, image sequences), mounted at /data.
if [ -n "${DATA_DIR:-}" ]; then EXTRA_ARGS+=(-v "$(realpath "$DATA_DIR")":/data); fi

# Host network and IPC, so ROS 2 nodes on the host and in other containers are
# visible. Run as the host user, so build/ install/ log/ are not owned by root.
docker run "${TTY_FLAGS[@]}" "${GPU_ARGS[@]}" "${EXTRA_ARGS[@]}" --rm \
  --net=host --ipc=host \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  -e ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}" \
  -e DISPLAY="${DISPLAY:-}" \
  -e QT_X11_NO_MITSHM=1 \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  -v "$REPO_ROOT":/workspace \
  -w /workspace/ros \
  "$IMAGE" "$@"
