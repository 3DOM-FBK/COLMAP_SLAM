#!/usr/bin/env bash
# Start the colmap-slam-cpp container with the whole repository mounted at
# /workspace (the C++ code needs ../third_party/colmap-odometry).
#
# Usage: ./run_docker.sh [command ...]   (default: bash)
#
# Build the image first with:  docker build -t colmap-slam-cpp .
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
IMAGE="${IMAGE:-colmap-slam-cpp}"

# Allow the container to open windows on the host X server (GUI).
xhost +local:docker >/dev/null 2>&1 || true

# Interactive terminal only when there is one (so scripts and CI work too).
TTY_FLAGS=()
if [ -t 0 ] && [ -t 1 ]; then TTY_FLAGS=(-it); fi

# GPU (for NetVLAD) when the host has an NVIDIA driver. Needs the NVIDIA
# Container Toolkit. Override with GPU_FLAGS, e.g. GPU_FLAGS="--gpus all" for
# older Docker versions, or GPU_FLAGS="" to run on the CPU only.
if [ -z "${GPU_FLAGS+x}" ]; then
  GPU_FLAGS=""
  if command -v nvidia-smi >/dev/null 2>&1; then GPU_FLAGS="--device nvidia.com/gpu=all"; fi
fi
read -r -a GPU_ARGS <<< "$GPU_FLAGS"

# Run as the host user, so build/ and output files are not owned by root.
docker run "${TTY_FLAGS[@]}" "${GPU_ARGS[@]}" --rm \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  -e DISPLAY="${DISPLAY:-}" \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  -v "$REPO_ROOT":/workspace \
  -w /workspace/c++ \
  "$IMAGE" "$@"
