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

# Run as the host user, so build/ and output files are not owned by root.
docker run "${TTY_FLAGS[@]}" --rm \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  -e DISPLAY="${DISPLAY:-}" \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  -v "$REPO_ROOT":/workspace \
  -w /workspace/c++ \
  "$IMAGE" "$@"
