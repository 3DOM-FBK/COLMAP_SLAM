#!/usr/bin/env bash
# Build the colmap-slam-ros image. It is built on top of the C++ image
# (colmap-slam-cpp, c++/Dockerfile), which is built first if missing.
#
# Usage: ./build_docker.sh            (REBUILD_CPP=1 to rebuild the C++ image too)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
CPP_IMAGE="${CPP_IMAGE:-colmap-slam-cpp}"
IMAGE="${IMAGE:-colmap-slam-ros}"

if [ "${REBUILD_CPP:-0}" = 1 ] || ! docker image inspect "$CPP_IMAGE" >/dev/null 2>&1; then
  echo ">> Building the C++ base image $CPP_IMAGE"
  docker build -t "$CPP_IMAGE" "$REPO_ROOT/c++"
fi

echo ">> Building $IMAGE"
docker build --build-arg BASE_IMAGE="$CPP_IMAGE" -t "$IMAGE" "$SCRIPT_DIR"
