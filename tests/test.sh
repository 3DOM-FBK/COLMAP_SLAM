#!/usr/bin/env bash
set -e

ROOT="$(cd "$(dirname "$0")" && pwd)"

MAV0="$ROOT/assets/machine_hall/MH_01_easy/MH_01_easy/mav0"
WORK_DIR="$ROOT/test_results/python"

# EuRoC stores images in camX/data/, colmap-odometry expects them directly in camX/
IMAGES="$WORK_DIR/images"
mkdir -p "$IMAGES"
ln -sfn "$MAV0/cam0/data" "$IMAGES/cam0"
ln -sfn "$MAV0/cam1/data" "$IMAGES/cam1"

source "$ROOT/python/.venv/bin/activate"

python "$ROOT/python/cslam.py" \
    -i "$IMAGES" \
    -c "$ROOT/config/config_euroc.yaml" \
    -a "$ROOT/calibration/calibration_euroc.yaml" \
    -r "$ROOT/calibration/camera_rig_euroc.yaml" \
    -w "$WORK_DIR" \
    "$@"

deactivate
