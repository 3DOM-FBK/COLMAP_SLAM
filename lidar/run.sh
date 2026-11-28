#!/bin/bash
# LiDAR-inertial odometry with FAST-LIO on a raw Livox Mid-360 recording.
# Usage: ./run.sh <data_dir> [out_dir] [play_rate]
# Output: out_dir/{trajectory_tum.txt, map.ply, fast_lio.log, data.bag}
set -e
cd "$(dirname "$0")"
DATA=$(realpath "$1")
OUT=$(realpath -m "${2:-output/$(basename "$DATA")}")
RATE=${3:-2}
mkdir -p "$OUT"
docker image inspect fast_lio >/dev/null 2>&1 || docker build -t fast_lio .

docker run --rm -e RATE="$RATE" -e OWNER="$(id -u):$(id -g)" \
    -v "$DATA":/data:ro -v "$PWD":/scripts:ro -v "$OUT":/out -v "$OUT":/ws/src/FAST_LIO/PCD \
    -v "$PWD/mid360.yaml":/ws/src/FAST_LIO/config/mid360.yaml:ro \
    fast_lio bash -c '
source /ws/devel/setup.bash
[ -f /out/data.bag ] || python3 /scripts/to_bag.py /data /out/data.bag
roscore > /dev/null & sleep 3
roslaunch fast_lio mapping_mid360.launch rviz:=false > /out/fast_lio.log 2>&1 & LIO=$!
python3 /scripts/save_traj.py /out/trajectory_tum.txt & TRAJ=$!
sleep 3
rosbag play -q -r $RATE /out/data.bag
wait $TRAJ                   # returns once FAST-LIO stops publishing poses
kill -INT $LIO; wait $LIO    # on shutdown FAST-LIO writes scans.pcd
python3 /scripts/pcd_to_ply.py /out/scans.pcd /out/map.ply && rm /out/scans.pcd
chown -R $OWNER /out
'
