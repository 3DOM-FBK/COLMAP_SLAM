# FAST-LIO LiDAR-inertial odometry on raw Livox Mid-360 data

Runs [FAST-LIO](https://github.com/hku-mars/FAST_LIO) (ROS Noetic, in Docker) on a raw recording folder
such as `continousScanning_0878/`. The pipeline only reads `lidar*.laz` (points, per-point `gps_time` in s)
and `imu*.csv` (`t[ns] gyro[rad/s] acc[g] flag`). Photos, GNSS and `ls*.lidar` are ignored.

| File | Purpose |
|---|---|
| `Dockerfile` | ROS Noetic + FAST-LIO + `livox_ros_driver` msgs + laspy |
| `to_bag.py` | raw LAZ/CSV → `data.bag` (`/livox/imu`, `/livox/lidar` as 10 Hz PointCloud2) |
| `mid360.yaml` | FAST-LIO config (velodyne-style input, Mid-360 factory extrinsics) |
| `save_traj.py` | records `/Odometry` → TUM trajectory |
| `pcd_to_ply.py` | FAST-LIO map `scans.pcd` → `map.ply` |
| `run.sh` | runs all of the above |

## Quick start

```bash
./run.sh continousScanning_0878            # -> output/continousScanning_0878/
./run.sh <data_dir> [out_dir] [play_rate]  # play_rate defaults to 2 (2x real time)
```

Outputs in `out_dir`:
- `trajectory_tum.txt`: IMU/body pose per scan, `t x y z qx qy qz qw`, in the first IMU frame (`camera_init`)
- `map.ply`: registered point cloud (x y z intensity), downsampled per scan
- `fast_lio.log`: FAST-LIO console output
- `data.bag`: the converted bag. It is reused when present, so delete it to convert again.

## Manual steps

Build the image:
```bash
docker build -t fast_lio .
```

Start a container (run this from the `lidar/` folder):
```bash
docker run -it --rm \
  -v $PWD/continousScanning_0878:/data:ro -v $PWD:/scripts:ro \
  -v $PWD/output/continousScanning_0878:/out -v $PWD/output/continousScanning_0878:/ws/src/FAST_LIO/PCD \
  -v $PWD/mid360.yaml:/ws/src/FAST_LIO/config/mid360.yaml:ro \
  fast_lio bash
```

Inside the container:
```bash
source /ws/devel/setup.bash
python3 /scripts/to_bag.py /data /out/data.bag                  # 1. convert raw data
roscore > /dev/null &                                            # 2. ROS master
roslaunch fast_lio mapping_mid360.launch rviz:=false &           # 3. FAST-LIO
python3 /scripts/save_traj.py /out/trajectory_tum.txt &          # 4. trajectory recorder
rosbag play -r 2 /out/data.bag                                   # 5. play data
# wait for save_traj.py to exit, then stop FAST-LIO with Ctrl+C / kill -INT (it writes /out/scans.pcd)
python3 /scripts/pcd_to_ply.py /out/scans.pcd /out/map.ply      # 6. map to PLY
```

## Notes
- The full 19 min sequence makes a ~3.3 GB bag, and the map is ~57 M points (~0.9 GB PLY).
- Set `dense_publish_en: true` in `mid360.yaml` for a denser map (much larger file). Point decimation
  (`point_filter_num`) and voxel sizes are set in FAST-LIO's `mapping_mid360.launch`.
- FAST-LIO does not gravity-align its world frame. It is the IMU frame at the first scan.
