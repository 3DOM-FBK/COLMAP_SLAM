# COLMAP-SLAM, ROS 2 version

ROS 2 **Jazzy** interface of the C++ COLMAP-SLAM (same ROS version as
`third_party/colmap-odometry/ros`). Available: SLAM (stereo and mono): visual
odometry, loop detection (vloop-detector) and pose-graph optimization, plus
bag viewing in rviz2.

## How the C++ code is used

The ROS package contains no SLAM code. The nodes link the C++ libraries
**from the C++ build folder, `c++/build`**, the same one the C++ executables
are built in:

- `c++/CMakeLists.txt` exports its libraries there (`cslamConfig.cmake`), so
  `cslam_ros/CMakeLists.txt` finds them with `find_package(cslam)`.
- every `colcon build` first runs an incremental `cmake --build c++/build` for
  the libraries the nodes use, then relinks the nodes. A change in `c++/` is
  compiled once and used by both the C++ executables and the ROS nodes. If
  `c++/build` does not exist yet, it is configured automatically.
- the node is a thin wrapper, wired like the C++ full pipeline
  (`c++/apps/colmap_slam.cpp`): it converts the ROS images and calls
  `cslam::OdometryModule::process()` (the streaming entry point of the
  odometry module, same code as `run()` on an image folder), then passes the
  keyframes to `cslam::VLoopDetector` and every frame and verified loop to
  `cslam::PoseGraph`, each module on its own thread. On EuRoC MH_01 (stereo,
  whole bag at real-time rate) it gives the same results as `colmap_slam`:
  same 378 keyframes, same 75 loops (72 verified), ATE 2.74 m (odometry) and
  0.47 m (optimized).

  The modules run in one process because they exchange C++ objects in memory
  (keyframe images, features, 3D points); separate ROS nodes would need
  messages for all of them.

```
ros/
├── Dockerfile, build_docker.sh, run_docker.sh, docker/entrypoint.sh
└── cslam_ros/                       ROS 2 package (ament_cmake)
    ├── src/slam_node.cpp            SLAM node (odometry, vloop-detector, pose graph)
    ├── config/slam.yaml             node parameters (options of the three modules)
    ├── launch/slam.launch.py        SLAM (+ bag playback, rviz2)
    ├── launch/odometry.launch.py    the same with loop_closure:=false
    ├── launch/view_bag.launch.py    bag playback + rviz2
    ├── rviz/                        rviz2 layouts
    └── scripts/images_to_bag.py     image folders -> ROS 2 bag (for tests)
```

## Docker

The image is built on top of the C++ image (`c++/Dockerfile`, same
dependencies) and adds ROS 2 Jazzy, rviz2 and rosbag2.

```bash
cd ros
./build_docker.sh                      # builds colmap-slam-cpp first if missing
DATA_DIR=/path/to/bags ./run_docker.sh # repo at /workspace, DATA_DIR at /data
```

`run_docker.sh` forwards X11 (rviz2), uses the host network/IPC (nodes on the
host can see the topics) and the NVIDIA GPU when available, and runs as the
host user. ROS and the workspace are sourced automatically.

Inside the container (in `/workspace/ros`):

```bash
colcon build && source install/setup.bash
```

## SLAM

Two launch files, same arguments:

| launch file | runs | rviz2 shows |
|---|---|---|
| `slam.launch.py` | full SLAM: odometry + loop detection + pose-graph optimization | odometry path (green), optimized path (orange), loops (blue: verified, yellow: tentative), keyframes |
| `odometry.launch.py` | visual odometry only (= `slam.launch.py loop_closure:=false`) | odometry path, keyframes |

```bash
# Visual odometry only, EuRoC stereo on a bag
ros2 launch cslam_ros odometry.launch.py \
    calibration_file:=/workspace/calibration/calibration_euroc.yaml \
    rig_file:=/workspace/calibration/camera_rig_euroc.yaml \
    bag:=/data/MH_01_easy/MH_01_easy_ros2

# Full SLAM, EuRoC stereo on a bag (same arguments)
ros2 launch cslam_ros slam.launch.py \
    calibration_file:=/workspace/calibration/calibration_euroc.yaml \
    rig_file:=/workspace/calibration/camera_rig_euroc.yaml \
    bag:=/data/MH_01_easy/MH_01_easy_ros2
```

The EuRoC calibration files are the defaults, so for EuRoC both commands also
work with `bag:=` only. Loops appear only when the camera comes back to a
place already seen (on MH_01, well into the sequence); each verified loop is
printed (`Verified loop: keyframe ...`) and the optimized path is corrected.

More examples (each works with `odometry.launch.py` too):

```bash
# mono
ros2 launch cslam_ros slam.launch.py mode:=mono bag:=/data/MH_01_easy.bag

# own camera, on a bag: calibration files, image topics of the bag, bag path
# (ROS 2 bag folder or .mcap/.db3 file, or a ROS 1 .bag)
ros2 launch cslam_ros slam.launch.py \
    calibration_file:=/workspace/calibration/calibration_xxx.yaml \
    rig_file:=/workspace/calibration/camera_rig_xxx.yaml \
    image0:=/left/image_raw image1:=/right/image_raw \
    bag:=/data/my_bag

# own camera, live: as above without bag:= (the node subscribes to the
# camera driver's topics)
ros2 launch cslam_ros slam.launch.py \
    calibration_file:=/workspace/calibration/calibration_xxx.yaml \
    rig_file:=/workspace/calibration/camera_rig_xxx.yaml \
    image0:=/left/image_raw image1:=/right/image_raw
```

`image0` / `image1` must be the topic names in the bag (`ros2 bag info
/data/my_bag` lists them) or published by the camera driver.

| argument | default | |
|---|---|---|
| `mode` | `stereo` | `stereo` (`image0` + `image1`) or `mono` (`image0`) |
| `calibration_file` | `calibration/calibration_euroc.yaml` | intrinsics of cam0 (and cam1), format of the C++ version |
| `rig_file` | `calibration/camera_rig_euroc.yaml` | pose of cam1 in the cam0 frame (stereo only) |
| `image0`, `image1` | `/cam0/image_raw`, `/cam1/image_raw` | image topics (left, right) |
| `loop_closure` | `true` | loop detection + pose graph; `false`: odometry only |
| `params_file` | `config/slam.yaml` | module options (odometry, vloop-detector, pose graph) |
| `bag` | (live) | bag to play; a ROS 1 `.bag` is converted once to `<name>_ros2/` |
| `rate`, `loop`, `bag_delay` | `1.0`, `false`, `3.0` | bag playback (delay: node start-up) |
| `rviz` | `true` | start rviz2 |
| `shutdown_at_end` | `false` | stop everything (and write the output files) when the bag ends, for tests |
| `output_dir` | (none) | also write the files of `colmap_slam`: `trajectory.txt`, `keyframes.txt`, `loops.txt`, `trajectory_optimized.txt` (at shutdown) |

The options in `config/slam.yaml` have the meaning of the command-line
options of the C++ executables (`c++/apps/cli.h`); copy the file and pass it
with `params_file:=`. Learned features (`detector: superpoint`, ...) need the
ONNX models exported in the colmap-odometry submodule. Loop detection needs
the NetVLAD model `c++/models/netvlad_pitts30k.onnx` (see `c++/README.md`;
`netvlad_model` to use another path).

Node `cslam` (stereo frames synchronized by timestamp):

| topic | type | |
|---|---|---|
| `~/odometry` | `nav_msgs/Odometry` | odometry pose of cam0, every frame |
| `~/path` | `nav_msgs/Path` | odometry poses |
| `~/keyframes` | `geometry_msgs/PoseArray` | keyframe poses (odometry) |
| `~/path_optimized` | `nav_msgs/Path` | pose-graph estimate of every frame, after each loop and every `optimized_publish_period` |
| `~/loops` | `visualization_msgs/MarkerArray` | loops between optimized keyframe positions: verified (blue), tentative (yellow) |
| TF `odom` → `cam0` | | odometry pose of cam0 |

`odom` is the cam0 frame of the first image (optical axes: x right, y down,
z forward), in metres for stereo and arbitrary units for mono; the optimized
poses are in the same frame (the pose graph fixes the first frame). The launch
file adds a static `map` → `odom` rotation so that `map` has ROS axes
(x forward, z up), the fixed frame in rviz2.

Each module runs on its own thread, so the odometry never waits for the loop
detection or the optimization. If the odometry is slower than the camera, up
to `max_queue` frames wait and newer ones are dropped (with a warning): play
bags slower (`rate:=0.5`). On EuRoC (RTX 3050 Laptop): stereo ORB odometry
~20 ms per frame, NetVLAD + loop search ~26 ms per keyframe (GPU), pose-graph
update ~0.6 ms.

In mono, loops are detected but never verified (verification needs the stereo
3D points), so the pose graph (scale-aware, Similarity3) only uses the
odometry, as in `colmap_slam`.

## View a bag

```bash
ros2 launch cslam_ros view_bag.launch.py bag:=/data/my_bag \
    image_topics:="/cam0/image_raw /cam1/image_raw" rate:=0.5 loop:=true
```

`image_topics`: one rviz2 Image display each (`ros2 bag info` lists the
topics). Without `bag:=` only rviz2 starts.

### No ROS 2 bag?

- ROS 1 bag (e.g. EuRoC `MH_01_easy.bag`): pass it directly (`bag:=/data/MH_01_easy.bag`).
  It is converted once (with `rosbags-convert`, a few minutes for 2.5 GB) to a
  ROS 2 bag in `MH_01_easy_ros2/` next to it; the next runs play that. By hand:
  `rosbags-convert --src /data/MH_01_easy.bag --dst /data/MH_01_easy_ros2 --dst-storage mcap`
- Image folders (e.g. EuRoC, names = timestamps in ns):
  ```bash
  ros2 run cslam_ros images_to_bag.py /data/MH_01_easy/mav0/cam0/data \
      --right /data/MH_01_easy/mav0/cam1/data -o /data/MH_01_easy_bag
  ```
