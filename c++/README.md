# COLMAP-SLAM: C++ version

> Work in progress: only the odometry module is implemented.

## Architecture

COLMAP-SLAM runs three modules in parallel, each on its own thread:

```
                 Keyframe                    LoopCandidate
 ┌──────────┐ ──────────────> ┌────────────────┐ ──────────────> ┌────────────┐
 │ odometry │                 │ vloop-detector │                 │ pose-graph │ ──> OptimizedPoses
 └──────────┘ ──────────────────────────────────────────────────> └────────────┘
                 Keyframe (odometry edges)
```

| Module | Input | Output | Status |
|---|---|---|---|
| **odometry** | images (`cam0/`, `cam1/`) | pose of each image, keyframes | done |
| **vloop-detector** | keyframes | loop candidates (keyframe pairs, relative pose) | to do |
| **pose-graph** | keyframes, loop candidates | optimized keyframe poses | to do |

The data types are in [include/cslam/types.h](include/cslam/types.h): `Keyframe`, `LoopCandidate` and `OptimizedPoses`.

- **In one process** (`colmap_slam`), modules are connected by a thread-safe `Channel<T>` ([include/cslam/channel.h](include/cslam/channel.h)).
- **Standalone**, each module has its own executable and exchanges files with the others ([include/cslam/io.h](include/cslam/io.h)). For example, `cslam_odometry` writes `keyframes/*.yml.gz`, and a standalone vloop-detector will read them back with `loadKeyframes()`.

Modules don't know about threads or about each other. They report results through callbacks (see `OdometryCallbacks` in [odometry_module.h](include/cslam/odometry/odometry_module.h)), and the executable decides where the results go: a channel or files.

### Odometry module and colmap-odometry

The odometry module uses colmap-odometry from the submodule, [third_party/colmap-odometry/c++](../third_party/colmap-odometry/c++), and doesn't copy any of it.

colmap-odometry's C++ version is a single file, `src/orb_matching.cpp`, with its own `main()`. [odometry_module.cpp](src/odometry/odometry_module.cpp) compiles that file unchanged, inside the namespace `cslam::colmap_odometry` and with `main()` renamed, and uses its classes (`StereoOdometry`, `MonoOdometry`, `loadFrame`, ...). On top of that, the module selects the keyframes and publishes them.

This works with tag `0.2.0`, but it depends on colmap-odometry's internal function names. If colmap-odometry moves its odometry into a library with a header, the module should use that instead.

## Layout

```
c++/
├── Dockerfile, run_docker.sh    build environment (image: colmap-slam-cpp)
├── CMakeLists.txt
├── include/cslam/
│   ├── types.h                  Keyframe, LoopCandidate, OptimizedPoses
│   ├── channel.h                thread-safe queue between modules
│   ├── io.h                     keyframe and trajectory files
│   └── odometry/odometry_module.h
├── src/
│   ├── core/io.cpp
│   └── odometry/odometry_module.cpp
├── apps/
│   ├── cslam_odometry.cpp       module 1 standalone
│   └── colmap_slam.cpp          all modules, in parallel
└── calibration/                 CARLA sample, in the C++ colmap-odometry format
```

The vloop-detector and pose-graph modules will follow the same pattern: `include/cslam/vloop/`, `src/vloop/` and `apps/cslam_vloop.cpp`, and likewise `pgo/` with `apps/cslam_pgo.cpp`.

## Build

The image is `colmap-slam-cpp`. The ROS version will have its own image, `colmap-slam-ros`, in `ros/`. Make sure the submodule is checked out first (see the [main README](../README.md#cloning-the-repository)).

```bash
cd c++
docker build -t colmap-slam-cpp .
./run_docker.sh            # mounts the whole repository at /workspace, starts in /workspace/c++
```

Inside the container:

```bash
cmake -S . -B build
cmake --build build -j
```

This builds three executables:

| Executable | What it runs |
|---|---|
| `build/colmap_odometry` | upstream colmap-odometry, built unchanged from the submodule |
| `build/cslam_odometry` | odometry module standalone: writes trajectory and keyframes |
| `build/colmap_slam` | full pipeline (for now: odometry, with the keyframes passed to a second thread) |

## Run

On the sample CARLA dataset:

```bash
./build/cslam_odometry ../assets/02_set_with_trajectory/images \
    calibration/calibration_carla.yaml calibration/camera_rig_carla.yaml -o output --gui --scale 0.5 --pnp poselib --features 2000
```

`colmap_slam` takes the same arguments. Run either with `--help` for all options:

- `--scale`, `--pnp`, `--features`, `--sequential`, `--single-core` and `--report` are passed to colmap-odometry.
- `--kf-translation`, `--kf-rotation` and `--kf-max-gap` set when a new keyframe is created (defaults: 1 m, 10°, 10 frames).

The dataset folder must contain `cam0/`, and `cam1/` for stereo, with matching image names. Without `cam1/`, the odometry runs in mono mode, and the scale is arbitrary.

### Calibration files

The calibration file gives `PINHOLE` intrinsics `[fx, fy, cx, cy]` per camera. The rig file gives the pose of `cam1` in the `cam0` frame, `p_cam0 = R * p_cam1 + t`, with the quaternion as `[x, y, z, w]`.

This is the inverse of the rig files in the top-level `calibration/` folder (used by the Python version), so the files in `c++/calibration/` have the sign of the translation flipped.

### Output

| File | Content |
|---|---|
| `trajectory.txt` | pose of every image: `image_name tx ty tz qw qx qy qz`, cam0 camera-to-world, same format as the Python version |
| `keyframes.txt` | the same, for keyframes only |
| `keyframes/<id>.yml.gz` | one file per keyframe: pose, intrinsics, ORB keypoints and descriptors, path to the image |
