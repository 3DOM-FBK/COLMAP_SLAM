# COLMAP-SLAM: C++ version

## Architecture

COLMAP-SLAM runs three modules in parallel, each on its own thread:

```
                 Keyframe                  verified loops
 ┌──────────┐ ──────────────> ┌────────────────┐ ──────────────> ┌────────────┐
 │ odometry │                 │ vloop-detector │                 │ pose-graph │ ──> optimized poses
 └──────────┘ ──────────────────────────────────────────────────> └────────────┘
                 pose of every frame (odometry edges)
```

| Module | Input | Output |
|---|---|---|
| **odometry** | images (`cam0/`, `cam1/`) | pose of each frame, keyframes |
| **vloop-detector** | keyframes | loops: tentative (retrieval), verified (resection, relative pose) |
| **pose-graph** | pose of every frame, verified loops | optimized pose of every frame |

The data types are in [include/cslam/types.h](include/cslam/types.h): `Keyframe`, `LoopCandidate` and `OptimizedPoses`.

- **In one process** (`colmap_slam`), modules are connected by a thread-safe `Channel<T>` ([include/cslam/channel.h](include/cslam/channel.h)).
- **Standalone**, each module has its own executable and exchanges files with the others ([include/cslam/io.h](include/cslam/io.h)). `cslam_odometry` writes `trajectory.txt` and `keyframes.txt`, which `cslam_vloop` reads. `cslam_pgo` reads `trajectory.txt` and `loops.txt`.

Modules don't know about threads or about each other. They report results through callbacks or return values, and the executable decides where the results go: a channel or files.

### Odometry module and colmap-odometry

The odometry module uses colmap-odometry from the submodule, [third_party/colmap-odometry/c++](../third_party/colmap-odometry/c++), and doesn't copy any of it.

colmap-odometry's C++ version is a single file, `src/matching.cpp`, with its own `main()`. [odometry_module.cpp](src/odometry/odometry_module.cpp) compiles that file unchanged, inside the namespace `cslam::colmap_odometry` and with `main()` renamed, and uses its classes (`StereoOdometry`, `MonoOdometry`, `loadFrame`, ...). On top of that, the module selects the keyframes and publishes them.

This works with tag `0.2.0`, but it depends on colmap-odometry's internal function names. If colmap-odometry moves its odometry into a library with a header, the module should use that instead.

For stereo keyframes, the module also passes on the 3D points that colmap-odometry triangulated from cam0 and cam1, in the cam0 frame, with the cam0 keypoint of each. They are not recomputed. This needs a small addition to colmap-odometry: `StepResult::points3d` in `matching.cpp`, 5 lines, backwards compatible. There are two more changes:

- **Mono constant-velocity check:** it needs `MonoOdometry::setLastPose` (11 lines).
- **OPENCV camera model:** it changes `readIntrinsics`, triangulation, PnP and the essential matrix. PINHOLE files behave as before.

None of these is in tag `0.2.0` yet.

### vloop-detector

[vloop_detector.h](include/cslam/vloop/vloop_detector.h) receives each keyframe and works in four steps:

1. **Descriptor:** it computes a [NetVLAD](https://github.com/Relja/netvlad) global descriptor: VGG16 + NetVLAD + PCA whitening, 4096 values, with the Pitts30k weights. The descriptor is computed from the grayscale keyframe image in memory, or from the colour image on disk with `--vloop-color`.
2. **Memory:** it keeps, per keyframe, the global descriptor, the cam0 keypoints and local descriptors (ORB or SIFT), and the 3D points from colmap-odometry. The image is not kept. The keyframe itself is released as soon as this is stored. On CARLA with 2000 ORB features this is about 115 KB per keyframe, so 151 MB for 1306 keyframes.
3. **Search:** it compares the new descriptor with every older keyframe except the last 30 (cosine similarity). If the best similarity is at least `--loop-similarity`, it is a *tentative* loop.
4. **Verification:** the 3D points of the old keyframe are matched to the keypoints of the new one by their local descriptors (Hamming for ORB, L2 for SIFT) with a ratio test. Then cam0 of the new keyframe is resected on them with PoseLib (P3P LO-RANSAC + non-linear refinement, 2 px). With at least `--loop-inliers` inliers (default 20), the loop is *verified*: `LoopCandidate::verified = true`, with the relative pose `T_query_match` (`p_query = T * p_match`, cam0 frames, metres). The detector keeps every verified loop (`verifiedLoops()`) for the pose-graph module.

Verification needs the 3D points, so it works with stereo only. Mono keyframes, and the standalone `cslam_vloop`, which has no features, keep their loops tentative.

On CARLA frames 100–1500, 177 of the 196 tentative loops are verified, and all 177 are true. Compared with the ground truth, the distance between the two cameras is off by 0.06 m (median, 90% within 0.5 m, worst 3.4 m), and the rotation angle by 0.09° (median, worst 8.4°). The 19 loops that stayed tentative had at most 19 inliers.

NetVLAD runs on the GPU through [ONNX Runtime](https://onnxruntime.ai/) (CUDA). Its input is the keyframe image downsampled by `--vloop-scale` (default 0.5). For example, with odometry `--scale 0.5` the 1920×1080 images become 960×540 keyframes and a 480×270 NetVLAD input. If there is no GPU, or no NVIDIA driver in the container, it prints the reason and runs on the CPU. `--vloop-device cpu` forces the CPU.

In `colmap_slam` the vloop-detector runs on its own thread, so the odometry never waits for it. Frames 100–600 of the CARLA dataset (RTX 3050 Laptop, a keyframe on almost every frame):

| | GPU (CUDA) | CPU fallback |
|---|---|---|
| NetVLAD + search, per keyframe | 24 ms | 190–210 ms |
| delay from keyframe publication to loop check, mean / max | 43 ms / 156 ms | grows without bound (seconds) |
| odometry, per frame | 26 ms (28 ms when run alone) | slowed by sharing the CPU |

On the GPU the vloop-detector keeps up with the odometry, about one keyframe behind. On the CPU it only keeps up with fewer keyframes, for example with a larger `--kf-translation`. The delay is printed at the end of the run and shown in the GUI.

No C++ NetVLAD is maintained upstream, so the model is exported once from PyTorch to ONNX, as described below.

### Pose graph

[pose_graph.h](include/cslam/pgo/pose_graph.h) builds a [GTSAM](https://gtsam.org/) factor graph with only relative-pose observations:

- **Nodes:** one `Pose3` per frame, all frames and not only keyframes: the pose of cam0 in the world.
- **Odometry edges:** between consecutive frames, the relative pose from colmap-odometry. Standard deviations are 0.01 rad and 0.05 m, the same defaults as the Python version. When colmap-odometry lost tracking and kept the previous pose, the motion is unknown, so that edge is nearly free (1 rad, 10 m).
- **Loop edges:** `T_query_match` of every verified loop, between the two keyframes' frames. Standard deviations are 0.02 rad and 0.1 m, with a robust Cauchy kernel so a wrong loop does less damage. Tentative loops are not used.
- **Prior:** the first frame is fixed. It defines the world frame.

It is optimized with iSAM2, incrementally. In `colmap_slam` the pose graph runs on its own thread: it takes all the frames and loops queued since its last update and optimizes once. A new frame starts from the corrected previous pose, so after a loop the trajectory continues from the corrected position.

On CARLA frames 100–1500 (1311 frames, 177 loop edges), each trajectory is rigidly aligned to the ground truth:

| | ATE RMSE | median | max | last frame |
|---|---|---|---|---|
| odometry | 6.63 m | 6.15 m | 12.38 m | 4.40 m |
| pose graph | **2.35 m** | **1.14 m** | 7.97 m | 1.22 m |

An iSAM2 update takes 2.3 ms on average, 38 ms at most, after a loop. The standalone `cslam_pgo`, which optimizes everything at once, gives the same result (RMSE 2.34 m).

### GNSS (optional)

With `--gnss FILE`, every position in the file is read into memory at start-up. Each keyframe whose image name is in the file adds a GNSS factor to the pose graph. The file has one line per image, `image_name east north up` (ENU, metres); extra columns are ignored, the same as the Python version's format.

The graph stays in the odometry world frame. One extra variable, `T_enu_world`, the pose of that frame in ENU, links the two. Each GNSS factor constrains `T_enu_world * position of the keyframe = GNSS`, with 0.5 m per axis and a robust Huber kernel. `T_enu_world` is added once at least 5 keyframes have GNSS and they aren't all on a line (at least 2 m of spread across the main direction). Its initial value comes from a rigid alignment. GNSS positions received before that are kept, then added. Besides the usual outputs, the run writes `trajectory_optimized_enu.txt`, the optimized trajectory in ENU.

[tools/make_fake_gnss.py](tools/make_fake_gnss.py) makes a test file from the CARLA ground truth. It takes the left-camera position, converts it to ENU (east = x, north = −y, up = z, since CARLA is left-handed), and adds Gaussian noise (default 0.5 m):

```bash
python3 tools/make_fake_gnss.py ../assets/02_set_with_trajectory/trajectory.txt \
    ../assets/02_set_with_trajectory/gnss_fake.txt [--sigma 0.5] [--every 1]
```

CARLA frames 100–1500. The ENU trajectory is compared with the ground truth directly, without any alignment:

| | ATE RMSE | median | max |
|---|---|---|---|
| odometry (aligned to the ground truth) | 6.63 m | 6.15 m | 12.38 m |
| pose graph, loops (aligned) | 2.35 m | 1.14 m | 7.97 m |
| pose graph, loops + GNSS on every keyframe (1306), ENU, **not aligned** | **0.29 m** | 0.17 m | 2.14 m |
| pose graph, loops + GNSS every 20 frames (67 keyframes), ENU, not aligned | 0.71 m | 0.49 m | 3.74 m |

With GNSS the update takes 3.3 ms on average, 59 ms at most.

### Mono: scale-aware pose graph

Mono odometry has no metric scale, and the scale drifts. In colmap-odometry it shrinks steadily: on CARLA frames 100–600 the steps fall from 0.63 to below 0.001 units. So when the odometry is mono, `colmap_slam` builds the pose graph differently (`cslam_pgo --mono` does the same for a finished run):

- **Nodes:** `Similarity3`, rotation, translation and scale, instead of `Pose3`. Stereo is unchanged.
- **Odometry edges:** the relative motion with a scale ratio of 1, but the log-scale may drift by `--odom-sigma-scale` per frame (default 0.05). The translation sigma is a fraction of the step length, `--odom-rel-trans` (default 5%), because the units are arbitrary.
- **ENU transform:** a `Similarity3` too, so it carries the global scale. Its initial value comes from an alignment that includes scale (Umeyama). GNSS then corrects the scale drift along the trajectory.
- **Loops:** not used. Mono loops are never verified, because verification needs the stereo 3D points.
- **Solver:** iSAM2 uses QR factorization instead of Cholesky. The relative sigmas make the system badly conditioned (Hessian eigenvalues from about 1e-4 to 1e10), and Cholesky fails with "indeterminant linear system".

CARLA frames 100–600, mono, GNSS (0.5 m noise) on the 115 keyframes, compared in ENU with the ground truth, no alignment:

| | RMSE | median | max |
|---|---|---|---|
| mono odometry (aligned with scale) | 77.7 m | 72.4 m | 122.2 m |
| scale-aware pose graph + GNSS, ENU, not aligned | 7.5 m | **0.66 m** | 38.1 m |

The large errors are in frames 400–450, where the mono odometry lost tracking and re-initialized. It created almost no keyframes there, so almost no GNSS reached the graph. Mono needs dense GNSS: with GNSS every 20 frames, only 5 keyframes have a position, and the result is unusable. In mono the keyframes come mostly from `--kf-max-gap`, because the 1 m translation threshold is in the odometry's shrinking units.

### Mono: constant-velocity check

In mono the odometry module also checks every pose against a constant-velocity model (both rotation and translation):

- **Prediction:** from the last two output poses, `predicted = T(n-1) · (T(n-2)⁻¹ · T(n-1))`, the same relative motion again.
- **Rejection:** the colmap-odometry pose is rejected if it differs from the prediction by more than `--cv-max-rot` (default 10°) in rotation, or by more than `--cv-max-trans` (default 0.7) times the predicted step length in position. The position limit is relative because mono units are arbitrary. A lost frame (pose only kept) is also replaced.
- **Replacement:** the predicted pose is used, in the output and inside colmap-odometry (`MonoOdometry::setLastPose`), so the next frame triangulates and resects from it. Its status reads `constant velocity (...)`. It is marked `pose_updated = false`, so it gets a weak edge in the pose graph and never becomes a keyframe.
- `--no-motion-check` turns the check off. Stereo is unchanged.

The limits must stay above the real accelerations. In CARLA the yaw rate changes by up to 7° per frame when a turn starts. With a 5° or 6° limit, real turns are rejected. The prediction then goes straight while the car turns, and the rejections cascade: 239–294 of 501 poses replaced.

CARLA, mono, GNSS on the keyframes, ENU compared with the ground truth, no alignment:

| | frames 100–600: RMSE / median / max | frames 100–1500: RMSE / median / max | poses replaced (100–600 / 100–1500) |
|---|---|---|---|
| no check | 7.53 / 0.66 / 38.1 m | 4.86 / 0.69 / 38.9 m | – |
| check, 10°, 1.0 step | 1.44 / 0.57 / 11.0 m | 1.24 / 0.66 / 10.8 m | 1 / 1 |
| check, 10°, 0.7 step (default) | **1.03 / 0.55 / 5.6 m** | **1.18 / 0.65 / 12.9 m** | 10 / 11 |

Mono is chaotic: on 100–600, a single replaced pose (frame 462) is enough to change everything after it. Results are sensitive to the position limit. With 0.5 steps, the run on 100–600 goes wrong after frame 517. By then the scale has collapsed to steps of about 1e-6 units, the odometry jumps by hundreds to thousands of steps, and the pose graph diverges. The check doesn't fix the scale collapse itself.

The standalone `cslam_pgo` only sees `trajectory.txt`. It recognizes lost frames (pose equal to the previous one) but not constant-velocity poses, so it gives them normal odometry edges.

### Relocalization (`cslam_reloc`)

An independent module, not yet connected to the others: it localizes a single image in a LiDAR map built by a scanner (SHARE SLAM / Topogeos L40 format).

```bash
./build/cslam_reloc --points3D_las CLOUD.e57 --cam0_undistorted DIR [--cam1_undistorted DIR] \
    --trajectory_las trajectory.las --query_image query.jpg --calibration calibration/calibration_l40.yaml --gui
```

- **Inputs:**
  - **Point cloud:** `.las` (uncompressed, its own reader) or `.e57` (libE57Format). It is reduced to one point per 2 cm voxel (`--voxel`).
  - **Trajectory:** `trajectory.las`, one point per epoch with `gps_time` and the extra bytes `roll`, `pitch`, `yaw`, with R = Rz(yaw)·Ry(pitch)·Rx(roll).
  - **Images:** undistorted images; each camera folder also holds `*ImgTime.txt` (`index time`).
  - **Calibration:** each camera's intrinsics and its mounting on the scanner body. The mounting isn't in the scanner's files: in `calibration_l40.yaml` it is estimated from the image poses the scanner software exports (`undistort/ImgPose.txt`). It is constant to 0.1–0.2° and 2 mm.
- **Gallery:** each image's pose is the trajectory interpolated at the image time, times the camera mounting. For every image:
  - a NetVLAD descriptor;
  - SuperPoint keypoints (open-source weights), on the image resized by `--scale` (0.2: from 51 MP to 2 MP);
  - for each keypoint, the 3D point of the cloud seen there, from a depth buffer of the cloud projected into the image.
- **Query:** the `--top-k` (10) most similar gallery images by NetVLAD are tried. Each is matched with SuperPoint (ratio test 0.9), and the query is resected on the matched 3D points (PoseLib LO-RANSAC, 3 px, at least 20 inliers). The candidate with the most inliers wins.
- **Output:** `query_pose.txt`, in the world coordinates of the inputs (camera to world), and the viewer images `reloc_map.png` and `reloc_matches.png`; windows with `--gui`.
  - **Map window:** a top view of the cloud with the gallery cameras, the candidates, the chosen image, the query pose and the ground truth.
  - **Matches window:** query | chosen gallery image.
- **Testing:** `--exclude NAME` leaves a gallery image out, so that it can be used as the query. `--ground-truth NAME` prints and draws the error against that image's pose.

On `assets/L40_altezzauomo_narcisosordo/example`, with `query.jpg` (= `left_00010.jpg`, excluded from the gallery):
- **Data:** 157 gallery images and 23.5 M cloud points (39.8 M in the E57).
- **Time:** about 1–2 minutes to build the gallery; under 2 s to localize.
- **Result:** localized on `left_00011` with 33 inliers, **0.18 m and 0.58°** from the true pose.

NetVLAD ranks the true neighbours only 4th–6th here, which is why 10 candidates are tried. A scale above 0.2 does not fit a 4 GB GPU next to NetVLAD.

## Layout

```
c++/
├── Dockerfile, run_docker.sh    build environment (image: colmap-slam-cpp)
├── CMakeLists.txt
├── include/cslam/
│   ├── types.h                  Keyframe, LoopCandidate, OptimizedPoses
│   ├── channel.h                thread-safe queue between modules
│   ├── io.h                     trajectory and keyframe files
│   ├── viewer.h                 trajectory window (frames, keyframes, loops)
│   ├── odometry/odometry_module.h
│   ├── vloop/                   netvlad.h, vloop_detector.h
│   ├── pgo/pose_graph.h
│   └── reloc/                   relocalizer.h, point_cloud.h, trajectory.h, reloc_viewer.h
├── src/                         core/, odometry/, vloop/, pgo/, reloc/
├── apps/
│   ├── cli.h                    command-line options
│   ├── cslam_odometry.cpp       module 1 standalone
│   ├── cslam_vloop.cpp          module 2 standalone
│   ├── cslam_pgo.cpp            module 3 standalone
│   ├── cslam_reloc.cpp          relocalization in a LiDAR map (standalone)
│   └── colmap_slam.cpp          all modules, in parallel
├── models/                      NetVLAD export (export_netvlad.py, Dockerfile.export)
├── tools/make_fake_gnss.py      fake GNSS file from the CARLA ground truth
├── deps/                        optional local copy of the ONNX Runtime package
├── test/                        EuRoC test: run_machine_hall.sh, evo, LaTeX report
└── calibration/                 CARLA, EuRoC and other cameras; calibration_l40.yaml for relocalization
```

## Build

The image is `colmap-slam-cpp`. The ROS version will have its own image, `colmap-slam-ros`, in `ros/`. Make sure the submodule is checked out first (see the [main README](../README.md#cloning-the-repository)).

```bash
cd c++
docker build -t colmap-slam-cpp .
./run_docker.sh            # mounts the whole repository at /workspace, starts in /workspace/c++
```

The image is based on CUDA 12 + cuDNN 9 and includes ONNX Runtime with GPU support. The build downloads the ONNX Runtime GPU package (~260 MB) from NuGet, which can be slow. To build offline or faster, put a copy in `deps/Microsoft.ML.OnnxRuntime.Gpu.Linux.1.20.1.nupkg`; its checksum is verified either way. To use the GPU, the host needs an NVIDIA driver and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/). `run_docker.sh` adds `--device nvidia.com/gpu=all` when it finds `nvidia-smi`. Use `GPU_FLAGS="--gpus all" ./run_docker.sh` on older Docker versions, or `GPU_FLAGS="" ./run_docker.sh` to run without a GPU.

Inside the container:

```bash
cmake -S . -B build
cmake --build build -j
```

This builds five executables:

| Executable | What it runs |
|---|---|
| `build/colmap_odometry` | upstream colmap-odometry (from the submodule) |
| `build/cslam_odometry` | odometry standalone: writes `trajectory.txt` and `keyframes.txt` |
| `build/cslam_vloop` | vloop-detector standalone, on the keyframes of an odometry run: writes `loops.txt` (tentative only) |
| `build/cslam_pgo` | pose graph standalone, on a `colmap_slam` run: writes `trajectory_optimized.txt` |
| `build/colmap_slam` | full pipeline: odometry, vloop-detector and pose graph in parallel |

### NetVLAD model (once)

The vloop-detector needs `models/netvlad_pitts30k.onnx`, about 600 MB, which is not in git. Export it from inside `c++/models/`:

```bash
curl -L -o Pitts30K_struct.mat https://cvg-data.inf.ethz.ch/hloc/netvlad/Pitts30K_struct.mat
docker build -t colmap-slam-export -f Dockerfile.export .
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD":/models -w /models \
    colmap-slam-export python export_netvlad.py
```

The weights are the original MATLAB NetVLAD weights, as converted for [hloc](https://github.com/cvg/Hierarchical-Localization). [export_netvlad.py](models/export_netvlad.py) rebuilds hloc's PyTorch model and exports it with a dynamic input size. I checked that the ONNX output matches PyTorch (maximum difference about 1e-6).

## Run

On the CARLA dataset, frames 100 to 600:

```bash
./build/colmap_slam ../assets/02_set_with_trajectory/images \
    calibration/calibration_carla.yaml calibration/camera_rig_carla.yaml \
    --scale 0.5 --pnp poselib --features 2000 --first-frame 100 --last-frame 600 -o output --gui
```

`cslam_odometry` takes the same arguments, without the vloop-detector options. To run the vloop-detector alone on the result of an odometry run:

```bash
./build/cslam_vloop ../assets/02_set_with_trajectory/images output --scale 0.5 -o output --gui
```

Run any executable with `--help` for all options:

- **Odometry:** `--scale`, `--pnp`, `--detector`, `--features`, `--sequential`, `--single-core` and `--report` are passed to colmap-odometry. `--detector orb|sift|aliked|xfeat|superpoint` picks the local features. ORB is the default and SIFT is OpenCV's. ALIKED, XFeat and SuperPoint (open-source weights) are learned and run with ONNX Runtime on the GPU (see colmap-odometry's [c++/README.md](../third_party/colmap-odometry/c++/README.md)). Matching uses Hamming distance for ORB and L2 for the others, in the odometry and in loop verification. SIFT is much more accurate on EuRoC but about 2.4 times slower, and its keyframe descriptors take about 10 times more memory (see the EuRoC test below). `--models DIR` and `--feature-device cuda|cpu` apply to the learned features. `--geometric-check` adds a RANSAC essential-matrix check of the stereo and mono matches before triangulation (off by default: it did not improve MH_01). Their ONNX models are exported once with `third_party/colmap-odometry/c++/models/export_models.sh`.
- **Frame interval:** `--first-frame` and `--last-frame` process only that part of the sequence (0-based indices in `cam0/`, inclusive).
- **Keyframes:** `--kf-translation`, `--kf-rotation` and `--kf-max-gap` set when a new keyframe is created (defaults: 1 m, 10°, 10 frames).
- **Verification:** `--loop-inliers` (default 20), `--loop-reproj` (RANSAC threshold, default 2 px) and `--no-verify`.
- **Pose graph:** `--odom-sigma-rot`, `--odom-sigma-trans`, `--loop-sigma-rot`, `--loop-sigma-trans` and `--loop-cauchy` (0 turns the robust kernel off).
- **GNSS:** `--gnss FILE`, `--gnss-sigma` (default 0.5 m) and `--gnss-huber` (default 3).
- **Mono constant-velocity check:** `--cv-max-rot` (default 10°), `--cv-max-trans` (default 0.7 of the predicted step), `--no-motion-check`.
- **Mono pose graph:** `--odom-rel-trans` (default 0.05) and `--odom-sigma-scale` (default 0.05). `cslam_pgo` also needs `--mono` for a mono run.

To run the pose graph alone on the output of `colmap_slam`, with or without GNSS:

```bash
./build/cslam_pgo output -o output --gui [--gnss ../assets/02_set_with_trajectory/gnss_fake.txt]
```
- **vloop-detector:** `--vloop-device cuda|cpu`, `--loop-similarity` (default 0.45, see below), `--loop-exclude` (default 30), `--vloop-scale` (NetVLAD input = keyframe image × scale, default 0.5) and `--vloop-color`. For `cslam_vloop`, also pass the odometry's `--scale`, so the NetVLAD input has the same size as in `colmap_slam`.

### Loop threshold

The default `--loop-similarity 0.45` comes from the CARLA sequence, frames 100–1500, compared with the ground truth. I counted a tentative loop as true when the two keyframes are within 10 m of each other:

| Threshold | Tentative loops | True | False |
|---|---|---|---|
| 0.40 | 293 | 286 | 7 |
| 0.42 | 261 | 258 | 3 |
| **0.45** | **196** | **196** | **0** |
| 0.50 | 82 | 82 | 0 |
| 0.60 | 0 | 0 | 0 |

Even true revisits score only up to about 0.59 here, because NetVLAD was trained on real street images, not on synthetic ones. Check the threshold again on other datasets. Revisits driven in the opposite direction are never found, since the forward camera sees a different view.

The dataset folder must contain `cam0/`, and `cam1/` for stereo, with matching image names. Without `cam1/`, the odometry runs in mono mode, and the scale is arbitrary.

### GUI

With `--gui`, the **trajectory** window shows a top view (x, z):

| Mark | Meaning |
|---|---|
| small green dot | frame |
| cyan dot and segment | mono: pose from the constant-velocity model (colmap-odometry pose rejected, or tracking lost) |
| orange circle | keyframe |
| thin red line | tentative loop, between its two keyframes |
| thick yellow line | verified loop (resection with enough inliers) |
| blue line | trajectory after the pose graph, redrawn after each loop |
| magenta crosses | GNSS positions used, shown in the odometry frame once aligned |
| white dot | current position |

The header shows the counts, the odometry time per frame, and the vloop-detector's time and delay. The matches window comes from colmap-odometry. Keys: `q` / `ESC` quit, `space` pause.

### Calibration files

The calibration file gives each camera in a COLMAP camera model: `PINHOLE` with `params: [fx, fy, cx, cy]`, or `OPENCV` with `params: [fx, fy, cx, cy, k1, k2, p1, p2]` (radial-tangential distortion). The rig file gives the pose of `cam1` in the `cam0` frame, `p_cam0 = R * p_cam1 + t`, with the quaternion as `[x, y, z, w]`.

This is the inverse of the rig files in the top-level `calibration/` folder (used by the Python version), so the files in `c++/calibration/` have the sign of the translation flipped.

colmap-odometry (in the submodule, extended for this) uses the `OPENCV` model in its geometry:

- **Keypoints:** they stay at their raw, distorted positions, and the images are not resampled.
- **Triangulation:** each observation is mapped through the model to normalized coordinates and triangulated there. The reprojection check projects back with the distortion and compares, in pixels, with the raw keypoint.
- **PnP:** PoseLib gets `Camera("OPENCV", ...)`; the OpenCV solver gets the distortion coefficients.
- **Mono essential matrix:** computed on normalized coordinates.

The vloop-detector's loop verification uses the same PoseLib camera (`Keyframe::dist`).

`calibration_euroc.yaml` and `camera_rig_euroc.yaml` are for the EuRoC MAV dataset (Machine Hall, Vicon Room). They come from `mav0/cam0/sensor.yaml` and `mav0/cam1/sensor.yaml`: the intrinsics, the radial-tangential distortion, and `T_cam0_cam1 = inv(T_BS cam0) * T_BS cam1`, a 0.110 m baseline.

### Dataset layouts

The dataset folder may hold `cam0/<image>` and `cam1/<image>` (CARLA), or `cam0/data/<image>` and `cam1/data/<image>` (EuRoC/ASL: pass the `mav0/` folder). Image names must match between cam0 and cam1. For EuRoC they are nanosecond timestamps, and they are written that way to `trajectory.txt`.

```bash
./build/colmap_slam ../assets/machine_hall/MH_01_easy/MH_01_easy/mav0 \
    calibration/calibration_euroc.yaml calibration/camera_rig_euroc.yaml --pnp poselib -o output
```

### Test on EuRoC (`test/`)

`test/run_machine_hall.sh [SEQUENCE] [colmap_slam options]` (default `MH_01_easy`) runs the stereo pipeline on a Machine Hall sequence and evaluates it with [evo](https://github.com/MichaelGrupp/evo). Set `RESULTS_NAME=<name>` to write a variant to `test/results/<name>/` without touching the report, for example `RESULTS_NAME=MH_01_easy_sift test/run_machine_hall.sh MH_01_easy --detector sift`. The script:

1. **SLAM:** runs `colmap_slam` in `colmap-slam-cpp`.
2. **Conversion:** turns the ground truth and the estimates into TUM format with `test/tools/to_tum.py`. The ground truth is moved from the body/IMU frame to cam0, `T_w_cam0 = T_w_B * T_BS(cam0)`.
3. **ATE:** runs `evo_ape --align` (SE(3), no scale) on the odometry (`trajectory.txt`) and on the pose graph (`trajectory_optimized.txt`).
4. **Report:** builds the LaTeX tables from evo's result files and compiles `test/report.pdf` from `test/report.tex`.

Steps 2 to 4 run in the `colmap-slam-eval` image (`test/Dockerfile.eval`: evo 1.28.0 and a minimal TeX Live, 835 MB), built on first use. Results go to `test/results/<SEQUENCE>/`.

MH_01_easy, stereo, default options (3682 frames, 378 keyframes, 72 verified loops):

| | ATE RMSE | median | max |
|---|---|---|---|
| odometry | 2.74 m | 2.07 m | 7.61 m |
| pose graph (odometry + loops) | **0.47 m** | 0.23 m | 1.30 m |

Undistorting the keypoints before a pinhole colmap-odometry gave nearly the same result: odometry 2.62 m, pose graph 0.47 m. The odometry drift therefore isn't caused by the lens model. It is mostly rotation drift; see `test/report.pdf`.

Odometry takes 25 ms per frame; the sequence runs at 20 Hz. NetVLAD takes 26 ms per keyframe on the GPU.

**ORB vs SIFT** (`--detector`). MH_01_easy, stereo, scale 1, PoseLib, ATE RMSE:

| detector, features | odometry | pose graph | verified loops | odometry, ms per frame | keyframe data in RAM |
|---|---|---|---|---|---|
| ORB, 2000 (default) | 2.74 m | 0.47 m | 72 | 25 | 55 MB |
| ORB, 5000 | 2.49 m | 0.59 m | 75 | 82 | 120 MB |
| SIFT, 2000 | 0.22 m | **0.038 m** | 75 | 59 | 522 MB |
| SIFT, 1000 | **0.18 m** | **0.038 m** | 75 | 61 | 293 MB |

- **Accuracy:** with SIFT, the odometry error is more than 10 times lower, and the pose graph reaches the accuracy of published stereo SLAM on this sequence (a few cm).
- **Speed:** SIFT is not real time on this CPU. Extraction takes 34–40 ms per image, so 59–61 ms per frame against a 50 ms budget, and keeping fewer features does not make it faster.
- **Memory:** SIFT descriptors are 128 floats, 16 times larger than ORB's 32 bytes.

Results are in `test/results/MH_01_easy_sift*/`. `test/report.pdf` covers ORB 2000 only.

### Output

| File | Content |
|---|---|
| `trajectory.txt` | pose of every image: `image_name tx ty tz qw qx qy qz`, cam0 camera-to-world, same format as the Python version |
| `trajectory_optimized.txt` | pose of every frame after the pose graph, same format as `trajectory.txt` |
| `trajectory_optimized_enu.txt` | with `--gnss`: the same, in ENU |
| `keyframes.txt` | image name of every keyframe, one per line (the line number is the keyframe id) |
| `loops.txt` | loops: `query_id match_id query_name match_name similarity verified matches inliers tx ty tz qw qx qy qz`. The pose is `T_query_match` (`p_query = T * p_match`), and it is meaningful only when `verified` is 1 |

## Relocalization

```
D=../assets/L40_altezzauomo_narcisosordo/example
./build/cslam_reloc --points3D_las $D/2026-09-29_09-53-03_PointCloud_colorized.e57 \
    --cam0_undistorted $D/left --trajectory_las $D/trajectory.las --query_image $D/query.jpg \
    --calibration calibration/calibration_l40.yaml --gui
```
