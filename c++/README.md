# COLMAP-SLAM: C++ version

> Work in progress: the odometry and vloop-detector modules are implemented, the pose-graph module is not yet.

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
| **vloop-detector** | keyframes | tentative loops (pairs of similar keyframes) | done (no geometric verification yet) |
| **pose-graph** | keyframes, loops | optimized keyframe poses | to do |

The data types are in [include/cslam/types.h](include/cslam/types.h): `Keyframe`, `LoopCandidate` and `OptimizedPoses`.

- **In one process** (`colmap_slam`), modules are connected by a thread-safe `Channel<T>` ([include/cslam/channel.h](include/cslam/channel.h)).
- **Standalone**, each module has its own executable and exchanges files with the others ([include/cslam/io.h](include/cslam/io.h)). `cslam_odometry` writes `trajectory.txt` and `keyframes.txt`, and `cslam_vloop` reads them back.

Modules don't know about threads or about each other. They report results through callbacks or return values, and the executable decides where the results go: a channel or files.

### Odometry module and colmap-odometry

The odometry module uses colmap-odometry from the submodule, [third_party/colmap-odometry/c++](../third_party/colmap-odometry/c++), and doesn't copy any of it.

colmap-odometry's C++ version is a single file, `src/orb_matching.cpp`, with its own `main()`. [odometry_module.cpp](src/odometry/odometry_module.cpp) compiles that file unchanged, inside the namespace `cslam::colmap_odometry` and with `main()` renamed, and uses its classes (`StereoOdometry`, `MonoOdometry`, `loadFrame`, ...). On top of that, the module selects the keyframes and publishes them.

This works with tag `0.2.0`, but it depends on colmap-odometry's internal function names. If colmap-odometry moves its odometry into a library with a header, the module should use that instead.

### vloop-detector

[vloop_detector.h](include/cslam/vloop/vloop_detector.h) receives each keyframe and works in three steps:

1. **Descriptor:** it computes a [NetVLAD](https://github.com/Relja/netvlad) global descriptor: VGG16 + NetVLAD + PCA whitening, 4096 values, with the Pitts30k weights. The descriptor is computed from the grayscale keyframe image in memory, or from the colour image on disk with `--vloop-color`.
2. **Memory:** it keeps only the descriptor (16 KB per keyframe). The keyframe itself is released as soon as the descriptor is computed.
3. **Search:** it compares the new descriptor with every older keyframe except the last 30 (cosine similarity). If the best similarity is at least `--loop-similarity`, it reports a *tentative* loop, `LoopCandidate::verified = false`. Geometric verification is not implemented yet.

NetVLAD runs on the GPU through [ONNX Runtime](https://onnxruntime.ai/) (CUDA). Its input is the keyframe image downsampled by `--vloop-scale` (default 0.5). For example, with odometry `--scale 0.5` the 1920×1080 images become 960×540 keyframes and a 480×270 NetVLAD input. If there is no GPU, or no NVIDIA driver in the container, it prints the reason and runs on the CPU. `--vloop-device cpu` forces the CPU.

In `colmap_slam` the vloop-detector runs on its own thread, so the odometry never waits for it. Frames 100–600 of the CARLA dataset (RTX 3050 Laptop, a keyframe on almost every frame):

| | GPU (CUDA) | CPU fallback |
|---|---|---|
| NetVLAD + search, per keyframe | 24 ms | 190–210 ms |
| delay from keyframe publication to loop check, mean / max | 43 ms / 156 ms | grows without bound (seconds) |
| odometry, per frame | 26 ms (28 ms when run alone) | slowed by sharing the CPU |

On the GPU the vloop-detector keeps up with the odometry, about one keyframe behind. On the CPU it only keeps up with fewer keyframes, for example with a larger `--kf-translation`. The delay is printed at the end of the run and shown in the GUI.

No C++ NetVLAD is maintained upstream, so the model is exported once from PyTorch to ONNX, as described below.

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
│   └── vloop/                   netvlad.h, vloop_detector.h
├── src/                         core/, odometry/, vloop/
├── apps/
│   ├── cli.h                    command-line options
│   ├── cslam_odometry.cpp       module 1 standalone
│   ├── cslam_vloop.cpp          module 2 standalone
│   └── colmap_slam.cpp          all modules, in parallel
├── models/                      NetVLAD export (export_netvlad.py, Dockerfile.export)
└── calibration/                 CARLA, in the C++ colmap-odometry format
```

The pose-graph module will follow the same pattern: `include/cslam/pgo/`, `src/pgo/` and `apps/cslam_pgo.cpp`.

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

This builds four executables:

| Executable | What it runs |
|---|---|
| `build/colmap_odometry` | upstream colmap-odometry, built unchanged from the submodule |
| `build/cslam_odometry` | odometry standalone: writes `trajectory.txt` and `keyframes.txt` |
| `build/cslam_vloop` | vloop-detector standalone, on the keyframes of an odometry run: writes `loops.txt` |
| `build/colmap_slam` | full pipeline: odometry and vloop-detector in parallel |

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

- **Odometry:** `--scale`, `--pnp`, `--features`, `--sequential`, `--single-core` and `--report` are passed to colmap-odometry.
- **Frame interval:** `--first-frame` and `--last-frame` process only that part of the sequence (0-based indices in `cam0/`, inclusive).
- **Keyframes:** `--kf-translation`, `--kf-rotation` and `--kf-max-gap` set when a new keyframe is created (defaults: 1 m, 10°, 10 frames).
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
| orange circle | keyframe |
| red line | tentative loop, between its two keyframes |
| white dot | current position |

The header shows the counts, the odometry time per frame, and the vloop-detector's time and delay. The matches window comes from colmap-odometry. Keys: `q` / `ESC` quit, `space` pause.

### Calibration files

The calibration file gives `PINHOLE` intrinsics `[fx, fy, cx, cy]` per camera. The rig file gives the pose of `cam1` in the `cam0` frame, `p_cam0 = R * p_cam1 + t`, with the quaternion as `[x, y, z, w]`.

This is the inverse of the rig files in the top-level `calibration/` folder (used by the Python version), so the files in `c++/calibration/` have the sign of the translation flipped.

### Output

| File | Content |
|---|---|
| `trajectory.txt` | pose of every image: `image_name tx ty tz qw qx qy qz`, cam0 camera-to-world, same format as the Python version |
| `keyframes.txt` | image name of every keyframe, one per line (the line number is the keyframe id) |
| `loops.txt` | tentative loops: `query_id match_id query_name match_name similarity` |
