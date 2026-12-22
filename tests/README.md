# Tests

Runs the Python, C++ and ROS versions of COLMAP-SLAM on EuRoC sequences,
computes the ATE against the ground truth and writes a short LaTeX report
(`results/report.pdf`): one row per dataset + local features, one column per
version and mode (odometry, SLAM), plus the aligned trajectories of each row
(evo).

```bash
python3 tests/run_tests.py                  # settings in tests/test_config.yaml
python3 tests/run_tests.py -c my_config.yaml
python3 tests/run_tests.py --force          # run again also what already has a result
python3 tests/run_tests.py --report-only    # redo ATE + report from the last run
```

Results go to `results/<dataset>_<features>/`, e.g. `results/MH_01_easy_orb/`,
`results/MH_01_easy_superpoint/`. Without `--force`, only the missing runs are
executed: a run (version + mode, e.g. `cpp_slam`) that already has a result
there is skipped (failed runs are run again). So adding a dataset or a feature
to the config runs only the new combinations; the report always covers all the
combinations in the config.

## Settings: `test_config.yaml`

| key | |
|---|---|
| `datasets` | one or more EuRoC sequences, each with `path` (sequence folder), `calibration`, `rig` (C++ / ROS), `python_rig` (Python) and optionally `python_config` (see below) |
| `implementations` | `python`, `cpp`, `ros` |
| `modes` | `odometry` (visual odometry), `slam` (odometry + loop closure + pose graph; C++ and ROS only) |
| `features` | one or more, e.g. `[orb, superpoint]`: `orb`, `superpoint`, `aliked` (all versions), `sift`, `xfeat` (C++, ROS) |
| `num_features` | features per image |
| `python.config` | base config of the Python version (default `config/config_euroc.yaml`) |
| `python.min_solver` | colmap-odometry minimal solver on/off |
| `cpp_ros.pnp` | `opencv` or `poselib` |
| `cpp_ros.ros_rate` | bag playback rate: `auto` (from the speed of the C++ odometry on the same dataset + features, so the ROS node keeps up) or a number. A ROS run that drops frames is marked `fail` |
| `output_dir` | results folder, relative to the config file (default `tests/results`) |

```yaml
datasets:
  - path: /path/to/assets/machine_hall/MH_01_easy
    calibration: ../calibration/calibration_euroc.yaml
    rig: ../calibration/camera_rig_euroc.yaml
    python_rig: calibration/python_camera_rig_euroc.yaml
```

Relative paths are from the folder of the config file. The calibration files
are used as they are (nothing is generated): `calibration` by all versions,
`rig` by C++ / ROS, `python_rig` by Python, in the two rig conventions below.
`tests/calibration/python_camera_rig_euroc.yaml` is the Python rig of EuRoC
(the inverse of `calibration/camera_rig_euroc.yaml`). If `rig` and `python_rig`
look like the same convention, the run stops. The Python config (`python.config`,
or the dataset's `python_config`) is the base: features, number of features,
`min_solver` and the frame range (all frames) come from the test settings, and
the effective copy is written to the results folder (`python_config.yaml`).
Results are not rerun when the calibration files change: use `--force`.

A dataset folder must contain `mav0/` (directly or in a subfolder, as
`MH_01_easy/MH_01_easy/mav0`) with the images, `cam*/sensor.yaml` and the
ground truth `state_groundtruth_estimate0/data.csv`. For ROS it is played as a
bag: `<name>_ros2/` if present, otherwise `<name>.bag` (ROS 1, converted once
to `<name>_ros2/` next to it, a few minutes), otherwise a bag is written from
the images into `results/bags/`.

## What a run does

1. builds the C++ code (`c++/build`) and the ROS package (incremental), only
   if a run of that version is needed;
2. for each dataset + features, writes into `results/<dataset>_<features>/`
   the settings files (the inputs are not modified):
   - `python_config.yaml`: the Python base config with the test features,
     number of features, minimal solver, all frames;
   - `ros_params.yaml`: `ros/cslam_ros/config/slam.yaml` with the test settings;
3. runs each selected version and mode that has no result yet, on all the
   frames, each in `results/<dataset>_<features>/<version>_<mode>/`
   (trajectories, `log.txt`, `status.json`):
   - Python: `python/cslam.py` with `python/.venv` (odometry only: the
     Python version has no loop closure);
   - C++ and ROS: one SLAM run gives both columns, the odometry (its
     `trajectory.txt`, identical to running the odometry alone) and SLAM (its
     `trajectory_optimized.txt`), in `cpp_slam/` / `ros_slam/`:
     - C++: `colmap_slam` in the `colmap-slam-cpp` image;
     - ROS: `slam.launch.py` on the bag in the `colmap-slam-ros` image (real
       time: the sequence duration / `ros_rate`);
4. in the `colmap-slam-eval` image (evo, LaTeX): ground truth moved to cam0,
   ATE RMSE of each trajectory (SE(3) alignment, no scale, metres),
   `trajectories.pdf` per row, the table
   (`ate_table.txt`, also printed) and `report.pdf`;
5. appends the ATE table, with date and time and the main settings, to the
   [Results](#results) section at the end of this README (not with
   `--report-only`), so the README keeps the history of the test runs.

A run that fails is marked `fail` in the table (see its `log.txt`); a column
not selected or not available is `--`. A trajectory covering less than 90% of
the sequence duration (tracking lost) is marked `†` (`*` in `ate_table.txt`):
its ATE covers only that part of the sequence, and it is never the best value.
The Python version writes only its keyframes, so its ATE is on keyframes.

The rig file has opposite conventions in the two code bases, so each gets its
own:

| config key | read by | `cam1` is | EuRoC file, `cam1.translation` |
|---|---|---|---|
| `rig` | C++, ROS | pose of cam1 in the cam0 frame: p_cam0 = R p_cam1 + t | `calibration/camera_rig_euroc.yaml`, `[0.110, ...]` |
| `python_rig` | Python (colmap-odometry, pycolmap `cams_from_world`) | cam1_from_cam0, the inverse: p_cam1 = R p_cam0 + t | `tests/calibration/python_camera_rig_euroc.yaml`, `[-0.110, ...]` |

With the C++ rig the Python stereo triangulation fails (cam1 on the wrong
side) and the Python odometry reinitializes at every frame.

## Requirements

- `python3` with PyYAML on the host;
- Python version: `python/.venv` (see `python/README.md`);
- C++ / ROS: the Docker images `colmap-slam-cpp` (`c++/`) and
  `colmap-slam-ros` (`ros/build_docker.sh`), the NetVLAD model for SLAM
  (`c++/models/`) and, for learned features, the ONNX models of
  colmap-odometry (`third_party/colmap-odometry/c++/models/`);
- `colmap-slam-eval` (`c++/test/Dockerfile.eval`) is built automatically.

## Results

ATE RMSE [m] of each test run, appended by `run_tests.py` (– = not run / not available, fail = run failed, † = trajectory covering < 90% of the sequence).

### 2026-12-01 18:09

Config `tests/test_config.yaml`. Features: aliked, 2000 per image. Python: min_solver True. C++ / ROS: PnP poselib, ROS bag rate auto.

| Dataset | Features | Python odometry | Python SLAM | C++ odometry | C++ SLAM | ROS odometry | ROS SLAM |
|---|---|---|---|---|---|---|---|
| MH_01_easy | aliked | 0.792 | – | 1.009 | 0.061 | 1.009 | 0.061 |

### 2026-12-01 22:50

Config `tests/test_config.yaml`. Features: aliked, sift, orb, superpoint, xfeat, 2000 per image. Python: min_solver True. C++ / ROS: PnP poselib, ROS bag rate auto.

| Dataset | Features | Python odometry | Python SLAM | C++ odometry | C++ SLAM | ROS odometry | ROS SLAM |
|---|---|---|---|---|---|---|---|
| MH_01_easy | aliked | 0.792 | – | 1.009 | 0.061 | 1.009 | 0.061 |
| MH_01_easy | sift | – | – | 0.218 | 0.038 | 0.218 | 0.038 |
| MH_01_easy | orb | 3.127 | – | 2.744 | 0.474 | 2.744 | 0.474 |
| MH_01_easy | superpoint | 2.958 | – | 1.868 | 0.272 | 1.868 | 0.272 |
| MH_01_easy | xfeat | – | – | 3.078 | 0.308 | 3.078 | 0.308 |
