# COLMAP-SLAM

COLMAP-SLAM combines visual odometry from [colmap-odometry](https://github.com/3DOM-FBK/colmap-odometry), GNSS pose-graph optimization and LiDAR-inertial odometry.

## Repository layout

| Folder | Content |
|---|---|
| [`python/`](python/) | Python version: runs colmap-odometry, with optional GNSS pose-graph optimization ([README](python/README.md)) |
| [`c++/`](c++/) | C++ version (work in progress): odometry, vloop-detector and pose-graph modules ([README](c++/README.md)) |
| `ros/` | ROS version (planned) |
| [`lidar/`](lidar/) | FAST-LIO LiDAR-inertial odometry on raw Livox Mid-360 data, in Docker ([README](lidar/README.md)) |
| [`third_party/colmap-odometry/`](third_party/) | colmap-odometry, as a git submodule |
| [`assets/`](assets/) | Sample CARLA dataset and GNSS file |
| [`config/`](config/), [`calibration/`](calibration/) | Odometry configs, camera calibrations and camera rigs (CARLA, EuRoC) |

## Cloning the repository

[colmap-odometry](https://github.com/3DOM-FBK/colmap-odometry) is a git submodule in `third_party/colmap-odometry`. Clone with `--recursive` to fetch it too:

```bash
git clone --recursive https://github.com/lcmrl/cslam.git
```

If you already cloned without `--recursive`, initialize the submodule with:

```bash
git submodule update --init --recursive
```

### Pinned version

The submodule is pinned to the tag **`0.2.0`** of colmap-odometry:

| Submodule | Tag | Commit | Date |
|---|---|---|---|
| colmap-odometry | [`0.2.0`](https://github.com/3DOM-FBK/colmap-odometry/releases/tag/0.2.0) | [`5a69c59`](https://github.com/3DOM-FBK/colmap-odometry/commit/5a69c59c2119d255b893a72c1a3693fab248fc29) | 2026-11-26 |

To check that you have the pinned version, run:

```bash
git submodule status
# expected: 5a69c59c2119d255b893a72c1a3693fab248fc29 third_party/colmap-odometry (0.2.0)
```

If the hash is different, or has a `+` in front of it, restore the pinned version with `git submodule update --init --recursive`.

`git submodule update` always checks out this exact commit, so later upstream changes don't affect this repository. Do **not** use `git submodule update --remote` unless you mean to move to a newer, possibly incompatible, version.

### Moving the submodule to another tag

For maintainers: to pin the submodule to another colmap-odometry tag (here `0.2.0`), run:

```bash
cd third_party/colmap-odometry
git fetch --tags
git checkout 0.2.0
cd ../..
git add third_party/colmap-odometry
git commit -m "Pin colmap-odometry to 0.2.0"
```

Check that everything still works before you push, then update the table above.

## Getting started

- **Visual odometry (Python):** see [python/README.md](python/README.md) for installation and usage.
- **LiDAR-inertial odometry:** see [lidar/README.md](lidar/README.md).

## Reference

```bibtex
@article{morelli2025deep,
  title={Deep Learning in Visual Odometry for Autonomous Driving},
  author={Morelli, Luca and Tryba{\l}a, Pawe{\l} and Razzino, Armando Vittorio and Remondino, Fabio},
  journal={The International Archives of the Photogrammetry, Remote Sensing and Spatial Information Sciences},
  volume={48},
  pages={93--99},
  year={2025},
  publisher={Copernicus GmbH}
}
```

```bibtex
@article{morelli2023colmap,
  title={COLMAP-SLAM: A framework for visual odometry},
  author={Morelli, Luca and Ioli, Francesco and Beber, Raniero and Menna, Fabio and Remondino, Fabio and Vitti, Alfonso},
  journal={The International Archives of the Photogrammetry, Remote Sensing and Spatial Information Sciences},
  volume={48},
  pages={317--324},
  year={2023},
  publisher={Copernicus Publications G{\"o}ttingen, Germany}
}
```
