# COLMAP-SLAM

![COLMAP-SLAM](video.gif)

COLMAP-SLAM is a visual SLAM built on [colmap-odometry](https://github.com/3DOM-FBK/colmap-odometry). It is made of three modules that run in parallel:

- **Odometry:** stereo or mono visual odometry from colmap-odometry. The local features are ORB, SIFT, ALIKED, XFeat or SuperPoint.
- **Loop detection:** NetVLAD retrieval on the GPU, with geometric verification of each loop.
- **Pose graph:** GTSAM optimization with odometry, loops and, optionally, GNSS.

## Repository layout

| Folder | Content |
|---|---|
| [`c++/`](c++/) | C++ version: the three modules, a GUI and EuRoC tests ([README](c++/README.md)) |
| [`python/`](python/) | Python version: colmap-odometry with optional GNSS pose-graph optimization ([README](python/README.md)) |
| `ros/` | ROS version (planned) |
| [`third_party/colmap-odometry/`](third_party/) | colmap-odometry, as a git submodule |
| [`assets/`](assets/) | Sample datasets |
| [`config/`](config/), [`calibration/`](calibration/) | Configurations and camera calibrations for the Python version |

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

The submodule is pinned to the tag **`0.2.1`** of colmap-odometry:

| Submodule | Tag | Commit | Date |
|---|---|---|---|
| colmap-odometry | [`0.2.1`](https://github.com/3DOM-FBK/colmap-odometry/releases/tag/0.2.1) | [`bbc664f`](https://github.com/3DOM-FBK/colmap-odometry/commit/bbc664f6e14fbd567e40ba891914cced7282e29e) | 2026-11-30 |

To check that you have the pinned version, run:

```bash
git submodule status
# expected: bbc664f6e14fbd567e40ba891914cced7282e29e third_party/colmap-odometry (0.2.1)
```

If the hash is different, or has a `+` in front of it, restore the pinned version with `git submodule update --init --recursive`. Do **not** use `git submodule update --remote` unless you mean to move to a newer, possibly incompatible, version.

### Moving the submodule to another tag

For maintainers: to pin the submodule to another colmap-odometry tag (here `0.2.1`), run:

```bash
cd third_party/colmap-odometry
git fetch --tags
git checkout 0.2.1
cd ../..
git add third_party/colmap-odometry
git commit -m "Pin colmap-odometry to 0.2.1"
```

Check that everything still works before you push, then update the table above.

## Getting started

- **C++ (Docker):** see [c++/README.md](c++/README.md) for building, running and testing.
- **Python:** see [python/README.md](python/README.md) for installation and usage.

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
