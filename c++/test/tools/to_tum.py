"""Convert trajectories to the TUM format (timestamp tx ty tz qx qy qz qw) for evo.

  python to_tum.py cslam  trajectory.txt  out.tum
      cslam trajectory (image_name tx ty tz qw qx qy qz, pose of cam0). EuRoC
      image names are timestamps in ns: 1403636579763555584.png.

  python to_tum.py euroc-gt  mav0/  out.tum [--cam cam0]
      EuRoC ground truth (mav0/state_groundtruth_estimate0/data.csv, pose of
      the body/IMU frame B in the world) moved to the camera:
      T_world_cam = T_world_B * T_B_cam, with T_B_cam = T_BS of
      mav0/<cam>/sensor.yaml. So it is directly comparable with cslam.
"""
import argparse
import os
import re

import numpy as np
from scipy.spatial.transform import Rotation


def write_tum(path, stamps, T):
    with open(path, "w") as f:
        f.write("# timestamp tx ty tz qx qy qz qw\n")
        for s, M in zip(stamps, T):
            qx, qy, qz, qw = Rotation.from_matrix(M[:3, :3]).as_quat()
            t = M[:3, 3]
            f.write(f"{s:.9f} {t[0]:.9f} {t[1]:.9f} {t[2]:.9f} {qx:.9f} {qy:.9f} {qz:.9f} {qw:.9f}\n")


def pose(t, q_xyzw):
    M = np.eye(4)
    M[:3, :3] = Rotation.from_quat(q_xyzw).as_matrix()
    M[:3, 3] = t
    return M


def cslam(src, dst):
    stamps, T = [], []
    for line in open(src):
        if line.startswith("#") or not line.strip():
            continue
        f = line.split()
        stamp = int(os.path.splitext(f[0])[0]) * 1e-9
        tx, ty, tz, qw, qx, qy, qz = map(float, f[1:8])
        stamps.append(stamp)
        T.append(pose([tx, ty, tz], [qx, qy, qz, qw]))
    write_tum(dst, stamps, T)
    return len(stamps)


def read_T_BS(sensor_yaml):
    text = open(sensor_yaml).read()
    block = re.search(r"T_BS:.*?data:\s*\[(.*?)\]", text, re.S).group(1)
    return np.array([float(v) for v in block.replace("\n", " ").split(",")]).reshape(4, 4)


def euroc_gt(mav0, dst, cam):
    T_B_cam = read_T_BS(os.path.join(mav0, cam, "sensor.yaml"))
    stamps, T = [], []
    for line in open(os.path.join(mav0, "state_groundtruth_estimate0", "data.csv")):
        if line.startswith("#") or not line.strip():
            continue
        v = line.split(",")
        stamps.append(int(v[0]) * 1e-9)
        px, py, pz, qw, qx, qy, qz = map(float, v[1:8])
        T.append(pose([px, py, pz], [qx, qy, qz, qw]) @ T_B_cam)
    write_tum(dst, stamps, T)
    return len(stamps)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["cslam", "euroc-gt"])
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("--cam", default="cam0")
    a = p.parse_args()
    n = cslam(a.src, a.dst) if a.kind == "cslam" else euroc_gt(a.src, a.dst, a.cam)
    print(f"{a.dst}: {n} poses")
