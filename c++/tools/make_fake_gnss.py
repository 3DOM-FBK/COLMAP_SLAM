"""Make a fake GNSS file (ENU positions + noise) from a CARLA ground-truth trajectory.

Input: trajectory.txt of the CARLA datasets, lines
    index,xL,yL,zL,xR,yR,zR,pitch,yaw,roll
(header "#,xL,..."), where (xL, yL, zL) is the left camera (cam0) in the CARLA
world: x forward, y right, z up (left-handed).

Output: one line per frame, as read by colmap_slam --gnss:
    image_name east north up
ENU is right-handed: east = x, north = -y, up = z. Gaussian noise is added to
each axis.

Usage:
    python3 make_fake_gnss.py trajectory.txt gnss_fake.txt [--sigma 0.5] [--every 1] [--seed 0]
"""

import argparse
import random


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("trajectory", help="CARLA ground truth (trajectory.txt)")
    parser.add_argument("output", help="GNSS file to write")
    parser.add_argument("--sigma", type=float, default=0.5, help="noise std per axis, m (default 0.5)")
    parser.add_argument("--every", type=int, default=1, help="keep one frame every N (default 1)")
    parser.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    parser.add_argument("--ext", default=".jpg", help="image extension (default .jpg)")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    count = 0
    with open(args.trajectory) as src, open(args.output, "w") as dst:
        dst.write(f"# Fake GNSS from {args.trajectory}: left camera, ENU (east = x, north = -y, "
                  f"up = z of CARLA), noise sigma {args.sigma} m, seed {args.seed}\n")
        dst.write("# image_name east north up\n")
        for line in src:
            if line.startswith("#") or not line.strip():
                continue
            values = line.strip().split(",")
            index = int(values[0])
            if index % args.every:
                continue
            x, y, z = (float(v) for v in values[1:4])
            east = x + rng.gauss(0.0, args.sigma)
            north = -y + rng.gauss(0.0, args.sigma)
            up = z + rng.gauss(0.0, args.sigma)
            dst.write(f"{index:04d}{args.ext} {east:.3f} {north:.3f} {up:.3f}\n")
            count += 1
    print(f"Wrote {count} GNSS positions to {args.output}")


if __name__ == "__main__":
    main()
