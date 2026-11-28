#!/usr/bin/env python3
"""Convert a raw Livox Mid-360 recording (lidar*.laz + imu*.csv) into a ROS bag for FAST-LIO.

imu*.csv : t[ns] gyro_xyz[rad/s] acc_xyz[g] flag
lidar*.laz: points in the lidar frame, gps_time = absolute per-point time [s]
Points are split into 0.1 s scans (PointCloud2, velodyne-style fields: x y z intensity time ring).
"""
import sys, glob
import numpy as np, laspy, rosbag, rospy
from sensor_msgs.msg import Imu, PointCloud2, PointField

src, out = sys.argv[1], sys.argv[2]
SCAN = 0.1  # [s] Mid-360 frame period
DT = np.dtype({'names': ['x', 'y', 'z', 'intensity', 'time', 'ring'],
               'formats': ['f4'] * 5 + ['u2'], 'offsets': [0, 4, 8, 12, 16, 20], 'itemsize': 24})
FIELDS = [PointField(n, DT.fields[n][1], PointField.FLOAT32, 1) for n in DT.names[:5]] + \
         [PointField('ring', 20, PointField.UINT16, 1)]


def write_scan(bag, t0, t, xyz, inten):
    a = np.zeros(len(t), DT)
    a['x'], a['y'], a['z'] = xyz.T
    a['intensity'], a['time'] = inten, t - t0
    msg = PointCloud2(height=1, width=len(a), fields=FIELDS, is_bigendian=False, point_step=DT.itemsize,
                      row_step=DT.itemsize * len(a), data=a.tobytes(), is_dense=True)
    msg.header.stamp, msg.header.frame_id = rospy.Time.from_sec(t0), 'livox_frame'
    bag.write('/livox/lidar', msg, msg.header.stamp)


with rosbag.Bag(out, 'w', compression='lz4') as bag:
    for f in sorted(glob.glob(f'{src}/imu*.csv')):
        for line in open(f):
            ns, *v = line.split()
            m = Imu()
            m.header.stamp, m.header.frame_id = rospy.Time(int(ns) // 10**9, int(ns) % 10**9), 'livox_frame'
            m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z = map(float, v[0:3])
            m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z = map(float, v[3:6])
            bag.write('/livox/imu', m, m.header.stamp)

    files, start, rest = sorted(glob.glob(f'{src}/lidar*.laz')), None, None
    for i, f in enumerate(files):
        las = laspy.read(f)
        t, xyz, inten = np.asarray(las.gps_time), np.c_[las.x, las.y, las.z].astype('f4'), np.asarray(las.intensity)
        ok = np.any(xyz != 0, axis=1)  # drop invalid (0,0,0) returns
        t, xyz, inten = t[ok], xyz[ok], inten[ok]
        if rest:  # points of the last, incomplete scan of the previous file
            t, xyz, inten = (np.concatenate(p) for p in zip(rest, (t, xyz, inten)))
        start = t[0] if start is None else start
        idx = ((t - start) // SCAN).astype(int)
        cuts = np.flatnonzero(np.diff(idx)) + 1
        chunks = list(zip(*(np.split(a, cuts) for a in (t, xyz, inten))))
        if i < len(files) - 1:
            *chunks, rest = chunks
        for ct, cxyz, ci in chunks:
            write_scan(bag, start + (ct[0] - start) // SCAN * SCAN, ct, cxyz, ci)
        print(f'{f}: {len(chunks)} scans', flush=True)
