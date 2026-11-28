#!/usr/bin/env python3
"""Convert the FAST-LIO map (binary PCD, x y z intensity ...) into a binary PLY with x y z intensity.
Usage: pcd_to_ply.py scans.pcd map.ply
"""
import sys
import numpy as np

src, dst = sys.argv[1], sys.argv[2]
with open(src, 'rb') as f:
    hdr = {}
    while True:
        k, *v = f.readline().decode().split()
        hdr[k] = v
        if k == 'DATA':
            break
    assert hdr['DATA'] == ['binary'], 'only binary PCD supported'
    dtype = np.dtype([(n, 'f4') for n in hdr['FIELDS']])  # FAST-LIO writes float32 fields only
    pts = np.fromfile(f, dtype, int(hdr['POINTS'][0]))

out = np.empty(len(pts), [('x', 'f4'), ('y', 'f4'), ('z', 'f4'), ('intensity', 'f4')])
for n in out.dtype.names:
    out[n] = pts[n]
with open(dst, 'wb') as f:
    f.write(f'ply\nformat binary_little_endian 1.0\nelement vertex {len(out)}\n'
            'property float x\nproperty float y\nproperty float z\nproperty float intensity\nend_header\n'.encode())
    out.tofile(f)
print(f'{dst}: {len(out)} points')
