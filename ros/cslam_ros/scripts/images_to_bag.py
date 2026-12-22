#!/usr/bin/env python3
"""Write folders of images (e.g. an EuRoC sequence) to a ROS 2 bag, to test
the ROS nodes without a recorded bag.

    ros2 run cslam_ros images_to_bag.py /data/MH_01_easy/mav0/images/cam0 \
        --right /data/MH_01_easy/mav0/images/cam1 -o /data/MH_01_easy_bag

Images are sorted by name. When the file names are integers (EuRoC: the
timestamp in ns) they are the message stamps, otherwise the stamps are
synthetic, at --fps. Left and right images with the same name get the same stamp.
"""
import argparse
import os
import sys

import cv2
import numpy as np
import rosbag2_py
from builtin_interfaces.msg import Time
from rclpy.serialization import serialize_message
from sensor_msgs.msg import Image

EXTENSIONS = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.pgm')


def list_images(folder):
    names = sorted(n for n in os.listdir(folder) if n.lower().endswith(EXTENSIONS))
    if not names:
        sys.exit(f'No images in {folder}')
    return names


def to_msg(path, stamp_ns, frame_id):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise RuntimeError(f'Cannot read {path}')
    channels = 1 if img.ndim == 2 else img.shape[2]
    encoding = {(np.uint8, 1): 'mono8', (np.uint8, 3): 'bgr8', (np.uint8, 4): 'bgra8',
                (np.uint16, 1): 'mono16'}.get((img.dtype.type, channels))
    if encoding is None:
        raise RuntimeError(f'Unsupported image type {img.dtype} x{channels}: {path}')
    msg = Image()
    msg.header.stamp = Time(sec=stamp_ns // 10**9, nanosec=stamp_ns % 10**9)
    msg.header.frame_id = frame_id
    msg.height, msg.width = img.shape[:2]
    msg.encoding = encoding
    msg.is_bigendian = 0
    msg.step = img.strides[0]
    msg.data = img.tobytes()
    return msg


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('left', help='folder of the (left) camera images')
    p.add_argument('--right', help='folder of the right camera images (stereo)')
    p.add_argument('-o', '--output', required=True, help='output bag folder (must not exist)')
    p.add_argument('--left-topic', default='/cam0/image_raw')
    p.add_argument('--right-topic', default='/cam1/image_raw')
    p.add_argument('--fps', type=float, default=20.0, help='rate when the names are not timestamps')
    p.add_argument('--storage', default='mcap', choices=['mcap', 'sqlite3'])
    args = p.parse_args()

    cameras = [(args.left, args.left_topic, 'cam0')]
    if args.right:
        cameras.append((args.right, args.right_topic, 'cam1'))

    names = {folder: list_images(folder) for folder, _, _ in cameras}
    all_names = sorted(set().union(*names.values()))
    stems = [os.path.splitext(n)[0] for n in all_names]
    if all(s.isdigit() for s in stems):
        stamps = {n: int(s) for n, s in zip(all_names, stems)}
    else:
        stamps = {n: int(i * 1e9 / args.fps) for i, n in enumerate(all_names)}

    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=args.output, storage_id=args.storage),
                rosbag2_py.ConverterOptions('cdr', 'cdr'))
    for i, (_, topic, _) in enumerate(cameras):
        writer.create_topic(rosbag2_py.TopicMetadata(
            id=i, name=topic, type='sensor_msgs/msg/Image', serialization_format='cdr'))

    count = 0
    for name in all_names:
        for folder, topic, frame_id in cameras:
            path = os.path.join(folder, name)
            if not os.path.exists(path):
                continue
            stamp = stamps[name]
            writer.write(topic, serialize_message(to_msg(path, stamp, frame_id)), stamp)
            count += 1
        if count and count % 500 == 0:
            print(f'{count} images written', flush=True)
    del writer  # closes the bag
    print(f'{count} images written to {args.output}')


if __name__ == '__main__':
    main()
