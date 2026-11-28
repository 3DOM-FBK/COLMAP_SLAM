#!/usr/bin/env python3
"""Save FAST-LIO /Odometry as a TUM trajectory (t x y z qx qy qz qw). Exits after IDLE s without new poses."""
import sys, time, rospy
from nav_msgs.msg import Odometry

IDLE = 15
rospy.init_node('save_traj')
f, last = open(sys.argv[1], 'w'), None


def cb(m):
    global last
    last = time.time()
    p, q = m.pose.pose.position, m.pose.pose.orientation
    f.write(f'{m.header.stamp.to_sec():.6f} {p.x:.6f} {p.y:.6f} {p.z:.6f} {q.x:.8f} {q.y:.8f} {q.z:.8f} {q.w:.8f}\n')


rospy.Subscriber('/Odometry', Odometry, cb, queue_size=100000)
while not rospy.is_shutdown() and (last is None or time.time() - last < IDLE):
    time.sleep(1)
f.close()
