"""COLMAP-SLAM visual odometry only: slam.launch.py with loop_closure:=false.
Takes the same arguments as slam.launch.py, e.g.

    ros2 launch cslam_ros odometry.launch.py bag:=/data/MH_01_easy.bag
    ros2 launch cslam_ros odometry.launch.py mode:=mono bag:=/data/MH_01_easy.bag
"""
import os

from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource


def generate_launch_description():
    # The other arguments given on the command line reach slam.launch.py too.
    return LaunchDescription([
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(os.path.dirname(os.path.abspath(__file__)), 'slam.launch.py')),
            launch_arguments={'loop_closure': 'false'}.items()),
    ])
