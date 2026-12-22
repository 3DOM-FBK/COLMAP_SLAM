"""Play a ROS 2 bag and show its image topics in rviz2.

    ros2 launch cslam_ros view_bag.launch.py bag:=/data/MH_01_easy
    ros2 launch cslam_ros view_bag.launch.py bag:=/data/my_bag \
        image_topics:="/cam0/image_raw /cam1/image_raw" rate:=0.5 loop:=true

Arguments:
    bag           bag folder (or file) to play; empty = only rviz2 (e.g. for a live camera).
                  A ROS 1 bag (file.bag) is converted once to a ROS 2 bag in file_ros2/ and that is played.
    image_topics  space-separated image topics, one rviz2 Image display each
    rate          playback rate
    loop          replay the bag when it ends
"""
import os
import sys

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from launch_utils import bag_play_actions, rviz_config_with_images  # noqa: E402


def launch_setup(context):
    bag = LaunchConfiguration('bag').perform(context)
    topics = LaunchConfiguration('image_topics').perform(context).split()
    rate = LaunchConfiguration('rate').perform(context)
    loop = LaunchConfiguration('loop').perform(context).lower() in ('1', 'true', 'yes')

    rviz_file = rviz_config_with_images('images.rviz', topics)
    actions = [Node(package='rviz2', executable='rviz2', arguments=['-d', rviz_file],
                    output='screen')]
    if bag:
        actions += bag_play_actions(bag, rate, loop)
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('bag', default_value='', description='bag to play (empty: rviz2 only)'),
        DeclareLaunchArgument('image_topics', default_value='/cam0/image_raw /cam1/image_raw',
                              description='space-separated image topics to show'),
        DeclareLaunchArgument('rate', default_value='1.0', description='playback rate'),
        DeclareLaunchArgument('loop', default_value='false', description='replay the bag when it ends'),
        OpaqueFunction(function=launch_setup),
    ])
