"""COLMAP-SLAM (stereo or mono) on live images or a bag, with rviz2: visual
odometry, loop detection and pose-graph optimization (loop_closure:=false:
odometry only, as odometry.launch.py).

    # EuRoC stereo (default calibration) on a bag:
    ros2 launch cslam_ros slam.launch.py bag:=/data/MH_01_easy.bag
    # mono, own calibration, live camera topic:
    ros2 launch cslam_ros slam.launch.py mode:=mono \
        calibration_file:=/workspace/calibration/calibration_carla.yaml image0:=/camera/image_raw
    # stereo, own calibration and rig:
    ros2 launch cslam_ros slam.launch.py \
        calibration_file:=/path/calibration.yaml rig_file:=/path/camera_rig.yaml \
        image0:=/left/image_raw image1:=/right/image_raw bag:=/data/my_bag

The calibration and rig files have the format of the C++ version (calibration/*.yaml).
Module options: params_file (default config/slam.yaml).
"""
import os
import sys

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from launch_utils import bag_play_actions, rviz_config_with_images  # noqa: E402

SHARE = get_package_share_directory('cslam_ros')
CALIBRATION_DIR = '/workspace/calibration'  # repository's calibration/ in the container


def is_true(value):
    return value.lower() in ('1', 'true', 'yes')


def launch_setup(context):
    arg = {name: LaunchConfiguration(name).perform(context) for name in (
        'mode', 'calibration_file', 'rig_file', 'params_file', 'image0', 'image1', 'bag', 'rate',
        'loop', 'bag_delay', 'rviz', 'output_dir', 'loop_closure', 'shutdown_at_end')}
    if arg['mode'] not in ('stereo', 'mono'):
        raise RuntimeError(f"mode must be stereo or mono, not {arg['mode']}")
    stereo = arg['mode'] == 'stereo'
    for key in ('calibration_file', 'rig_file') if stereo else ('calibration_file',):
        if not os.path.isfile(arg[key]):
            raise RuntimeError(f'{key}: {arg[key]} not found')

    parameters = [arg['params_file'], {
        'calibration_file': arg['calibration_file'],
        'rig_file': arg['rig_file'] if stereo else '',  # empty = mono
        'loop_closure': is_true(arg['loop_closure']),
    }]
    if arg['output_dir']:
        parameters.append({'output_dir': arg['output_dir']})

    actions = [
        # sigterm_timeout: time to finish the queued keyframes and write the
        # output files after Ctrl-C, before being killed.
        Node(package='cslam_ros', executable='slam_node', name='cslam',
             output='screen', emulate_tty=True, parameters=parameters, sigterm_timeout='60',
             remappings=[('image0', arg['image0']), ('image1', arg['image1'])]),
        # The odometry world (odom) is the first cam0 frame, optical convention
        # (z forward, y down). map is the same origin with ROS axes (x forward,
        # z up), for a natural view in rviz2.
        Node(package='tf2_ros', executable='static_transform_publisher', name='map_to_odom',
             arguments=['--roll', '-1.5707963', '--pitch', '0', '--yaw', '-1.5707963',
                        '--frame-id', 'map', '--child-frame-id', 'odom']),
    ]
    if is_true(arg['rviz']):
        rviz_file = rviz_config_with_images('slam.rviz', [arg['image0']])
        actions.append(Node(package='rviz2', executable='rviz2', arguments=['-d', rviz_file],
                            output='screen'))
    if arg['bag']:
        # Delay: the node must be subscribed before the first images are played.
        actions += bag_play_actions(arg['bag'], arg['rate'], is_true(arg['loop']),
                                    extra_args=['--delay', arg['bag_delay']],
                                    shutdown_at_end=is_true(arg['shutdown_at_end']))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('mode', default_value='stereo', description='stereo | mono'),
        DeclareLaunchArgument('calibration_file',
                              default_value=os.path.join(CALIBRATION_DIR, 'calibration_euroc.yaml'),
                              description='camera intrinsics (cam0, and cam1 for stereo)'),
        DeclareLaunchArgument('rig_file',
                              default_value=os.path.join(CALIBRATION_DIR, 'camera_rig_euroc.yaml'),
                              description='pose of cam1 in the cam0 frame (stereo only)'),
        DeclareLaunchArgument('params_file', default_value=os.path.join(SHARE, 'config', 'slam.yaml'),
                              description='node parameters (module options)'),
        DeclareLaunchArgument('loop_closure', default_value='true',
                              description='loop detection + pose graph (false: odometry only)'),
        DeclareLaunchArgument('image0', default_value='/cam0/image_raw', description='cam0 (left) images'),
        DeclareLaunchArgument('image1', default_value='/cam1/image_raw',
                              description='cam1 (right) images, stereo only'),
        DeclareLaunchArgument('bag', default_value='',
                              description='bag to play (ROS 2, or ROS 1 .bag: converted once); '
                                          'empty = live topics'),
        DeclareLaunchArgument('rate', default_value='1.0', description='bag playback rate'),
        DeclareLaunchArgument('loop', default_value='false', description='replay the bag when it ends'),
        DeclareLaunchArgument('bag_delay', default_value='3.0',
                              description='seconds before the bag starts (node start-up)'),
        DeclareLaunchArgument('shutdown_at_end', default_value='false',
                              description='stop everything when the bag ends (tests)'),
        DeclareLaunchArgument('rviz', default_value='true', description='start rviz2'),
        DeclareLaunchArgument('output_dir', default_value='',
                              description='if set: trajectory files, keyframes.txt, loops.txt written here'),
        OpaqueFunction(function=launch_setup),
    ])
