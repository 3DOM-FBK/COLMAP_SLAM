"""Helpers shared by the cslam_ros launch files."""
import os
import tempfile

import yaml
from ament_index_python.packages import get_package_share_directory
from launch.actions import EmitEvent, ExecuteProcess, LogInfo, RegisterEventHandler, TimerAction
from launch.events import Shutdown
from launch.event_handlers import OnProcessExit


def image_display(topic):
    """rviz2 Image display of `topic`."""
    return {
        'Class': 'rviz_default_plugins/Image',
        'Enabled': True,
        'Name': topic,
        'Normalize Range': True,
        'Median window': 5,
        'Min Value': 0,
        'Max Value': 1,
        'Topic': {
            'Value': topic,
            'Depth': 5,
            'History Policy': 'Keep Last',
            # Best effort is compatible with both reliable and best-effort publishers.
            'Reliability Policy': 'Best Effort',
            'Durability Policy': 'Volatile',
        },
        'Value': True,
    }


def rviz_config_with_images(rviz_file, image_topics):
    """Copy of the package's rviz/<rviz_file> with one Image display per topic
    added; returns the path of the copy."""
    base = os.path.join(get_package_share_directory('cslam_ros'), 'rviz', rviz_file)
    with open(base) as f:
        config = yaml.safe_load(f)
    config['Visualization Manager']['Displays'] += [image_display(t) for t in image_topics]
    path = os.path.join(tempfile.mkdtemp(prefix='cslam_rviz_'), rviz_file)
    with open(path, 'w') as f:
        yaml.safe_dump(config, f, sort_keys=False)
    return path


def bag_play_actions(bag, rate='1.0', loop=False, extra_args=(), shutdown_at_end=False):
    """Actions that play `bag`. A ROS 1 bag (file.bag) is first converted once
    to a ROS 2 bag in file_ros2/ next to it (ros2 bag play cannot read it).
    shutdown_at_end: stop the whole launch 3 s after the bag ends (for tests;
    the nodes then write their output files)."""
    convert = None
    if bag.endswith('.bag') and os.path.isfile(bag):
        ros2_bag = bag[:-len('.bag')] + '_ros2'
        if os.path.exists(ros2_bag) and not os.path.isfile(os.path.join(ros2_bag, 'metadata.yaml')):
            return [LogInfo(msg=f'{ros2_bag} exists but is not a ROS 2 bag (interrupted conversion?): '
                                'delete it to convert the bag again.')]
        if not os.path.exists(ros2_bag):
            convert = ExecuteProcess(
                cmd=['rosbags-convert', '--src', bag, '--dst', ros2_bag, '--dst-storage', 'mcap'],
                output='screen')
        bag = ros2_bag

    cmd = ['ros2', 'bag', 'play', bag, '--rate', rate, *extra_args]
    if loop:
        cmd.append('--loop')
    play = ExecuteProcess(cmd=cmd, output='screen')
    if shutdown_at_end and not loop:
        play_and_stop = [play, RegisterEventHandler(OnProcessExit(
            target_action=play,
            on_exit=[TimerAction(period=3.0, actions=[
                EmitEvent(event=Shutdown(reason='bag finished'))])]))]
    else:
        play_and_stop = [play]
    if convert is None:
        return play_and_stop
    return [
        LogInfo(msg=f'Converting the ROS 1 bag to ROS 2 in {bag} (only the first time)...'),
        convert,
        RegisterEventHandler(OnProcessExit(
            target_action=convert,
            on_exit=lambda event, _: play_and_stop if event.returncode == 0 else
            [LogInfo(msg='Bag conversion failed (see the errors above).')])),
    ]
