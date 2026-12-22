#!/usr/bin/env bash
# Source ROS 2 and the cslam workspace (if built), then run the command.
set -e
. /opt/ros/jazzy/setup.bash
if [ -f /workspace/ros/install/setup.bash ]; then
  . /workspace/ros/install/setup.bash
fi
exec "$@"
