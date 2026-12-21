#!/usr/bin/env python3
#
# Copyright 2025 ROBOTIS CO., LTD.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Author: Dongyun Kim

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from shared.recording_contract import INFERENCE_RECORDING, MANUAL_RECORDING


def _env_int(name, default):
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return int(default)


def generate_launch_description():
    pkg_dir = get_package_share_directory('orchestrator')
    rosbridge_port = _env_int('CYCLO_ROSBRIDGE_PORT', '7090')
    web_video_server_port = _env_int('CYCLO_WEB_VIDEO_SERVER_PORT', '7085')

    # Include orchestrator.launch.py
    orchestrator_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_dir, 'launch', 'orchestrator.launch.py')
        )
    )

    # Rosbridge websocket node
    rosbridge_websocket_node = Node(
        package='rosbridge_server',
        executable='rosbridge_websocket',
        name='rosbridge_websocket',
        output='screen',
        parameters=[{
            'fragment_timeout': 600,
            'max_message_size': 100000000,  # 100MB
            'unregister_timeout': 10.0,
            'default_call_service_timeout': 0.0,
            'call_services_in_new_thread': True,
            'port': rosbridge_port,
        }],
    )

    # Include rosbag_recorder service_bag_recorder node
    rosbag_recorder_node = Node(
        package='rosbag_recorder',
        executable='service_bag_recorder',
        name='service_bag_recorder',
        output='screen'
    )

    inference_rosbag_recorder_node = Node(
        package='rosbag_recorder',
        executable='service_bag_recorder',
        name='inference_service_bag_recorder',
        output='screen',
        remappings=[
            (MANUAL_RECORDING.bag_service, INFERENCE_RECORDING.bag_service),
            (MANUAL_RECORDING.bag_monitor, INFERENCE_RECORDING.bag_monitor),
        ],
    )

    # Isolate the codec and WebRTC wheels from recording, inference and rosbridge.
    preview_node = Node(
        package='orchestrator',
        executable='web_preview',
        name='web_preview',
        output='screen',
        parameters=[{'port': web_video_server_port}],
        additional_env={
            'OPENBLAS_NUM_THREADS': '1',
            'PYTHONPATH': os.pathsep.join(filter(None, [
                '/opt/cyclo/preview', os.environ.get('PYTHONPATH')])),
        },
        respawn=True,
        respawn_delay=1.0,
    )

    return LaunchDescription([
        orchestrator_launch,
        rosbridge_websocket_node,
        rosbag_recorder_node,
        inference_rosbag_recorder_node,
        preview_node
    ])
