"""ROS endpoints for independent manual and inference recording sessions."""

from dataclasses import dataclass


@dataclass(frozen=True)
class RecordingEndpoints:
    service: str
    status: str
    operations: str
    bag_service: str
    bag_monitor: str
    action_event: str


MANUAL_RECORDING = RecordingEndpoints(
    '/data/recording', '/data/recording/status', '/data/status',
    '/rosbag_recorder/send_command', '/rosbag_recorder/monitor', '/task/action_event',
)
INFERENCE_RECORDING = RecordingEndpoints(
    '/data/inference_recording', '/data/inference_recording/status',
    '/data/inference_recording/operations', '/inference_rosbag_recorder/send_command',
    '/inference_rosbag_recorder/monitor', '/task/inference_recording/action_event',
)
