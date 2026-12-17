"""Opt in with CYCLO_LOG_TEST_IMAGE set to a locally installed Cyclo core image."""

import os
from pathlib import Path
import re
import subprocess

import pytest


@pytest.mark.skipif(not os.getenv('CYCLO_LOG_TEST_IMAGE'), reason='requires local Docker image')
def test_host_can_read_recording_and_pre_node_failure_after_recreation(tmp_path):
    source = Path(__file__).resolve().parents[2]
    logs = tmp_path / 'logs'
    logs.mkdir()
    probe = tmp_path / 'probe'
    runtime = probe / 'common/runtime'
    runtime.mkdir(parents=True)
    (runtime / 'main_runtime.py').write_text('import deliberately_missing_probe_sdk\n')
    (probe / 'record.py').write_text("""
from pathlib import Path
from types import SimpleNamespace
import rclpy
from cyclo_data.recorder import session_manager
from cyclo_data.recorder.recording_log import recording_request

rclpy.init()
node = rclpy.create_node('recording_probe')
session_manager.RECORDING_ROOT = Path('/tmp/raw')
dm = session_manager.DataManager(Path('/tmp/check'), 'probe', SimpleNamespace(),
                                 logger=node.get_logger())
dm.start_recording()
(Path(dm.get_save_rosbag_path()) / 'camera_info/camera_metadata.yaml').mkdir(parents=True)
with recording_request('save-probe-42'):
    dm.save_robotis_metadata(image_topics={'head': '/test/head'})
node.destroy_node()
rclpy.shutdown()
""")
    (probe / 'record.launch.py').write_text("""
from launch import LaunchDescription
from launch.actions import ExecuteProcess
from orchestrator.operations_log import enable_operations_log

def generate_launch_description():
    enable_operations_log()
    return LaunchDescription([ExecuteProcess(cmd=['python3', '/probe/record.py'],
                                             name='cyclo_data', output='screen')])
""")
    def read_logs():
        return ''.join(path.read_text() for path in sorted(logs.glob('????-??-??.log')))

    for launch, marker in (
        ('/probe/record.launch.py', 'Failed to save camera metadata'),
        ('/src/orchestrator/launch/cyclo_intelligence_bringup.launch.py',
         "ModuleNotFoundError: No module named 'deliberately_missing_probe_sdk'"),
    ):
        result = subprocess.run([
            'docker', 'run', '--rm', '--pull=never', '--network=none', '--user', f'0:{os.getgid()}',
            '-v', f'{source}:/src:ro', '-v', f'{probe}:/probe:ro', '-v', f'{logs}:/incident',
            '-e', 'CYCLO_OPERATIONS_LOG_DIR=/incident', '-e', 'CYCLO_POLICY_ROOT=/probe',
            '-e', 'TZ=Asia/Seoul',
            '-e', 'ROS_LOCALHOST_ONLY=1', '-e', 'RMW_IMPLEMENTATION=rmw_fastrtps_cpp',
            '-e', 'PYTHONDONTWRITEBYTECODE=1', '--entrypoint', 'bash', os.environ['CYCLO_LOG_TEST_IMAGE'],
            '-ec', 'source /root/ros2_ws/install/setup.bash; '
            'export PYTHONPATH=/src/orchestrator:/src/cyclo_data:/src/shared:$PYTHONPATH; '
            'exec ros2 launch "$1"', 'test', launch,
        ], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
        assert marker in result.stdout, result.stdout
        assert read_logs().count(marker) == 1
    saved = read_logs()
    _, first, second = saved.split('========== Cyclo launch started')
    assert 'pid=' in first and 'Failed to save camera metadata' in first
    assert 'pid=' in second and 'ModuleNotFoundError:' in second
    assert re.search(r'^\d{4}-\d\d-\d\dT.*\+09:00 \| ERROR +\| recording_probe +\| '
                     r'Failed to save camera metadata.*camera_metadata.yaml.*'
                     r'\| request_id=save-probe-42$', saved, re.M)
    assert re.search(r'\| STDERR +\| policy_runtime-\d+ +\| ModuleNotFoundError:', saved)
    assert re.search(r'\| ERROR +\| policy_runtime-\d+ +\| process has died', saved)
