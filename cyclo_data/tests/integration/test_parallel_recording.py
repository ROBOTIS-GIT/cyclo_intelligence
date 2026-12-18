"""Opt-in dual-writer test with generated inputs, no robot or policy commands.

CYCLO_PARALLEL_RECORDING_INTEGRATION=1 ROS_DOMAIN_ID=215
RMW_IMPLEMENTATION=rmw_fastrtps_cpp ROS_LOCALHOST_ONLY=1 pytest -s this_file
"""

import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import time
import uuid

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get('CYCLO_PARALLEL_RECORDING_INTEGRATION') != '1',
    reason='requires explicitly isolated ROS recording environment',
)


@pytest.mark.parametrize('first_to_stop', [False, True])
@pytest.mark.parametrize('repeat', range(3))
@pytest.mark.parametrize('transition', ['save', 'save_restart', 'discard_restart', 'cancel_restart'])
def test_independent_camera_and_mcap_writers(tmp_path, monkeypatch, first_to_stop, repeat, transition):
    _run_capture(tmp_path, monkeypatch, first_to_stop, transition)


@pytest.mark.parametrize('transition', ['retry_save', 'discard_failed_save'])
def test_manual_metadata_failure_with_live_writers(tmp_path, monkeypatch, transition):
    _run_capture(tmp_path, monkeypatch, False, transition)


def _file_hashes(root, *, exclude=()):
    result = {}
    for path in root.rglob('*'):
        if path.is_file() and path.name not in exclude:
            with path.open('rb') as stream:
                result[path.relative_to(root)] = hashlib.file_digest(stream, 'sha256').hexdigest()
    assert result, root
    return result


def _decode_frames(path, size):
    import cv2
    width, height = size
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        assert cap.isOpened(), path
        frames = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                return frames
            assert frame.shape[:2] == (height, width)
            frames += 1
    finally:
        cap.release()


def _recover_manual_save(services, command, publish, wait, cameras, retry, expected):
    from cyclo_data.reader.bag_reader import BagReader
    from interfaces.srv import RecordingCommand
    Req = RecordingCommand.Request
    manager = services[0]._data_manager
    prior = Path(manager._save_rosbag_path) / '0'
    wait(lambda: manager._read_episode_info(prior).get('transcoding_status') == 'done')
    prior_hashes = _file_hashes(prior)

    segment = Path(manager.get_save_rosbag_path())
    manifest = segment / 'episode_info.json'
    manifest.mkdir()  # Real atomic rename fails, only for this temporary segment.
    failed_id = str(uuid.uuid4())
    failure = command(False, Req.STOP_SEGMENT, success=False, request_id=failed_id)
    assert str(manifest) in failure.message
    manifest.rmdir()
    assert manager.is_recording() and manager.get_current_full_episode_index() == 1

    def payload():
        return _file_hashes(segment, exclude=('episode_info.json.tmp', 'episode_info.json'))

    hashes = payload()
    mcap, = segment.glob('*.mcap')
    reader = BagReader(segment)
    assert reader.open()
    try:
        assert [msg.position[0] for _, msg, _ in reader.read_messages(['/parallel_test/joints'])] == expected
    finally:
        reader.close()
    for cam, size in cameras.items():
        assert _decode_frames(segment / 'videos' / f'{cam}.mjpeg.tmp', size) == len(expected)
    publish(4)  # Only inference should capture these frames, even though manual Save is pending.
    replay = command(False, Req.STOP_SEGMENT, success=False, request_id=failed_id)
    assert replay.message == failure.message and not manifest.exists()
    assert payload() == hashes

    if retry:
        command(False, Req.STOP_SEGMENT)
        stats = json.loads(manifest.read_text())['video_stats']
        assert {cam: stat['frames_written'] for cam, stat in stats.items()} == dict.fromkeys(cameras, len(expected))
        assert payload() == hashes
        command(False, Req.FINISH_EPISODE)
        wait(lambda: not services[0]._finish_episode_in_progress())
        archived = prior.parent / '1' / '1_0.mcap'
        with archived.open('rb') as stream:
            assert hashlib.file_digest(stream, 'sha256').hexdigest() == hashes[mcap.relative_to(segment)]
        next_index = 2
    else:
        command(False, Req.DISCARD_EPISODE)
        assert not segment.exists()
        next_index = 1
    assert not manager.is_recording() and manager.get_current_full_episode_index() == next_index
    assert services[1]._data_manager.is_recording()
    command(False, Req.START_SEGMENT)
    assert manager.get_current_full_episode_index() == next_index
    publish(3)
    command(False, Req.FINISH)
    assert _file_hashes(prior) == prior_hashes


def _run_capture(tmp_path, monkeypatch, first_to_stop, transition):
    import cv2
    import numpy as np
    import pyarrow.parquet as pq
    import rclpy
    import yaml
    from ament_index_python.packages import get_package_prefix
    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.qos import QoSProfile, DurabilityPolicy
    from sensor_msgs.msg import CameraInfo, CompressedImage, JointState
    from interfaces.msg import DataOperationStatus
    from interfaces.srv import RecordingCommand
    from cyclo_data.recorder import session_manager
    from cyclo_data.recorder.transcoder import TranscodeWorker
    from cyclo_data.recorder.camera_source import CameraFrame
    from cyclo_data.services.recording_service import RecordingService
    from cyclo_data.reader.bag_reader import BagReader

    assert os.environ['ROS_DOMAIN_ID'] == '215'
    assert os.environ['RMW_IMPLEMENTATION'] == 'rmw_fastrtps_cpp'
    assert os.environ['ROS_LOCALHOST_ONLY'] == '1'
    monkeypatch.setattr(session_manager, 'RECORDING_ROOT', tmp_path / 'raw')
    monkeypatch.setattr(RecordingService, 'DEFAULT_SAVE_ROOT_PATH', tmp_path / 'datasets')
    cameras = {'head': (1280, 720), 'left_wrist': (480, 640), 'right_wrist': (480, 640)}
    image_topics = {key: f'/parallel_test/{key}/image/compressed' for key in cameras}
    info_topics = {key: f'/parallel_test/{key}/camera_info' for key in cameras}
    monkeypatch.setattr(RecordingService, '_resolve_video_topics', lambda *_: (
        image_topics, info_topics, {key: 0 for key in cameras}))
    executable = str(Path(get_package_prefix('rosbag_recorder')) / 'lib/rosbag_recorder/service_bag_recorder')
    processes, logs, services = [], [], []
    node = executor = spin = transcoder = None
    Req = RecordingCommand.Request
    copies = []
    original_data = CameraFrame.data.fget
    def count_copy(frame):
        if frame._bytes is None:
            copies.append(1)
        return original_data(frame)
    monkeypatch.setattr(CameraFrame, 'data', property(count_copy))
    try:
        for inferred in (False, True):
            prefix = 'inference_rosbag_recorder' if inferred else 'rosbag_recorder'
            log = (tmp_path / f'{prefix}.log').open('w')
            logs.append(log)
            processes.append(subprocess.Popen([
                executable, '--ros-args', '-r', f'__node:={prefix}_test',
                '-r', f'/rosbag_recorder/send_command:=/{prefix}/send_command',
                '-r', f'/rosbag_recorder/monitor:=/{prefix}/monitor',
            ], stdout=log, stderr=subprocess.STDOUT, start_new_session=True))
        rclpy.init()
        node = rclpy.create_node('parallel_recording_test')
        node.io_callback_group = ReentrantCallbackGroup()
        transcoder = TranscodeWorker(logger=node.get_logger(), parallelism=1)
        for inferred in (False, True):
            operations = node.create_publisher(DataOperationStatus, f'/parallel_test/operations_{inferred}', 10)
            services.append(RecordingService(node, operations, inference=inferred,
                                            transcoder=transcoder, peer=services[0] if services else None))
        executor = MultiThreadedExecutor(num_threads=6)
        executor.add_node(node)
        spin = threading.Thread(target=executor.spin)
        spin.start()
        clients = [node.create_client(RecordingCommand, service.SERVICE_NAME,
                   callback_group=node.io_callback_group) for service in services]
        for client in clients:
            assert client.wait_for_service(timeout_sec=10)
        publishers = {key: node.create_publisher(CompressedImage, topic, 10)
                      for key, topic in image_topics.items()}
        joints = node.create_publisher(JointState, '/parallel_test/joints', 10)
        calibration = {key: node.create_publisher(CameraInfo, topic, QoSProfile(
            depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
            for key, topic in info_topics.items()}

        def wait(predicate, timeout=20):
            end = time.monotonic() + timeout
            while not predicate():
                assert time.monotonic() < end, 'Timed out waiting for recording pipeline'
                time.sleep(0.02)

        def command(inferred, code, *, success=True, request_id=None):
            request = Req()
            request.command = code
            request.request_id = request_id or str(uuid.uuid4())
            request.robot_type = 'omy_f3m'
            request.task_info.task_type = 'record'
            request.task_info.task_num = 'dual'
            request.task_info.task_name = 'capture'
            request.task_info.task_instruction = ['generated test input']
            request.task_info.record_inference_mode = inferred
            request.topics = ['/parallel_test/joints']
            done = threading.Event()
            future = clients[int(inferred)].call_async(request)
            future.add_done_callback(lambda _: done.set())
            assert done.wait(40)
            result = future.result()
            assert result is not None and result.success == success, result
            return result

        for inferred in (False, True):
            command(inferred, Req.REFRESH_TOPICS)
        wait(lambda: all(pub.get_subscription_count() == 1 for pub in publishers.values())
             and joints.get_subscription_count() == 2)
        for key, (width, height) in cameras.items():
            info = CameraInfo()
            info.width, info.height = width, height
            info.k = [500., 0., width / 2, 0., 500., height / 2, 0., 0., 1.]
            info.distortion_model = 'plumb_bob'
            calibration[key].publish(info)
        wait(lambda: all(len(service._camera_info._calibration) == len(cameras) for service in services))
        # Each frame has a unique timestamp/value, so overlap is verified by
        # identity rather than similar-looking videos or approximate duration.
        published = []
        published_stamps = []
        def publish(count):
            for _ in range(count):
                stamp = node.get_clock().now().to_msg()
                frame = len(published)
                for key, (width, height) in cameras.items():
                    ok, jpeg = cv2.imencode('.jpg', np.full((height, width, 3), frame * 5 % 255, np.uint8))
                    assert ok
                    image = CompressedImage()
                    image.header.stamp = stamp
                    image.format = 'jpeg'
                    image.data = jpeg.tobytes()
                    publishers[key].publish(image)
                joint = JointState()
                joint.header.stamp = stamp
                joint.name, joint.position = ['joint1'], [float(frame)]
                joints.publish(joint)
                published.append(frame)
                published_stamps.append(stamp.sec * 1_000_000_000 + stamp.nanosec)
                time.sleep(0.05)
            time.sleep(0.2)

        command(first_to_stop, Req.START_SEGMENT)
        publish(8)
        command(not first_to_stop, Req.START_SEGMENT)
        publish(12)
        end_command = {'discard_restart': Req.DISCARD_EPISODE,
                       'cancel_restart': Req.CANCEL_SEGMENT}.get(transition, Req.FINISH)
        command(first_to_stop, end_command)
        thread = services[int(first_to_stop)]._finish_episode_thread
        if thread:
            thread.join(15)
            assert not thread.is_alive()
        assert services[int(not first_to_stop)]._data_manager.is_recording()
        expected_episodes = {
            first_to_stop: [list(range(20))] if end_command == Req.FINISH else [],
            not first_to_stop: [],
        }
        if transition != 'save':
            command(first_to_stop, Req.START_SEGMENT)
        publish(9)
        if transition in ('retry_save', 'discard_failed_save'):
            retry = transition == 'retry_save'
            candidate = list(range(20, 29))
            _recover_manual_save(services, command, publish, wait, cameras, retry, candidate)
            if retry:
                expected_episodes[False].append(candidate)
            expected_episodes[False].append(list(range(33, 36)))
        elif transition != 'save':
            command(first_to_stop, Req.FINISH)
            expected_episodes[first_to_stop].append(list(range(20, 29)))
        command(not first_to_stop, Req.FINISH)
        expected_episodes[not first_to_stop].append(list(range(8, len(published))))
        for service in services:
            thread = service._finish_episode_thread
            if thread:
                thread.join(15)
                assert not thread.is_alive()
        transcoder.shutdown(wait=True)

        report = {'transition': transition}
        timelines = {}

        def verify_episode(directory, expected, inferred):
            reader = BagReader(directory)
            assert reader.open()
            try:
                values = [int(message.position[0]) for _, message, _
                          in reader.read_messages(['/parallel_test/joints'])]
            finally:
                reader.close()
            assert values == expected
            capture = dict(joint_values=values, cameras={})
            for key, (width, height) in cameras.items():
                table = pq.read_table(next(directory.rglob(f'{key}_timestamps.parquet')))
                assert table.num_rows == len(expected)
                assert table['header_stamp_ns'].to_pylist() == [published_stamps[i] for i in expected]
                timelines.setdefault((inferred, key), {}).update(dict(zip(expected, zip(
                    table['header_stamp_ns'].to_pylist(), table['recv_ns'].to_pylist()))))
                frames = _decode_frames(next(directory.rglob(f'{key}.mp4')), (width, height))
                assert frames == len(expected)
                info = yaml.safe_load((directory / 'camera_info' / f'{key}.yaml').read_text())
                assert (info['width'], info['height'], info['k'][0]) == (width, height, 500.)
                capture['cameras'][key] = dict(frames=frames, timestamps=table.num_rows)
            return capture

        for inferred, service in zip((False, True), services):
            root = Path(service._data_manager._save_rosbag_path)
            directories = sorted((p for p in root.iterdir() if p.is_dir() and p.name.isdecimal()),
                                 key=lambda p: int(p.name))
            expected = expected_episodes[inferred]
            assert [p.name for p in directories] == [str(i) for i in range(len(expected))]
            report['inference' if inferred else 'manual'] = [
                verify_episode(directory, values, inferred)
                for directory, values in zip(directories, expected)
            ]
        for key in cameras:
            shared = timelines[False, key].keys() & timelines[True, key].keys()
            assert shared
            for index in shared:
                assert timelines[False, key][index] == timelines[True, key][index]
        assert len(copies) == len(published) * len(cameras)
        report['jpeg_payload_copies'] = len(copies)
        report['camera_subscriptions'] = sum(pub.get_subscription_count() for pub in publishers.values())
        (tmp_path / 'report.json').write_text(json.dumps(report, indent=2))
        print(json.dumps(report))
    finally:
        for service in services:
            service.shutdown()
        if transcoder is not None:
            transcoder.shutdown(wait=True)
        if executor is not None:
            executor.shutdown()
        if spin is not None:
            spin.join(5)
            assert not spin.is_alive()
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        for process in processes:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGINT)
                try:
                    process.wait(10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(5)
        for log in logs:
            log.close()
