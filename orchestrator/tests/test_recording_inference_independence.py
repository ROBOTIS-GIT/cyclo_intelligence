"""Native message integration; no ROS initialization, sockets, or real writers."""

from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
import importlib
import json
from pathlib import Path
import random
import sys
import time
from threading import Barrier, Event
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

from . import test_orchestrator_initial_pose_sync as native_fixture
from interfaces.msg import TaskInfo
from interfaces.srv import RecordingCommand, SendCommand
from orchestrator.internal.communication.cyclo_data_client import CallResult, CycloDataClient
from orchestrator.internal.communication.container_service_client import ContainerServiceClient


@pytest.fixture
def recording_stack(tmp_path, monkeypatch):
    with monkeypatch.context() as imports:
        for name, symbol in (
            ('cyclo_data.recorder.rosbag_control', 'RosbagControl'),
            ('cyclo_data.converter.orchestrator', 'DataConverter'),
        ):
            module = ModuleType(name)
            setattr(module, symbol, object)
            imports.setitem(sys.modules, name, module)
        service_module = importlib.import_module('cyclo_data.services.recording_service')
        manager_module = importlib.import_module('cyclo_data.recorder.session_manager')

    import rclpy
    from orchestrator.internal.communication.inference_recording import InferenceRecording
    monkeypatch.setattr(rclpy, 'init', Mock(side_effect=AssertionError('No ROS init')))
    monkeypatch.setattr(rclpy.node.Node, '__init__', Mock(side_effect=AssertionError('No ROS nodes')))
    raw_root = tmp_path / 'recordings'
    monkeypatch.setattr(manager_module, 'RECORDING_ROOT', raw_root)
    monkeypatch.setattr(manager_module, 'CPUChecker', object)
    monkeypatch.setattr(service_module, 'CPUChecker', object)
    monkeypatch.setattr(service_module.RecordingService, 'DEFAULT_SAVE_ROOT_PATH', tmp_path / 'datasets')

    def make_bag():
        bag = Mock()
        bag.active = False
        bag.is_available.return_value = True

        def start_bag(*, rosbag_uri):
            directory = Path(rosbag_uri)
            directory.mkdir(parents=True)
            (directory / 'data.mcap').write_bytes(b'fake bag payload')
            (directory / 'metadata.yaml').write_text(yaml.safe_dump({
                'rosbag2_bagfile_information': {
                    'relative_file_paths': ['data.mcap'],
                    'starting_time': {'nanoseconds_since_epoch': 1000000000},
                    'duration': {'nanoseconds': 50000000},
                    'message_count': 1, 'topics_with_message_count': [],
                },
            }))
            bag.active = True

        bag.start_rosbag.side_effect = start_bag
        bag.stop_rosbag.side_effect = lambda: setattr(bag, 'active', False)
        bag.stop_and_delete_rosbag.side_effect = lambda: setattr(bag, 'active', False)
        return bag

    bag, inference_bag = make_bag(), make_bag()
    monkeypatch.setattr(service_module, 'RosbagControl',
                        lambda _node, **kw: inference_bag if kw else bag)
    service = service_module.RecordingService(Mock(), Mock())
    inference_service = service_module.RecordingService(Mock(), Mock(), inference=True, peer=service)
    for item in (service, inference_service):
        monkeypatch.setattr(item, '_resolve_video_topics', lambda _robot: ({}, {}, {}))

    owner = native_fixture.InitialPoseSyncOrchestratorTest(methodName='runTest')
    owner.setUp()
    node = owner.node
    node.params = {}
    node.communicator.get_mcap_topics = lambda: ['/joint_states', '/action']
    node._current_task_name = f'{node.robot_type}_demo'
    node._loaded_inference_instruction = 'pick original'
    node._loaded_inference_initial_pose_sync = False
    for item in (service, inference_service):
        item._status_pub.publish.side_effect = node._data_operation_status_callback
    requests, inference_requests = [], []

    def recording_rpc(_service, request, timeout, label):
        target, calls = ((inference_service, inference_requests)
                         if label == 'inference_recording' else (service, requests))
        calls.append(request)
        response = target._callback(request, RecordingCommand.Response())
        return CallResult(response.success, response.message, response)

    node._cyclo_data = CycloDataClient.__new__(CycloDataClient)
    node._cyclo_data._node = node
    node._cyclo_data._recording = Mock()
    node._cyclo_data._inference_recording = Mock()
    node._cyclo_data._call = recording_rpc
    node._inference_recording = InferenceRecording(node._cyclo_data)
    try:
        yield SimpleNamespace(node=node, client=owner.client, service=service,
                              inference_service=inference_service, bag=bag,
                              inference_bag=inference_bag, requests=requests,
                              inference_requests=inference_requests, raw_root=raw_root,
                              manager_class=manager_module.DataManager)
    finally:
        for item in (service, inference_service):
            thread = item._finish_episode_thread
            if thread is not None:
                thread.join(3)
                assert not thread.is_alive()
        owner.tearDown()
        service.shutdown()
        inference_service.shutdown()


def _ui(stack, command, task=None):
    response = stack.node.user_interaction_callback(
        SendCommand.Request(command=command, task_info=task or TaskInfo()),
        SendCommand.Response())
    assert response.success, response.message


def _prepare(stack):
    task = TaskInfo(task_type='record', task_num='42', task_name='demo',
                    task_instruction=['pick original'])
    stack.node._cache_ui_task_info(task, 'PREPARE_SESSION')
    stack.node._cache_ui_task_info(TaskInfo(task_type='inference',
        task_num='different', task_name='model', policy_id='lerobot:act',
        policy_path='/models/policy', task_instruction=['model instruction'],
        record_inference_mode=True), 'SET_TASK_INFO')
    return task


def _wait_archive(stack, inference=False):
    service = stack.inference_service if inference else stack.service
    thread = service._finish_episode_thread
    if thread is not None:
        thread.join(3)
        assert not thread.is_alive()
    stack.node._drain_recording_status()
    if inference:
        stack.node._inference_recording.ready_for_start()


def _infer_start(stack):
    _ui(stack, SendCommand.Request.RESUME_INFERENCE,
        TaskInfo(task_type='inference', record_inference_mode=True))
    assert stack.inference_bag.active
    assert stack.inference_service._data_manager.is_recording()


def _infer_stop(stack):
    _ui(stack, SendCommand.Request.STOP_INFERENCE)
    _wait_archive(stack, inference=True)
    assert not stack.inference_bag.active


@pytest.mark.parametrize('seed', range(10))
def test_mixed_recording_sequence_preserves_both_episode_histories(recording_stack, seed):
    """Reproducible mixed UI commands with real session/archive code and fake bag I/O."""
    stack = recording_stack
    task = _prepare(stack)
    rng = random.Random(seed)
    active = [False, False]
    saved = [0, 0]

    def finish_manual():
        _ui(stack, SendCommand.Request.STOP_SEGMENT, task)
        _ui(stack, SendCommand.Request.FINISH_EPISODE, task)
        _wait_archive(stack)
        saved[0] += 1

    for _ in range(60):
        origin = rng.randrange(2)
        if not active[origin]:
            if origin:
                _infer_start(stack)
            else:
                _start(stack, 'ui', task)
            active[origin] = True
        elif origin:
            _infer_stop(stack)
            saved[1] += 1
            active[1] = False
            # Repeated Stop/poll must not allocate or save another episode.
            _infer_stop(stack)
            assert stack.node._inference_recording.poll() == ''
        else:
            if rng.choice([False, True]):
                finish_manual()
            else:
                _ui(stack, rng.choice([SendCommand.Request.CANCEL_SEGMENT,
                                      SendCommand.Request.DISCARD_EPISODE]), task)
            active[0] = False
        assert [stack.bag.active, stack.inference_bag.active] == active
        for index, service in enumerate((stack.service, stack.inference_service)):
            manager = service._data_manager
            if manager is None:
                continue
            assert manager.is_recording() == active[index]
            assert manager.get_current_full_episode_index() == saved[index]
            root = Path(manager._save_rosbag_path)
            for episode in range(saved[index]):
                archived = root / str(episode)
                assert (archived / f'{episode}_0.mcap').read_bytes() == b'fake bag payload'
                assert json.loads((archived / 'episode_info.json').read_text())['task_instruction'] == 'pick original'
    if active[0]:
        finish_manual()
    if active[1]:
        _infer_stop(stack)
        saved[1] += 1
    for index, service in enumerate((stack.service, stack.inference_service)):
        root = Path(service._data_manager._save_rosbag_path)
        assert len(list(root.glob('*/metadata.yaml'))) == saved[index]


def _handoff(stack, token, ready=False):
    node = stack.node
    node._coordinate_recording_handoff(stack.client, dict(
        runtime_state='paused', publish_to_robot=True, orchestrated_handoff=True,
        handoff_token=token, handoff_ready=ready,
    ), node._inference_stop_generation, node._inference_status_generation)


@pytest.mark.parametrize('manual_first', [False, True])
@pytest.mark.parametrize('stop_inference_first', [False, True])
@pytest.mark.parametrize('channel', ['ui', 'leader'])
@pytest.mark.parametrize('repeat', range(5))
def test_both_writers_save_independently(recording_stack, manual_first, stop_inference_first, channel, repeat):
    stack = recording_stack
    task = _prepare(stack)
    if manual_first:
        _start(stack, channel, task)
        _infer_start(stack)
    else:
        _infer_start(stack)
        _start(stack, channel, task)
    assert stack.bag.active and stack.inference_bag.active
    manual = stack.service._data_manager
    inferred = stack.inference_service._data_manager
    assert manual is not inferred
    assert Path(manual._save_rosbag_path).name == 'Task_42_demo_MCAP'
    assert Path(inferred._save_rosbag_path).name == 'Task_42_demo_inference_MCAP'
    assert stack.node._recording_task_info == task
    if stop_inference_first:
        _infer_stop(stack)
        assert stack.bag.active and stack.node.on_recording
        _save(stack, channel)
    else:
        _save(stack, channel)
        assert stack.inference_bag.active
        _infer_stop(stack)
    for manager in (manual, inferred):
        episode = Path(manager._save_rosbag_path) / '0'
        assert (episode / '0_0.mcap').read_bytes() == b'fake bag payload'
        metadata = json.loads((episode / 'episode_info.json').read_text())
        assert metadata['task_instruction'] == 'pick original'
        assert not (episode / 'segments').exists()


@pytest.mark.parametrize('command', [SendCommand.Request.CANCEL_SEGMENT,
                                    SendCommand.Request.DISCARD_EPISODE])
def test_manual_discard_does_not_stop_or_delete_inference(recording_stack, command):
    stack = recording_stack
    task = _prepare(stack)
    _start(stack, 'ui', task)
    _infer_start(stack)
    inferred = stack.inference_service._data_manager
    path = Path(inferred.get_save_rosbag_path())
    before = (path / 'data.mcap').read_bytes()
    _ui(stack, command, task)
    assert stack.inference_bag.active and inferred.is_recording()
    assert (path / 'data.mcap').read_bytes() == before
    assert not stack.node.on_recording
    _infer_stop(stack)


@pytest.mark.parametrize('subtasks', [[], ['first', 'second', 'third']])
def test_inference_ignores_manual_subtasks_and_preserves_pending_episode(recording_stack, subtasks):
    stack = recording_stack
    task = _prepare(stack)
    task.subtask_instruction = subtasks
    stack.node._cache_ui_task_info(task, 'SET_TASK_INFO')
    _start(stack, 'ui', task)
    _ui(stack, SendCommand.Request.STOP_SEGMENT)
    manager = stack.service._data_manager
    pending = set(manager.saved_subtask_indices_for_full_episode())
    _infer_start(stack)
    assert stack.inference_service._data_manager._task_info.subtask_instruction == []
    _infer_stop(stack)
    assert stack.service._data_manager is manager
    assert manager.saved_subtask_indices_for_full_episode() == pending
    assert stack.node._recording_task_info == task


def test_teleop_saves_only_inference_and_resume_starts_next_episode(recording_stack):
    stack = recording_stack
    task = _prepare(stack)
    _start(stack, 'ui', task)
    _infer_start(stack)
    _handoff(stack, 'teleop-1')
    _wait_archive(stack, inference=True)
    assert stack.node.on_recording and stack.bag.active
    assert not stack.inference_bag.active
    _handoff(stack, 'model-2', ready=True)
    assert stack.inference_bag.active
    assert stack.inference_service._data_manager.get_current_full_episode_index() == 1
    assert stack.service._data_manager.get_current_full_episode_index() == 0
    _infer_stop(stack)
    _save(stack, 'ui')


@pytest.mark.parametrize('inference', [False, True])
def test_saving_one_writer_does_not_block_other_writer(recording_stack, monkeypatch, inference):
    stack = recording_stack
    task = _prepare(stack)
    _start(stack, 'ui', task)
    _infer_start(stack)
    target = stack.inference_service if inference else stack.service
    finish = target._data_manager.finish_full_episode
    entered, release = Event(), Event()
    def delayed():
        entered.set()
        assert release.wait(3)
        return finish()
    monkeypatch.setattr(target._data_manager, 'finish_full_episode', delayed)
    try:
        _ui(stack, SendCommand.Request.STOP_INFERENCE if inference else SendCommand.Request.FINISH, task)
        assert entered.wait(1)
        if inference:
            _save(stack, 'ui')
        else:
            _infer_stop(stack)
    finally:
        release.set()
        _wait_archive(stack, inference)


def test_inference_archive_failure_is_retryable_without_touching_manual(recording_stack, monkeypatch):
    stack = recording_stack
    task = _prepare(stack)
    _start(stack, 'ui', task)
    _infer_start(stack)
    manager = stack.inference_service._data_manager
    finish = manager.finish_full_episode
    monkeypatch.setattr(manager, 'finish_full_episode', Mock(side_effect=OSError('disk error')))
    _ui(stack, SendCommand.Request.STOP_INFERENCE)
    stack.inference_service._finish_episode_thread.join(3)
    assert stack.node.on_recording and stack.bag.active
    assert stack.node._inference_recording.busy
    monkeypatch.setattr(manager, 'finish_full_episode', finish)
    _infer_stop(stack)
    assert stack.bag.active
    _save(stack, 'ui')


@pytest.mark.parametrize('fail_archive', [False, True])
def test_clear_releases_model_but_preserves_pending_archive(recording_stack, monkeypatch, fail_archive):
    stack = recording_stack
    task = _prepare(stack)
    _start(stack, 'ui', task)
    _infer_start(stack)
    manager = stack.inference_service._data_manager
    finish = manager.finish_full_episode
    entered, release = Event(), Event()
    def delayed():
        entered.set()
        assert release.wait(5)
        if fail_archive:
            raise OSError('archive failed after Clear')
        return finish()
    monkeypatch.setattr(manager, 'finish_full_episode', delayed)
    try:
        _ui(stack, SendCommand.Request.FINISH, TaskInfo(task_type='inference'))
        assert entered.wait(2)
        deadline = time.monotonic() + 3
        while stack.node.container_service_client is not None:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        assert stack.node._inference_recording.owner is None
        assert stack.node._inference_recording.busy
    finally:
        release.set()
        stack.inference_service._finish_episode_thread.join(3)
    error = stack.node._inference_recording.poll()
    if fail_archive:
        assert 'save failed' in error
        monkeypatch.setattr(manager, 'finish_full_episode', finish)
        _ui(stack, SendCommand.Request.STOP_INFERENCE)
        _wait_archive(stack, inference=True)
    else:
        assert error == ''
    assert not stack.node._inference_recording.busy
    assert stack.bag.active and stack.node.on_recording
    assert (Path(manager._save_rosbag_path) / '0' / 'episode_info.json').is_file()
    _save(stack, 'ui')


def test_inference_status_skips_duplicate_system_metrics(recording_stack, monkeypatch):
    stack = recording_stack
    _prepare(stack)
    _infer_start(stack)
    import cyclo_data.recorder.session_manager as managers
    monkeypatch.setattr(managers.StorageChecker, 'get_storage_gb', Mock(side_effect=AssertionError('duplicate storage')))
    monkeypatch.setattr(managers.RAMChecker, 'get_ram_gb', Mock(side_effect=AssertionError('duplicate RAM')))
    # The DataManager and idle service must both omit inference-only metrics.
    status = stack.inference_service._data_manager.get_current_record_status(include_system_metrics=False)
    assert status.used_cpu == status.used_ram_size == status.used_storage_size == 0
    stack.inference_service._publish_recording_status()
    stack.inference_service._recording_status_pub.publish.assert_called_once()
    _infer_stop(stack)


@pytest.mark.parametrize('repeat', range(10))
def test_simultaneous_starts_have_two_owners(recording_stack, repeat):
    stack = recording_stack
    task = _prepare(stack)
    barrier = Barrier(2)
    def manual():
        barrier.wait()
        _start(stack, 'ui', task)
    def inferred():
        barrier.wait()
        _infer_start(stack)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [pool.submit(fn) for fn in (manual, inferred)]
        for future in results:
            future.result(timeout=5)
    assert stack.bag.active and stack.inference_bag.active
    _infer_stop(stack)
    _save(stack, 'ui')


@pytest.mark.parametrize('inference', [False, True])
def test_service_rejects_cross_origin_request(recording_stack, inference):
    stack = recording_stack
    task = _prepare(stack)
    task.record_inference_mode = not inference
    target = stack.inference_service if inference else stack.service
    result = target._callback(RecordingCommand.Request(
        command=RecordingCommand.Request.START_SEGMENT, task_info=task,
        robot_type=stack.node.robot_type), RecordingCommand.Response())
    assert not result.success and 'origin' in result.message
    assert not stack.bag.active and not stack.inference_bag.active


@pytest.mark.parametrize('inference_first', [False, True])
def test_aliasing_folder_names_are_rejected(recording_stack, inference_first):
    stack = recording_stack
    manual = TaskInfo(task_num='42', task_name='demo_inference')
    inferred = TaskInfo(task_num='42', task_name='demo', record_inference_mode=True)
    pairs = [(stack.service, manual), (stack.inference_service, inferred)]
    if inference_first:
        pairs.reverse()
    service, task = pairs[0]
    manager = service._ensure_data_manager(task, stack.node.robot_type)
    service, task = pairs[1]
    with pytest.raises(ValueError, match='different recording folders'):
        service._ensure_data_manager(task, stack.node.robot_type)
    assert service._data_manager is None
    assert pairs[0][0]._data_manager is manager


def test_dataset_delete_rejected_while_only_inference_records(recording_stack):
    from cyclo_data.services.edit_service import EditService
    from interfaces.srv import EditDataset
    stack = recording_stack
    _prepare(stack)
    _infer_start(stack)
    service = EditService(Mock(), Mock(), stack.service, stack.inference_service)
    service._editor = Mock()
    response = service._callback(EditDataset.Request(
        mode=EditDataset.Request.DELETE, delete_task_dir=str(stack.raw_root)),
        EditDataset.Response())
    assert not response.success
    service._editor.delete_rosbag_episodes.assert_not_called()
    assert stack.inference_bag.active
    _infer_stop(stack)


def _start(stack, channel, task):
    if channel == 'leader':
        stack.node.handle_joystick_trigger('right')
    else:
        command = (SendCommand.Request.START_INFERENCE_RECORD
                   if channel == 'legacy' else SendCommand.Request.START_SEGMENT)
        _ui(stack, command, task)
    assert stack.node.on_recording
    assert stack.bag.active
    assert isinstance(stack.service._data_manager, stack.manager_class)
    assert stack.service._data_manager.is_recording()


def _save(stack, channel):
    if channel == 'leader':
        stack.node.handle_joystick_trigger('right')
    else:
        command = (SendCommand.Request.STOP_INFERENCE_RECORD
                   if channel == 'legacy' else SendCommand.Request.STOP_SEGMENT)
        _ui(stack, command)
    assert not stack.node.on_recording
    assert not stack.bag.active
    if channel == 'ui':
        _ui(stack, SendCommand.Request.FINISH_EPISODE)
    thread = stack.service._finish_episode_thread
    if thread is not None:
        thread.join(3)
        assert not thread.is_alive()
    root = Path(stack.service._data_manager._save_rosbag_path)
    episode = root / '0'
    assert (episode / '0_0.mcap').read_bytes() == b'fake bag payload'
    assert not (episode / 'segments').exists()
    assert not stack.service._data_manager.is_recording()
    assert stack.node._recording_task_info is None
    return json.loads((episode / 'episode_info.json').read_text())


def test_archive_log_uses_finish_request_not_start_request(recording_stack):
    stack = recording_stack
    _start(stack, 'ui', _prepare(stack))
    _save(stack, 'ui')
    finish, = (r for r in stack.requests if r.command == RecordingCommand.Request.FINISH_EPISODE)
    logger = stack.service._node.get_logger()
    archived = [args[0] for args, _ in logger.info.call_args_list if 'Archived episode=' in args[0]]
    assert len(archived) == 1
    assert archived[0].endswith(f' | request_id={finish.request_id}')


@pytest.mark.parametrize('followup', ['save', 'discard'])
def test_manual_metadata_commit_failure_is_recoverable(recording_stack, followup):
    stack = recording_stack
    _start(stack, 'ui', _prepare(stack))
    _infer_start(stack)
    manager = stack.service._data_manager
    dest = Path(manager.get_save_rosbag_path()) / 'episode_info.json'
    stats = {'head': {'frames_written': 17}}
    video = Mock()
    video.stop_episode.side_effect = [stats, AssertionError('writer stopped twice')]
    stack.service._video_recorder = video
    # Fail the real atomic rename, after the temporary file has been written.
    dest.mkdir()
    result = stack.node.user_interaction_callback(
        SendCommand.Request(command=SendCommand.Request.STOP_SEGMENT), SendCommand.Response())
    assert not result.success and str(dest) in result.message
    stop, = (r for r in stack.requests if r.command == RecordingCommand.Request.STOP_SEGMENT)
    message, = stack.service._node.get_logger().error.call_args.args
    assert message.endswith(f' | request_id={stop.request_id}') and str(dest) in message
    assert not stack.bag.active and manager.is_recording() and stack.node.on_recording
    assert (dest.parent / 'data.mcap').read_bytes() == b'fake bag payload'
    dest.rmdir()
    replay = stack.service._callback(stop, RecordingCommand.Response())
    assert not replay.success and not dest.exists()
    if followup == 'save':
        _ui(stack, SendCommand.Request.STOP_SEGMENT)
        assert json.loads(dest.read_text())['video_stats'] == stats
        assert manager._record_episode_count == 1
    else:
        _ui(stack, SendCommand.Request.CANCEL_SEGMENT)
        assert not dest.parent.exists() and manager._record_episode_count == 0
    stack.bag.stop_rosbag.assert_called_once()
    stack.bag.stop_and_delete_rosbag.assert_not_called()
    video.stop_episode.assert_called_once()
    assert not manager.is_recording() and stack.inference_bag.active
    _infer_stop(stack)


@pytest.mark.parametrize('already_saved', [False, True])
def test_targeted_ui_save_then_next_start(recording_stack, already_saved):
    stack = recording_stack
    task = _prepare(stack)
    _start(stack, 'ui', task)
    if already_saved:
        # Old UI disconnected between STOP_SEGMENT and FINISH_EPISODE.
        _ui(stack, SendCommand.Request.STOP_SEGMENT, task)
        rejected = stack.node.user_interaction_callback(
            SendCommand.Request(command=SendCommand.Request.START_SEGMENT, task_info=task),
            SendCommand.Response())
        assert not rejected.success and 'already has all subtasks' in rejected.message
    target = deepcopy(task)
    target.tags = ['recording_full_episode_index:0']
    _ui(stack, SendCommand.Request.FINISH_EPISODE if already_saved else SendCommand.Request.FINISH, target)
    thread = stack.service._finish_episode_thread
    if thread:
        thread.join(3)
    dm = stack.service._data_manager
    assert (Path(dm._save_rosbag_path) / '0' / '0_0.mcap').read_bytes() == b'fake bag payload'
    assert dm.get_current_full_episode_index() == 1
    _start(stack, 'ui', task)
    rejected = stack.node.user_interaction_callback(
        SendCommand.Request(command=SendCommand.Request.FINISH, task_info=target),
        SendCommand.Response())
    assert not rejected.success and stack.bag.active


@pytest.mark.parametrize('command', [SendCommand.Request.STOP, SendCommand.Request.FINISH])
def test_flat_start_freezes_metadata_until_async_archive_finishes(recording_stack, monkeypatch, command):
    stack = recording_stack
    task = _prepare(stack)
    _ui(stack, SendCommand.Request.START_RECORD, task)
    manager = stack.service._data_manager
    finish = manager.finish_full_episode
    entered, release = Event(), Event()

    def blocked_finish(*args, **kwargs):
        entered.set()
        assert release.wait(3)
        return finish(*args, **kwargs)

    monkeypatch.setattr(manager, 'finish_full_episode', blocked_finish)
    try:
        _ui(stack, command)
        assert entered.wait(1)
        assert stack.node._recording_finishing
        assert stack.node._recording_task_info == task
        edited = deepcopy(task)
        edited.task_instruction = ['unrelated new draft']
        _ui(stack, SendCommand.Request.SET_TASK_INFO, edited)
        assert manager._main_task_instruction == 'pick original'
        assert stack.node._recording_task_info == task
    finally:
        release.set()
        worker = stack.service._finish_episode_thread
        if worker is not None:
            worker.join(3)
            assert not worker.is_alive()
    assert stack.node._recording_task_info is None
    metadata = json.loads((Path(manager._save_rosbag_path) / '0' / 'episode_info.json').read_text())
    assert 'pick original' in json.dumps(metadata)
    assert 'unrelated new draft' not in json.dumps(metadata)


def test_flat_start_archive_failure_leader_retries_without_extra_start(recording_stack, monkeypatch):
    stack = recording_stack
    task = _prepare(stack)
    _ui(stack, SendCommand.Request.START_RECORD, task)
    manager = stack.service._data_manager
    finish = manager.finish_full_episode
    monkeypatch.setattr(manager, 'finish_full_episode', Mock(side_effect=OSError('archive failed')))
    stack.node.handle_joystick_trigger('right')
    worker = stack.service._finish_episode_thread
    if worker is not None:
        worker.join(3)
        assert not worker.is_alive()
    assert stack.node._recording_task_info == task
    assert not stack.node._recording_finishing
    assert stack.node._trigger_record_next_segment_index == 1
    monkeypatch.setattr(manager, 'finish_full_episode', finish)
    stack.node.handle_joystick_trigger('right')
    worker = stack.service._finish_episode_thread
    if worker is not None:
        worker.join(3)
        assert not worker.is_alive()
    assert stack.node._recording_task_info is None
    assert sum(request.command == RecordingCommand.Request.START for request in stack.requests) == 1
    assert all(request.command != RecordingCommand.Request.START_SEGMENT for request in stack.requests)


@pytest.mark.parametrize('start_channel,save_channel', [
    ('ui', 'ui'), ('leader', 'leader'), ('ui', 'leader'), ('leader', 'ui'),
    ('legacy', 'ui'), ('legacy', 'leader'), ('ui', 'legacy'), ('legacy', 'legacy'),
])
@pytest.mark.parametrize('runtime_state', ['running', 'paused', 'ready', 'unloaded', 'error', 'unknown'])
def test_ui_and_leader_share_storage_without_inference_commands(
        recording_stack, start_channel, save_channel, runtime_state):
    stack = recording_stack
    task = _prepare(stack)
    stack.node._inference_status_snapshot.update(runtime_state=runtime_state)
    stack.node.on_inference = runtime_state == 'running'
    _start(stack, start_channel, task)
    folder = Path(stack.service._data_manager._save_rosbag_path)
    assert folder.parent == stack.raw_root
    assert folder.name == 'Task_42_demo_MCAP'

    metadata = _save(stack, save_channel)

    assert metadata['task_instruction'] == 'pick original'
    assert metadata['robot_type'] == stack.node.robot_type
    assert metadata['episode_index'] == 0
    assert 'inference' not in metadata
    assert stack.client.calls == []
    assert stack.node.on_inference == (runtime_state == 'running')
    assert stack.bag.publish_action_event.call_args_list[0].args == ('start',)


@pytest.mark.parametrize('start_channel', ['ui', 'legacy'])
def test_inference_clear_and_settings_edit_preserve_active_recorder_and_metadata(
        recording_stack, start_channel):
    stack = recording_stack
    task = _prepare(stack)
    _start(stack, start_channel, task)
    manager = stack.service._data_manager
    original = deepcopy(manager._task_info)
    request_count = len(stack.requests)

    _ui(stack, SendCommand.Request.FINISH, TaskInfo(task_type='inference'))
    assert stack.client.disconnected.wait(3), 'Inference cleanup did not finish'
    stack.node._cache_ui_task_info(TaskInfo(task_type='inference',
        policy_id='lerobot:act', policy_path='/models/other',
        task_instruction=['edited instruction']), 'START_INFERENCE')

    assert stack.node.on_recording and stack.bag.active and manager.is_recording()
    assert stack.service._data_manager is manager
    assert manager._task_info == original
    assert len(stack.requests) == request_count
    stack.bag.stop_rosbag.assert_not_called()
    assert stack.client.calls == [stack.client.CMD_STOP, stack.client.CMD_UNLOAD]
    metadata = _save(stack, 'leader')
    assert metadata['task_instruction'] == 'pick original'
    assert 'inference' not in metadata


def test_leader_retries_failed_archive_without_starting_another_segment(recording_stack, monkeypatch):
    stack = recording_stack
    task = _prepare(stack)
    _start(stack, 'leader', task)
    manager = stack.service._data_manager
    finish = manager.finish_full_episode
    attempts = []

    def finish_after_failure():
        attempts.append(True)
        if len(attempts) == 1:
            raise OSError('Archive temporarily unavailable')
        return finish()

    monkeypatch.setattr(manager, 'finish_full_episode', finish_after_failure)
    stack.node.handle_joystick_trigger('right')
    thread = stack.service._finish_episode_thread
    if thread is not None:
        thread.join(3)
        assert not thread.is_alive()
    assert stack.node._recording_task_info == task
    assert stack.node._trigger_record_next_segment_index == 1
    assert not stack.node._recording_finishing
    starts = sum(r.command == RecordingCommand.Request.START_SEGMENT for r in stack.requests)
    stack.node.handle_joystick_trigger('right')
    thread = stack.service._finish_episode_thread
    if thread is not None:
        thread.join(3)
        assert not thread.is_alive()
    assert len(attempts) == 2
    assert sum(r.command == RecordingCommand.Request.START_SEGMENT for r in stack.requests) == starts
    assert stack.node._recording_task_info is None
