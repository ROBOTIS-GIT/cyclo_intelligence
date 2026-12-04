"""Receipt recovery and ownership of the independent inference writer."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from interfaces.msg import TaskInfo
from interfaces.srv import RecordingCommand
from orchestrator.internal.communication.cyclo_data_client import CallResult
from orchestrator.internal.communication.inference_recording import InferenceRecording

Req = RecordingCommand.Request


def result(*, success=True, unknown=False, archive='', receipt='receipt'):
    return CallResult(success, 'test response',
                      None if unknown else SimpleNamespace(success=success, archive_state=archive),
                      request_id=receipt, outcome_unknown=unknown)


@pytest.fixture
def recorder():
    client = Mock()
    client.send_recording_command.return_value = result()
    client.query_recording_result.return_value = result()
    return InferenceRecording(client)


def start(recorder, owner, task=None):
    return recorder.start(owner, task or TaskInfo(task_num='1', task_name='test'),
                          robot_type='test', topics=['/state'], urdf_path='')


def test_task_and_topics_are_frozen_and_subtasks_not_copied(recorder):
    task = TaskInfo(task_num='1', task_name='manual', subtask_instruction=['one', 'two'])
    owner = object()
    assert start(recorder, owner, task)
    task.task_name = 'edited'
    recorder.save(owner)
    args = recorder._data.send_recording_command.call_args.kwargs
    assert args['task_info'].task_name == 'manual'
    assert args['task_info'].subtask_instruction == []
    assert args['task_info'].record_inference_mode
    assert not task.record_inference_mode
    assert args['inference'] is True


@pytest.mark.parametrize('accepted', [False, True])
def test_unknown_start_is_queried_not_replayed(recorder, accepted):
    owner = object()
    recorder._data.send_recording_command.return_value = result(success=False, unknown=True)
    with pytest.raises(ValueError):
        start(recorder, owner)
    assert recorder.busy
    recorder._data.query_recording_result.return_value = result(success=accepted)
    recorder._data.send_recording_command.return_value = result(archive='completed')
    if accepted:
        recorder.save(owner)
        assert recorder._data.send_recording_command.call_args.args == (Req.FINISH,)
    else:
        with pytest.raises(ValueError):
            recorder.save(owner)
        assert recorder._data.send_recording_command.call_count == 1
    assert not recorder.busy
    recorder._data.query_recording_result.assert_called_with('receipt', inference=True)


def test_unknown_finish_and_pending_archive_never_repeat_save(recorder):
    owner = object()
    start(recorder, owner)
    recorder._data.send_recording_command.return_value = result(success=False, unknown=True)
    with pytest.raises(ValueError):
        recorder.save(owner)
    for _ in range(3):
        recorder._data.query_recording_result.return_value = result(success=False, unknown=True)
        with pytest.raises(ValueError):
            recorder.save(owner)
    assert recorder._data.send_recording_command.call_count == 2
    recorder._data.query_recording_result.return_value = result(archive='pending')
    recorder.save(owner)
    assert not recorder.ready_for_start()
    recorder._data.query_recording_result.return_value = result(archive='completed')
    recorder.save(owner)
    recorder.save(owner)
    assert not recorder.busy
    assert recorder._data.send_recording_command.call_count == 2


def test_archive_failure_retries_only_archive_not_segment_stop(recorder):
    owner = object()
    start(recorder, owner)
    recorder._data.send_recording_command.return_value = result(archive='failed')
    recorder.save(owner)
    with pytest.raises(ValueError, match='retry Inference Stop'):
        recorder.ready_for_start()
    with pytest.raises(ValueError):
        start(recorder, owner)
    recorder._data.send_recording_command.return_value = result(archive='completed')
    recorder.save(owner)
    assert [call.args[0] for call in recorder._data.send_recording_command.call_args_list] == [
        Req.START_SEGMENT, Req.FINISH, Req.FINISH_EPISODE]
    assert not recorder.busy


def test_other_model_cannot_own_or_save_existing_recording(recorder):
    owner, stranger = object(), object()
    start(recorder, owner)
    recorder.save(stranger)
    assert not start(recorder, owner)
    with pytest.raises(ValueError, match='previous inference recording'):
        start(recorder, stranger)
    assert recorder._data.send_recording_command.call_count == 1
    assert recorder.owner is owner


def test_detached_archive_completes_without_another_ui_command(recorder):
    owner = object()
    start(recorder, owner)
    recorder._data.send_recording_command.return_value = result(archive='pending')
    recorder.save(owner)
    recorder.detach(owner)
    assert recorder.owner is None and recorder.busy
    recorder._data.query_recording_result.return_value = result(archive='completed')
    assert recorder.poll() == ''
    assert not recorder.busy
    assert recorder._data.send_recording_command.call_count == 2


@pytest.mark.parametrize('recover_with_start', [False, True])
def test_failed_archive_after_clear_can_recover(recorder, recover_with_start):
    owner, next_owner = object(), object()
    start(recorder, owner)
    recorder._data.send_recording_command.return_value = result(archive='pending')
    recorder.save(owner)
    recorder.detach(owner)
    recorder._data.query_recording_result.return_value = result(archive='failed')
    assert 'save failed' in recorder.poll()
    assert recorder.busy
    recorder._data.send_recording_command.return_value = result(archive='completed')
    if recover_with_start:
        assert start(recorder, next_owner)
        assert recorder.owner is next_owner
    else:
        recorder.save(None)
        assert not recorder.busy
    commands = [call.args[0] for call in recorder._data.send_recording_command.call_args_list]
    assert commands[:3] == [Req.START_SEGMENT, Req.FINISH, Req.FINISH_EPISODE]
    retry = recorder._data.send_recording_command.call_args_list[2].kwargs
    assert retry['robot_type'] == 'test'
    assert retry['task_info'].task_num == '1'


def test_detach_rejects_active_or_unconfirmed_capture(recorder):
    owner = object()
    start(recorder, owner)
    with pytest.raises(ValueError, match='STOP is not confirmed'):
        recorder.detach(owner)
    recorder._data.send_recording_command.return_value = result(success=False, unknown=True)
    with pytest.raises(ValueError):
        recorder.save(owner)
    with pytest.raises(ValueError, match='STOP is not confirmed'):
        recorder.detach(owner)
    assert recorder.owner is owner


def test_poll_does_not_replay_an_unknown_command(recorder):
    owner = object()
    recorder._data.send_recording_command.return_value = result(success=False, unknown=True)
    with pytest.raises(ValueError):
        start(recorder, owner)
    recorder._data.query_recording_result.return_value = result(success=False, unknown=True)
    for _ in range(5):
        assert recorder.poll()
    assert recorder._data.send_recording_command.call_count == 1
    assert recorder.busy


@pytest.mark.parametrize('repeat', range(5))
def test_concurrent_save_submits_one_finish(recorder, repeat):
    owner = object()
    start(recorder, owner)
    recorder._data.send_recording_command.return_value = result(archive='pending')
    recorder._data.query_recording_result.return_value = result(archive='pending')
    barrier = Barrier(4)
    def save():
        barrier.wait()
        recorder.save(owner)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for future in [pool.submit(save) for _ in range(4)]:
            future.result(timeout=3)
    assert recorder._data.send_recording_command.call_count == 2
    assert recorder.busy
