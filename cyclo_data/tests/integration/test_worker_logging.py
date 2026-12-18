"""Result delivery and parent logging with real local worker processes."""

import logging
import os
import pty
import subprocess
import sys
import time
from unittest.mock import Mock, patch

import pytest

if not hasattr(pytest.importorskip('interfaces.msg'), 'RecordingStatus'):
    pytest.skip('requires generated ROS interfaces', allow_module_level=True)

from cyclo_data.converter.pipeline_worker import Mp4ConversionWorker
from cyclo_data.hub.api_worker import HfApiWorker, _failure_detail
from cyclo_data.recorder.session_manager import DataManager


def _wait_result(worker):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        status = worker.check_task_status()
        if status['status'] in ('Failed', 'Success'):
            return status
        time.sleep(0.02)
    pytest.fail('No terminal result')


@pytest.fixture(autouse=True)
def offline_transfers(monkeypatch):
    # The download worker checks the snapshot size before starting the fake CLI.
    monkeypatch.setenv('HF_HUB_OFFLINE', '1')


def test_bag_discovery_only_reports_missing_inputs_when_no_episode_is_usable(tmp_path):
    discover = Mp4ConversionWorker._discover_raw_bags
    stale = tmp_path / '0_converted'
    stale.mkdir()
    (stale / 'old.mcap').touch()
    assert discover(tmp_path) == ([], '')
    episode = tmp_path / '0'
    episode.mkdir()
    metadata = episode / 'metadata.yaml'
    metadata.touch()
    assert discover(tmp_path) == ([], f'no .mcap or .db3 file beside {metadata}')
    (episode / '0.db3').touch()
    incomplete = tmp_path / '1'
    incomplete.mkdir()
    (incomplete / '1.mcap').touch()
    assert discover(tmp_path) == ([episode], '')


@pytest.mark.parametrize('worker_type', [Mp4ConversionWorker, HfApiWorker])
def test_failure_logged_once_by_parent(worker_type, tmp_path, monkeypatch):
    logger = Mock()
    handlers = list(logging.getLogger().handlers)
    worker = worker_type(logger=logger)
    assert logging.getLogger().handlers == handlers
    if worker_type is Mp4ConversionWorker:
        request = {'dataset_path': str(tmp_path / 'missing'), 'job_id': 'audit-42'}
        expected = [request['dataset_path'], 'job_id=audit-42', 'Stage 1/']
    else:
        (tmp_path / 'hf').symlink_to('/bin/false')
        monkeypatch.setenv('PATH', str(tmp_path))
        request = dict(mode='download', token='private-test-value', repo_id='audit/test',
                       repo_type='dataset', local_dir=str(tmp_path))
        expected = ['download', 'repo=audit/test', 'hf CLI exited with code 1']
    assert worker.start()
    try:
        assert worker.send_request(request)
        assert _wait_result(worker)['status'] == 'Failed'
        assert not worker.is_busy()
        assert worker.check_task_status()['status'] == 'Idle'
        logger.error.assert_called_once()
        message, = logger.error.call_args.args
        assert all(value in message for value in expected)
        assert 'private-test-value' not in message
    finally:
        worker.stop()


@pytest.mark.parametrize('worker_type', [Mp4ConversionWorker, HfApiWorker])
def test_dead_process_log_does_not_repeat_on_each_poll(worker_type):
    worker = worker_type(logger=Mock())
    worker.process = Mock(exitcode=-9)
    worker.process.is_alive.return_value = False
    for _ in range(5):
        assert worker.check_task_status()['status'] == 'Failed'
    worker.logger.error.assert_called_once()
    assert 'exitcode=-9' in worker.logger.error.call_args.args[0]


def test_hub_error_detail_never_echoes_http_response_or_url():
    exc = RuntimeError('Bearer private-token: https://example/path?signature=secret')
    exc.response = Mock(status_code=401)
    assert _failure_detail(exc) == 'RuntimeError (HTTP 401)'


def _offline_hub(*queues):
    # Install fakes in the child so no multiprocessing start mode can hit a real Hub.
    from cyclo_data.recorder import session_manager

    with patch.object(session_manager, 'HfApi') as api, patch.object(
            session_manager.DataManager, '_create_dataset_card', side_effect=OSError('private-error')):
        api.return_value.whoami.return_value = {'name': 'test'}
        api.return_value.create_tag.side_effect = PermissionError('private-url')
        api.return_value.delete_repo.side_effect = PermissionError('private-delete')
        api.return_value.upload_large_folder.side_effect = [None, RuntimeError('private-body')]
        HfApiWorker._worker_process_loop(*queues)


def test_hub_upload_warnings_do_not_replace_terminal_result(tmp_path):
    logger = Mock()
    worker = HfApiWorker(logger=logger)
    worker._worker_process_loop = _offline_hub
    assert worker.start()
    try:
        jobs = []
        for expected in ('Success', 'Failed'):
            assert worker.send_request(dict(mode='upload', repo_id='audit/test',
                                            repo_type='dataset', local_dir=str(tmp_path)))
            status = _wait_result(worker)
            jobs.append(status['job_id'])
            assert status['status'] == expected
            assert 'private-' not in status['message']
            assert not worker.is_busy() and worker.check_task_status()['status'] == 'Idle'
        warnings = [call.args[0] for call in logger.warning.call_args_list]
        assert len(warnings) == 3
        assert 'README.md creation failed: OSError' in warnings[0]
        assert 'v2.1 tag creation failed: PermissionError' in warnings[1]
        assert all(jobs) and jobs[0] != jobs[1]
        assert all(f'job_id={jobs[0]}' in warning for warning in warnings[:2])
        assert f'job_id={jobs[1]}' in warnings[2]
        logger.error.assert_called_once()
        assert f'job_id={jobs[1]}' in logger.error.call_args.args[0]
        assert 'private-' not in str(logger.mock_calls)
    finally:
        worker.stop()


def test_failed_delete_is_not_reported_as_success():
    worker = HfApiWorker(logger=Mock())
    worker._worker_process_loop = _offline_hub
    assert worker.start()
    try:
        assert worker.send_request(dict(mode='delete', repo_id='audit/test'))
        status = _wait_result(worker)
        assert status['status'] == 'Failed' and 'PermissionError' in status['message']
        assert f'job_id={worker.job_id}' in worker.logger.error.call_args.args[0]
        assert 'private-delete' not in str(worker.logger.mock_calls)
    finally:
        worker.stop()


@pytest.mark.parametrize('tracking', [False, True])
def test_cli_output_is_drained_without_logging_secrets(tmp_path, capsys, caplog, monkeypatch, tracking):
    from queue import Queue

    from cyclo_data.hub.transfer_progress import TransferProgress

    popen = subprocess.Popen
    updates = Queue() if tracking else None
    tracker = TransferProgress('rev', 10**9, 0, updates)
    monkeypatch.setattr(DataManager, '_progress_queue', updates)
    monkeypatch.setattr(TransferProgress, 'for_download', lambda *args: tracker)

    def fake_cli(cmd, **kwargs):
        assert cmd[:2] == ['hf', 'download']
        assert ('--revision' in cmd) == tracking
        # Interleave a large line and credentials with an in-place progress bar.
        script = ('import os; print("x" * 1048576); print(os.environ["HF_ENDPOINT"]); '
                  'print("\\r\\x1b[32mDownloading (incomplete total...): 25%|#| 250M/1G\\r", end=""); '
                  'print(os.environ["HF_TOKEN"])')
        return popen([sys.executable, '-c', script], **kwargs)

    caplog.set_level(logging.DEBUG)
    with patch.object(subprocess, 'Popen', fake_cli):
        result = DataManager.download_huggingface_repo(
            'audit/test', local_dir=tmp_path, token='private-token',
            endpoint='https://user:private-pass@example.invalid/?sig=private-key')
    assert result == str(tmp_path / 'audit/test')
    assert tracker.completed == (250_000_000 if tracking else 0)
    captured = capsys.readouterr()
    assert 'private-' not in captured.out + captured.err + caplog.text
    assert 'incomplete total' not in captured.out + captured.err + caplog.text


def test_cli_missing_closes_both_pty_descriptors(tmp_path, monkeypatch):
    monkeypatch.setenv('PATH', str(tmp_path))
    descriptors = pty.openpty()
    with patch.object(pty, 'openpty', return_value=descriptors):
        with pytest.raises(FileNotFoundError):
            DataManager.download_huggingface_repo('audit/test', local_dir=tmp_path)
    for fd in descriptors:
        with pytest.raises(OSError):
            os.fstat(fd)


def _offline_download(*queues):
    with patch('ctypes.CDLL', side_effect=OSError('private-system-path')):
        HfApiWorker._worker_process_loop(*queues)


def test_missing_libc_warning_reaches_parent_without_losing_download(tmp_path, monkeypatch):
    (tmp_path / 'hf').symlink_to('/bin/true')
    monkeypatch.setenv('PATH', str(tmp_path))
    worker = HfApiWorker(logger=Mock())
    worker._worker_process_loop = _offline_download
    assert worker.start()
    try:
        assert worker.send_request(dict(mode='download', repo_id='audit/test',
                                        repo_type='dataset', local_dir=str(tmp_path)))
        assert _wait_result(worker)['status'] == 'Success'
        worker.logger.warning.assert_called_once()
        warning = worker.logger.warning.call_args.args[0]
        assert 'PR_SET_PDEATHSIG' in warning and f'job_id={worker.job_id}' in warning
        assert 'private-' not in warning
    finally:
        worker.stop()


def test_hub_success_still_delivers_one_terminal_result(tmp_path, monkeypatch):
    (tmp_path / 'hf').symlink_to('/bin/true')
    monkeypatch.setenv('PATH', str(tmp_path))
    worker = HfApiWorker(logger=Mock())
    assert worker.start()
    try:
        assert worker.send_request(dict(mode='download', repo_id='audit/test',
                                        repo_type='dataset', local_dir=str(tmp_path)))
        status = _wait_result(worker)
        assert (status['status'], status['operation'], status['repo_id']) == (
            'Success', 'download', 'audit/test')
        assert worker.check_task_status()['status'] == 'Idle'
        worker.logger.error.assert_not_called()
    finally:
        worker.stop()
