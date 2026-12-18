from queue import Queue
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from cyclo_data.hub.transfer_progress import TransferProgress


@pytest.mark.parametrize('repo_type', ['model', 'dataset'])
def test_cached_and_parallel_files_do_not_change_the_denominator(tmp_path, repo_type):
    files = [
        SimpleNamespace(file_size=10**9, will_download=False, commit_hash='rev'),
        SimpleNamespace(file_size=9 * 10**9, will_download=True, commit_hash='rev'),
    ]
    updates = Queue()
    with patch('huggingface_hub.snapshot_download', create=True, return_value=files) as plan:
        tracker = TransferProgress.for_download(
            'a/b', repo_type, tmp_path, 'https://mirror', 'key', updates)
    plan.assert_called_once_with(repo_id='a/b', repo_type=repo_type, local_dir=tmp_path,
                                 endpoint='https://mirror', token='key', dry_run=True)
    assert tracker.revision == 'rev'
    assert updates.get_nowait() == {'message': 'Checking files and local cache...'}
    with patch('time.monotonic', side_effect=[0, 0.1, 2, 13]):
        tracker.publish()
        assert updates.get_nowait()['eta_seconds'] == -1
        tracker.read_line('Reconstructing (incomplete total...): 100%|###| 1.00GB / 1.00GB')
        tracker.publish()
        assert updates.empty()
        tracker.read_line('Reconstructing (incomplete total...): 22% 2.00G/9.00G [00:02<00:07, 1.00GB/s]')
        tracker.read_line('Fetching 2 files: 50%|## | 1/2')
        tracker.read_line('Downloading bytes: | 5.00GB')
        tracker.publish()
        assert updates.get_nowait() == {
            'transferred_bytes': 3 * 10**9, 'total_bytes': 10**10,
            'percentage': 30.0, 'bytes_per_second': 10**9, 'eta_seconds': 7}
        tracker.publish()
        assert updates.get_nowait()['eta_seconds'] == -1


@pytest.mark.parametrize('value,expected', [('920k', 920000), ('1.5M', 1500000), ('5.1G', 5 * 10**9)])
def test_legacy_units_and_rounding(value, expected):
    updates = Queue(maxsize=1)
    tracker = TransferProgress('rev', 5 * 10**9, 0, updates)
    tracker.read_line(f'Downloading (incomplete total...): 25%|###| {value}/12.2G')
    tracker.read_line('Downloading (incomplete total...): 0%|   | 0/24.5G')
    tracker.publish()
    status = updates.get_nowait()
    assert status['transferred_bytes'] == expected
    assert status['percentage'] < 100


def test_unsupported_dry_run_preserves_cli_download(tmp_path):
    updates = Queue()
    with patch('huggingface_hub.snapshot_download', create=True, side_effect=TypeError):
        assert TransferProgress.for_download('a/b', 'dataset', tmp_path, None, None, updates) is None
    assert updates.get_nowait() == {'message': 'Checking files and local cache...'}
    assert updates.get_nowait() == {'message': 'Downloading (total size unavailable)'}


def test_full_queue_is_non_blocking():
    updates = Queue(maxsize=1)
    updates.put_nowait({})
    TransferProgress('rev', 100, 0, updates).publish()


def test_small_config_does_not_produce_a_multi_day_eta():
    updates = Queue()
    tracker = TransferProgress('rev', 10**10, 0, updates)
    with patch('time.monotonic', side_effect=[0, 2]):
        tracker.publish()
        updates.get_nowait()
        tracker.read_line('Reconstructing (incomplete total...): 0% 1.02k/10.0G')
        tracker.publish()
    assert updates.get_nowait()['eta_seconds'] == -1


def test_upload_size_ignores_hub_cache_and_git(tmp_path):
    for name in ['data/video', 'README.md', '.git/index', 'nested/.cache/huggingface/file']:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b'12345')
    assert TransferProgress.for_upload(tmp_path, Queue()).total == 10
    assert TransferProgress.for_upload(tmp_path, None) is None


def test_upload_report_does_not_count_hashing_or_add_overlapping_stages():
    updates = Queue()
    tracker = TransferProgress(None, 10**10, 0, updates)
    tracker.upload_report('Files: hashed 9/9 (10.0G/10.0G) | pre-uploaded: 4/8 (3.5G/10.0G)'
                          ' | committed: 3/9 (2.1G/10.0G)', {'current': 4, 'total': 9})
    status = updates.get_nowait()
    assert status['current'] == 4 and status['total'] == 9
    assert status['transferred_bytes'] == 3500000000
    assert status['percentage'] == 35


def test_streaming_upload_tracks_total_not_rate_or_file_count():
    from io import StringIO
    from cyclo_data.hub.transfer_progress import UploadProgressStream

    updates = Queue()
    tracker = TransferProgress(None, 10**10, 0, updates)
    output = StringIO()
    stream = UploadProgressStream(output, tracker)
    assert stream.isatty()
    with patch('time.monotonic', side_effect=[0, 2, 14]):
        tracker.publish()
        assert updates.get_nowait()['eta_seconds'] == -1
        stream.write('\r\033[K  Preparing   ███  1,200 / 1,200 ✓\n')
        stream.write('\r\033[K  Uploading   █░░  5 / 1,200 files  2.00GB · 200MB/s\n')
        status = updates.get_nowait()
        assert status['transferred_bytes'] == 2 * 10**9
        assert status['percentage'] == 20
        assert status['bytes_per_second'] == 10**9
        assert status['eta_seconds'] == 8
        stream.write('  Uploading   █░░  5 / 1,200 files  1.00GB/s\n')
        assert updates.get_nowait()['eta_seconds'] == -1
    assert 'Preparing' in output.getvalue()
