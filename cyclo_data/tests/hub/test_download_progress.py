from queue import Queue
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from cyclo_data.hub.download_progress import ModelDownloadProgress


def test_cached_and_parallel_files_do_not_change_the_denominator(tmp_path):
    files = [
        SimpleNamespace(file_size=10**9, will_download=False, commit_hash='rev'),
        SimpleNamespace(file_size=9 * 10**9, will_download=True, commit_hash='rev'),
    ]
    updates = Queue()
    with patch('huggingface_hub.snapshot_download', create=True, return_value=files) as plan:
        tracker = ModelDownloadProgress.prepare('a/b', tmp_path, 'https://mirror', 'key', updates)
    plan.assert_called_once_with(repo_id='a/b', repo_type='model', local_dir=tmp_path,
                                 endpoint='https://mirror', token='key', dry_run=True)
    assert tracker.revision == 'rev'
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
            'downloaded_bytes': 3 * 10**9, 'total_bytes': 10**10,
            'percentage': 30.0, 'bytes_per_second': 10**9, 'eta_seconds': 7}
        tracker.publish()
        assert updates.get_nowait()['eta_seconds'] == -1


@pytest.mark.parametrize('value,expected', [('920k', 920000), ('1.5M', 1500000), ('5.1G', 5 * 10**9)])
def test_legacy_units_and_rounding(value, expected):
    updates = Queue(maxsize=1)
    tracker = ModelDownloadProgress('rev', 5 * 10**9, 0, updates)
    tracker.read_line(f'Downloading (incomplete total...): 25%|###| {value}/12.2G')
    tracker.read_line('Downloading (incomplete total...): 0%|   | 0/24.5G')
    tracker.publish()
    status = updates.get_nowait()
    assert status['downloaded_bytes'] == expected
    assert status['percentage'] < 100


def test_unsupported_dry_run_preserves_cli_download(tmp_path):
    with patch('huggingface_hub.snapshot_download', create=True, side_effect=TypeError):
        assert ModelDownloadProgress.prepare('a/b', tmp_path, None, None, Queue()) is None


def test_full_queue_is_non_blocking():
    updates = Queue(maxsize=1)
    updates.put_nowait({})
    ModelDownloadProgress('rev', 100, 0, updates).publish()


def test_small_config_does_not_produce_a_multi_day_eta():
    updates = Queue()
    tracker = ModelDownloadProgress('rev', 10**10, 0, updates)
    with patch('time.monotonic', side_effect=[0, 2]):
        tracker.publish()
        updates.get_nowait()
        tracker.read_line('Reconstructing (incomplete total...): 0% 1.02k/10.0G')
        tracker.publish()
    assert updates.get_nowait()['eta_seconds'] == -1
