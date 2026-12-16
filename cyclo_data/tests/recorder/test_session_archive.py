from __future__ import annotations

import json
import os
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys
import threading
import pytest

import yaml


_REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO_ROOT / "cyclo_data"))
sys.path.insert(0, str(_REPO_ROOT / "orchestrator"))
import cyclo_data  # noqa: E402
import cyclo_data.converter  # noqa: E402
import cyclo_data.hub  # noqa: E402


def _stub_module(name: str, **attrs) -> None:
    if name in sys.modules:
        return
    parts = name.split(".")
    for idx in range(1, len(parts)):
        parent = ".".join(parts[:idx])
        sys.modules.setdefault(parent, ModuleType(parent))
    module = ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules[name] = module


class _Dummy:
    def __init__(self, *args, **kwargs):
        pass


_stub_module("huggingface_hub", HfApi=_Dummy)
_stub_module("interfaces.msg", RecordingStatus=_Dummy)
_stub_module(
    "cyclo_data.hub.progress_tracker",
    HuggingFaceLogCapture=_Dummy,
    HuggingFaceProgressTqdm=_Dummy,
)
_stub_module("psutil", cpu_percent=lambda interval=None: 0.0)

from cyclo_data.recorder.session_manager import DataManager  # noqa: E402


class _VanishingPath:
    def is_file(self):
        return True

    def stat(self):
        raise FileNotFoundError("removed during scan")


def _make_manager(root: Path, *, subtask_total: int = 2) -> DataManager:
    manager = DataManager.__new__(DataManager)
    manager._save_rosbag_path = str(root)
    manager._segmented_storage_mode = True
    manager._physical_segment_total = subtask_total
    manager._subtask_mode = subtask_total > 1
    manager._main_task_instruction = "main instruction"
    manager._subtask_instructions = [
        f"subtask {idx}" for idx in range(subtask_total)
    ]
    manager._task_info = SimpleNamespace(task_num="1234", task_name="archive test")
    manager._robot_type = "test_robot"
    manager._state_lock = threading.Lock()
    manager._saved_subtasks_cache = {}
    return manager


def test_inference_save_repo_name_uses_model_metadata(monkeypatch, tmp_path):
    monkeypatch.setattr('cyclo_data.recorder.session_manager.RECORDING_ROOT', tmp_path)
    monkeypatch.setattr(
        "cyclo_data.recorder.session_manager.time.strftime",
        lambda fmt, tm: "260622_1214",
    )
    task_info = SimpleNamespace(task_num="", task_name="", task_type="inference",
                                policy_path="/models/Peanut_Model")

    repo_name = DataManager._make_save_repo_name(tmp_path, task_info)

    assert repo_name == "260622_1214_Peanut_Model"
    assert task_info.task_num == repo_name
    assert (tmp_path / repo_name).is_dir()
    assert task_info.task_name == "inference"


def test_inference_save_repo_name_avoids_existing_timestamp(monkeypatch, tmp_path):
    monkeypatch.setattr('cyclo_data.recorder.session_manager.RECORDING_ROOT', tmp_path)
    monkeypatch.setattr(
        "cyclo_data.recorder.session_manager.time.strftime",
        lambda fmt, tm: "260622_1214",
    )
    (tmp_path / "260622_1214_Peanut_Model").mkdir()
    task_info = SimpleNamespace(task_num="", task_name="", task_type="inference",
                                policy_path="/models/Peanut_Model")

    repo_name = DataManager._make_save_repo_name(tmp_path, task_info)

    assert repo_name == "260622_1214_Peanut_Model_02"
    assert task_info.task_num == repo_name
    assert task_info.task_name == "inference"


@pytest.mark.parametrize(('session', 'folder'), [
    ('existing', 'Task_existing_inference_MCAP'),
    ('260622_1214_Peanut_Model', '260622_1214_Peanut_Model'),
])
def test_inference_explicit_id_keeps_destination(tmp_path, session, folder):
    info = SimpleNamespace(task_type='inference', task_num=session, task_name='ignored')
    assert DataManager._make_save_repo_name(tmp_path, info) == folder
    assert info.task_num == session


def test_record_folder_naming_is_unchanged(tmp_path):
    info = SimpleNamespace(task_type='record', task_num='123', task_name='peanut')
    assert DataManager._make_save_repo_name(tmp_path, info) == 'Task_123_peanut_MCAP'


def test_linked_recording_folder_uses_record_task_without_mutating_metadata(tmp_path):
    info = SimpleNamespace(task_type='record', task_num='123', task_name='peanut',
                           record_inference_mode=True)
    original = vars(info).copy()
    assert DataManager._make_save_repo_name(tmp_path, info) == 'Task_123_peanut_inference_MCAP'
    assert vars(info) == original
    info.record_inference_mode = False
    assert DataManager._make_save_repo_name(tmp_path, info) == 'Task_123_peanut_MCAP'


@pytest.mark.parametrize('task_type', ['inference', 'record'])
def test_only_record_sessions_search_for_resumable_subtasks(monkeypatch, tmp_path, task_type):
    from unittest.mock import Mock

    monkeypatch.setattr('cyclo_data.recorder.session_manager.RECORDING_ROOT', tmp_path)
    monkeypatch.setattr('cyclo_data.recorder.session_manager.CPUChecker', _Dummy)
    monkeypatch.setattr(DataManager, '_find_next_episode_number', lambda self, entries: 9)
    resume = Mock(return_value=(3, 0))
    monkeypatch.setattr(DataManager, '_find_next_subtask_position', resume)
    manager = DataManager(tmp_path, 'test_robot', SimpleNamespace(
        task_type=task_type, task_num='existing', task_name='test',
        task_instruction=['pick'], subtask_instruction=[],
    ))

    if task_type == 'inference':
        resume.assert_not_called()
        assert manager._current_full_episode_index == 9
    else:
        resume.assert_called_once_with([])
        assert manager._current_full_episode_index == 3
    assert manager._current_subtask_index == 0


def test_converter_is_optional_and_initialized_once_per_session(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from unittest.mock import Mock

    module = 'cyclo_data.converter.orchestrator'
    monkeypatch.setitem(sys.modules, module, None)
    monkeypatch.setattr('cyclo_data.recorder.session_manager.RECORDING_ROOT', tmp_path)
    monkeypatch.setattr('cyclo_data.recorder.session_manager.CPUChecker', _Dummy)
    info = SimpleNamespace(task_type='record', task_num='1', task_name='test',
                           task_instruction=['pick'], subtask_instruction=[])
    manager = DataManager(tmp_path, 'test_robot', info)
    with pytest.raises(ModuleNotFoundError):
        _ = manager.data_converter

    factory = Mock(side_effect=object)
    monkeypatch.setitem(sys.modules, module, SimpleNamespace(DataConverter=factory))
    start = threading.Barrier(4)

    def first_access(_):
        start.wait(timeout=5)
        return manager.data_converter

    with ThreadPoolExecutor(max_workers=4) as pool:
        instances = list(pool.map(first_access, range(4)))
    assert all(instance is manager.data_converter for instance in instances)
    factory.assert_called_once_with()
    other = DataManager(tmp_path, 'test_robot', info)
    assert other.data_converter is not manager.data_converter
    manager.data_converter = None
    assert manager.data_converter is None
    assert factory.call_count == 2


def test_inference_skips_empty_and_incomplete_episode_slots(tmp_path):
    manager = _make_manager(tmp_path, subtask_total=1)
    manager._task_info.task_type = 'inference'
    (tmp_path / '3').mkdir()
    (tmp_path / '8').mkdir()
    (tmp_path / '8/incomplete.mcap.tmp').write_bytes(b'partial')
    assert manager._find_next_episode_number() == 9


def test_task_scan_prunes_only_excluded_subtrees(tmp_path, monkeypatch):
    root = tmp_path / "task_converted"  # The task's own name is not an exclusion.
    manager = _make_manager(root)
    keep = root / "2" / "segments" / "0"
    keep.mkdir(parents=True)
    (keep / "episode_info.json").write_text('{"episode_index":2}')
    excluded = set()
    for name in ("old_converted", "_stitched_subtasks", ".legacy_subtask_migration_tmp",
                 ".subtasks_archive"):
        folder = root / "2" / name
        excluded.add(folder)
        (folder / "nested").mkdir(parents=True)
        (folder / "nested" / "episode_info.json").write_text('{"episode_index":999}')
    (root / "cycle").symlink_to(root, target_is_directory=True)
    linked = root / "3"
    linked.mkdir()
    (linked / "episode_info.json").symlink_to(keep / "episode_info.json")
    visited = []
    scan = os.scandir

    def tracked_scan(path):
        visited.append(Path(path))
        return scan(path)

    monkeypatch.setattr(os, "scandir", tracked_scan)
    entries = manager._collect_episode_info_entries()
    assert dict(entries) == {keep: {"episode_index": 2}, linked: {"episode_index": 2}}
    assert not excluded.intersection(visited)
    assert root / "cycle" not in visited
    assert manager._find_next_episode_number(entries) == 4
    assert visited.count(keep) == 1


def test_mcap_in_excluded_tree_reserves_slot_but_excluded_manifest_does_not(tmp_path):
    manager = _make_manager(tmp_path)
    hidden = tmp_path / "6" / ".subtasks_archive"
    hidden.mkdir(parents=True)
    (hidden / "episode_info.json").write_text('{"episode_index":10}')
    assert manager._find_next_episode_number() == 0
    (hidden / "partial.mcap").touch()
    assert manager._find_next_episode_number() == 7


@pytest.mark.parametrize("task_type", ["record", "inference"])
def test_failed_cursor_scan_never_selects_episode_zero(tmp_path, monkeypatch, task_type):
    manager = _make_manager(tmp_path)
    manager._task_info.task_type = task_type
    occupied = tmp_path / "0"
    occupied.mkdir()
    segment = occupied / "existing.mcap"
    segment.write_bytes(b"captured")

    def denied(path):
        raise PermissionError("task cannot be listed")

    monkeypatch.setattr(os, "scandir", denied)
    with pytest.raises(PermissionError):
        manager._find_next_episode_number([])
    with pytest.raises(PermissionError):
        manager._collect_episode_info_entries()
    assert segment.read_bytes() == b"captured"


def test_failed_inference_archive_does_not_advance_episode_cursor(tmp_path):
    manager = _make_manager(tmp_path, subtask_total=1)
    manager._task_info.task_type = 'inference'
    manager._current_full_episode_index = 4
    with pytest.raises(RuntimeError, match='did not produce'):
        manager.finish_full_episode()
    assert manager._current_full_episode_index == 4


def test_inference_archive_preserves_provenance_and_retries_cleanup(tmp_path, monkeypatch):
    import shutil
    manager = _make_manager(tmp_path, subtask_total=1)
    manager._task_info.task_type = 'inference'
    segment = _write_segment(tmp_path, full_idx=0, subtask_idx=0, subtask_total=1)
    info = json.loads((segment / 'episode_info.json').read_text())
    info['inference'] = {'policy_id': 'lerobot:act', 'policy_path': '/models/a', 'task_instruction': ['pick']}
    (segment / 'episode_info.json').write_text(json.dumps(info))
    original = shutil.rmtree
    def fail_cleanup(path, **kwargs):
        if Path(path).name == 'segments':
            raise PermissionError('cleanup denied')
        return original(path, **kwargs)
    monkeypatch.setattr(shutil, 'rmtree', fail_cleanup)
    with pytest.raises(PermissionError):
        manager._archive_full_episode(0)
    summary = json.loads((tmp_path / '0/episode_info.json').read_text())
    assert summary['inference'] == info['inference']
    monkeypatch.setattr(shutil, 'rmtree', original)
    manager._archive_full_episode(0)
    assert not (tmp_path / '0/segments').exists()
    assert json.loads((tmp_path / '0/episode_info.json').read_text()) == summary


def test_inference_archive_retries_partial_split_mcap_move(tmp_path, monkeypatch):
    manager = _make_manager(tmp_path, subtask_total=1)
    manager._task_info.task_type = 'inference'
    segment = _write_segment(tmp_path, full_idx=0, subtask_idx=0, subtask_total=1, with_video=False)
    meta = yaml.safe_load((segment / 'metadata.yaml').read_text())
    bag = meta['rosbag2_bagfile_information']
    bag['relative_file_paths'].append('second.mcap')
    bag['files'].append({**bag['files'][0], 'path': 'second.mcap'})
    (segment / 'second.mcap').write_bytes(b'second')
    (segment / 'metadata.yaml').write_text(yaml.safe_dump(meta))
    original = manager._move_file
    def fail_second(src, dst):
        if Path(src).name == 'second.mcap':
            raise OSError('disk full')
        return original(src, dst)
    monkeypatch.setattr(manager, '_move_file', fail_second)
    with pytest.raises(OSError, match='disk full'):
        manager._archive_full_episode(0)
    info_path = segment / "episode_info.json"
    info = json.loads(info_path.read_text())
    info["inference"] = {"policy_id": "retry-metadata"}
    info_path.write_text(json.dumps(info))
    monkeypatch.setattr(manager, '_move_file', original)
    out = manager._archive_full_episode(0)
    assert json.loads((out / "episode_info.json").read_text())["inference"] == info["inference"]
    assert (out / '0_0_0.mcap').read_bytes() == b'mcap-0'
    assert (out / '0_0_1.mcap').read_bytes() == b'second'


def _write_segment(
    root: Path,
    *,
    full_idx: int,
    subtask_idx: int,
    subtask_total: int,
    with_video: bool = True,
    subtask_instruction: str | None = None,
) -> Path:
    segment = root / str(full_idx) / "segments" / str(subtask_idx)
    segment.mkdir(parents=True, exist_ok=True)
    (segment / f"segment_{subtask_idx}.mcap").write_bytes(
        f"mcap-{subtask_idx}".encode()
    )
    start_ns = 1_000_000_000 + subtask_idx * 100_000_000
    duration_ns = 50_000_000
    metadata = {
        "rosbag2_bagfile_information": {
            "version": 9,
            "storage_identifier": "mcap",
            "duration": {"nanoseconds": duration_ns},
            "starting_time": {"nanoseconds_since_epoch": start_ns},
            "message_count": 3,
            "topics_with_message_count": [
                {
                    "topic_metadata": {
                        "name": "/joint_states",
                        "type": "sensor_msgs/msg/JointState",
                        "serialization_format": "cdr",
                        "offered_qos_profiles": "",
                    },
                    "message_count": 3,
                }
            ],
            "compression_format": "",
            "compression_mode": "",
            "relative_file_paths": [f"segment_{subtask_idx}.mcap"],
            "files": [
                {
                    "path": f"segment_{subtask_idx}.mcap",
                    "starting_time": {"nanoseconds_since_epoch": start_ns},
                    "duration": {"nanoseconds": duration_ns},
                    "message_count": 3,
                }
            ],
            "custom_data": None,
            "ros_distro": "jazzy",
        }
    }
    (segment / "metadata.yaml").write_text(
        yaml.safe_dump(metadata, sort_keys=False),
        encoding="utf-8",
    )
    info = {
        "recording_mode": "subtask" if subtask_total > 1 else "single_segment",
        "full_episode_index": full_idx,
        "subtask_index": subtask_idx,
        "subtask_total": subtask_total,
        "episode_index": subtask_idx,
        "subtask_instruction": subtask_instruction or f"subtask {subtask_idx}",
    }
    if with_video:
        videos = segment / "videos"
        videos.mkdir()
        (videos / "cam0.mp4").write_bytes(b"raw-mjpeg")
        (videos / "cam0_timestamps.parquet").write_bytes(b"timestamps")
        info["video_stats"] = {"cam0": {"frames_written": 1}}
    (segment / "episode_info.json").write_text(json.dumps(info, indent=2))
    return segment


def test_file_size_if_present_ignores_concurrent_removal():
    assert DataManager._file_size_if_present(_VanishingPath()) == 0


@pytest.mark.parametrize("legacy", [False, True])
def test_archive_orders_segments_by_metadata_and_preserves_payloads(tmp_path, monkeypatch, legacy):
    manager = _make_manager(tmp_path, subtask_total=8)
    for i in reversed(range(8)):
        segment = _write_segment(tmp_path, full_idx=0, subtask_idx=i, subtask_total=8)
        if legacy:
            segment.rename(tmp_path / str(100 - i))
    if legacy:
        (tmp_path / "0" / "segments").rmdir()
    reads = []
    read_info = DataManager._read_episode_info

    def counted_read(path):
        reads.append(path)
        return read_info(path)

    monkeypatch.setattr(DataManager, "_read_episode_info", staticmethod(counted_read))
    out = manager._archive_full_episode(0)
    if not legacy:
        assert len(set(reads)) == len(reads) == 8
    summary = json.loads((out / "episode_info.json").read_text())
    assert [s["sub_task_instruction"] for s in summary["segments"]] == [
        f"subtask {i}" for i in range(8)]
    for i in range(8):
        assert (out / f"0_{i}.mcap").read_bytes() == f"mcap-{i}".encode()


def test_archive_moves_segmented_files_and_marks_pending(tmp_path):
    root = tmp_path / "Task_1234_archive_MCAP"
    manager = _make_manager(root, subtask_total=2)
    first = _write_segment(root, full_idx=0, subtask_idx=0, subtask_total=2)
    second = _write_segment(root, full_idx=0, subtask_idx=1, subtask_total=2)

    out = manager._archive_full_episode(0)

    assert out == root / "0"
    assert (out / "0_0.mcap").read_bytes() == b"mcap-0"
    assert (out / "0_1.mcap").read_bytes() == b"mcap-1"
    assert not (first / "segment_0.mcap").exists()
    assert not (second / "segment_1.mcap").exists()
    assert not (out / "segments").exists()
    assert (out / "videos" / "0_0" / "cam0.mp4").read_bytes() == b"raw-mjpeg"
    assert (out / "videos" / "0_0" / "cam0_timestamps.parquet").read_bytes() == (
        b"timestamps"
    )

    info = json.loads((out / "episode_info.json").read_text())
    assert info["transcoding_status"] == "pending"


def test_archive_marks_episode_without_videos_not_required(tmp_path):
    root = tmp_path / "Task_1234_archive_MCAP"
    manager = _make_manager(root, subtask_total=1)
    _write_segment(
        root,
        full_idx=0,
        subtask_idx=0,
        subtask_total=1,
        with_video=False,
    )

    out = manager._archive_full_episode(0)

    assert out == root / "0"
    assert not (out / "segments").exists()
    info = json.loads((out / "episode_info.json").read_text())
    assert info["transcoding_status"] == "not_required"


def test_archive_preserves_pending_raw_spool(tmp_path):
    root = tmp_path / "Task_1234_archive_MCAP"
    manager = _make_manager(root, subtask_total=1)
    segment = _write_segment(
        root,
        full_idx=0,
        subtask_idx=0,
        subtask_total=1,
        with_video=False,
    )
    videos = segment / "videos"
    videos.mkdir()
    (videos / "cam0.mjpeg.tmp").write_bytes(b"raw-spool")
    (videos / "cam0_timestamps.parquet").write_bytes(b"timestamps")
    (videos / "cam0_recorder_stats.json").write_text(
        json.dumps({"frames_written": 1, "remux_status": "pending"}),
        encoding="utf-8",
    )
    info_path = segment / "episode_info.json"
    info = json.loads(info_path.read_text())
    info["video_stats"] = {"cam0": {"frames_written": 1, "remux_status": "pending"}}
    info["transcoding_status"] = "pending"
    info["video_remux_status"] = "pending"
    info_path.write_text(json.dumps(info, indent=2))

    out = manager._archive_full_episode(0)

    assert not (out / "segments").exists()
    archived_video_dir = out / "videos" / "0_0"
    assert (archived_video_dir / "cam0.mjpeg.tmp").read_bytes() == b"raw-spool"
    assert (archived_video_dir / "cam0_timestamps.parquet").read_bytes() == (
        b"timestamps"
    )
    assert (archived_video_dir / "cam0_recorder_stats.json").exists()
    summary = json.loads((out / "episode_info.json").read_text())
    assert summary["transcoding_status"] == "pending"
    assert summary["video_remux_status"] == "pending"


def test_discard_current_full_episode_removes_all_saved_subtasks(tmp_path):
    root = tmp_path / "Task_1234_archive_MCAP"
    manager = _make_manager(root, subtask_total=2)
    manager._current_full_episode_index = 0
    manager._current_subtask_index = 1
    manager._current_scenario_number = 1
    manager._record_episode_count = 2
    _write_segment(root, full_idx=0, subtask_idx=0, subtask_total=2)
    _write_segment(root, full_idx=0, subtask_idx=1, subtask_total=2)

    deleted = manager.discard_current_full_episode()

    assert deleted == 2
    assert not (root / "0").exists()
    assert manager._current_subtask_index == 0
    assert manager._current_scenario_number == 0


def test_discard_full_episode_deletes_requested_episode_without_cursor_drift(tmp_path):
    root = tmp_path / "Task_1234_archive_MCAP"
    manager = _make_manager(root, subtask_total=2)
    manager._current_full_episode_index = 1
    manager._current_subtask_index = 1
    manager._current_scenario_number = 1
    manager._record_episode_count = 3
    _write_segment(root, full_idx=0, subtask_idx=0, subtask_total=2)
    _write_segment(root, full_idx=0, subtask_idx=1, subtask_total=2)
    _write_segment(root, full_idx=1, subtask_idx=0, subtask_total=2)

    deleted = manager.discard_full_episode(0)

    assert deleted == 2
    assert not (root / "0").exists()
    assert (root / "1").exists()
    assert manager._current_full_episode_index == 1
    assert manager._current_subtask_index == 1
    assert manager._current_scenario_number == 1


@pytest.mark.parametrize('sibling', ['incomplete', 'invalid_manifest', 'valid', 'none'])
def test_discard_one_subtask_never_sweeps_other_data(tmp_path, sibling):
    manager = _make_manager(tmp_path)
    manager._current_full_episode_index = 0
    selected = _write_segment(tmp_path, full_idx=0, subtask_idx=0, subtask_total=2)
    if sibling != 'none':
        other = _write_segment(tmp_path, full_idx=0, subtask_idx=1, subtask_total=2)
        manifest = other / 'episode_info.json'
        if sibling == 'incomplete':
            manifest.unlink()
        elif sibling == 'invalid_manifest':
            manifest.write_text('{')
        before = {p: p.read_bytes() for p in other.rglob('*') if p.is_file()}
    assert manager.discard_saved_subtask(0) == 1
    assert not selected.exists()
    if sibling == 'none':
        assert not (tmp_path / '0').exists()
    else:
        assert all(p.read_bytes() == data for p, data in before.items())


@pytest.mark.parametrize('full', [True, False])
def test_discard_rejects_symlinked_segments_without_touching_target(tmp_path, full):
    root = tmp_path / 'task'
    manager = _make_manager(root)
    manager._current_full_episode_index = 0
    other = _write_segment(tmp_path / 'outside', full_idx=0, subtask_idx=0, subtask_total=1)
    (root / '0').mkdir(parents=True)
    (root / '0/segments').symlink_to(other.parent, target_is_directory=True)
    with pytest.raises(ValueError, match='Symlink'):
        (manager.discard_full_episode if full else manager.discard_saved_subtask)(0)
    assert (other / 'segment_0.mcap').read_bytes() == b'mcap-0'


def test_discard_flat_episode_uses_metadata_not_numeric_name(tmp_path):
    root = tmp_path / 'task'
    root.mkdir()
    for raw, full in [(0, 2), (1, 0)]:
        segment = _write_segment(tmp_path / 'source', full_idx=full, subtask_idx=0, subtask_total=2)
        segment.rename(root / str(raw))
    manager = _make_manager(root)
    manager._current_full_episode_index = 0
    assert manager.discard_full_episode(0) == 1
    assert not (root / '1').exists()
    assert (root / '0/segment_0.mcap').read_bytes() == b'mcap-0'


@pytest.mark.parametrize('name', ['.', '..', '../elsewhere/0'])
def test_active_discard_rejects_task_root_and_traversal(tmp_path, name):
    manager = _make_manager(tmp_path)
    manager.get_save_rosbag_path = lambda: str(tmp_path / name)
    with pytest.raises(ValueError, match='Unsafe'):
        manager.active_discard_path()


@pytest.mark.parametrize('full', [True, False])
def test_discard_failure_does_not_advance_cursor_and_can_retry(tmp_path, monkeypatch, full):
    manager = _make_manager(tmp_path)
    manager._current_full_episode_index = 0
    manager._current_subtask_index = 1
    segment = _write_segment(tmp_path, full_idx=0, subtask_idx=0, subtask_total=2)
    discard = manager.discard_full_episode if full else manager.discard_saved_subtask

    def deny(*args, **kwargs):
        raise PermissionError('denied')

    with monkeypatch.context() as blocked:
        blocked.setattr('shutil.rmtree', deny)
        with pytest.raises(PermissionError):
            discard(0)
    assert manager._current_subtask_index == 1
    assert (segment / 'segment_0.mcap').is_file()
    assert discard(0) == 1
    assert not (tmp_path / '0').exists()


def test_discard_recording_can_reset_active_episode_subtask_cursor(tmp_path):
    root = tmp_path / "Task_1234_archive_MCAP"
    manager = _make_manager(root, subtask_total=3)
    manager._segmented_storage_mode = True
    manager._status = "recording"
    manager._start_time_s = 123.0
    manager._record_episode_count = 2
    manager._current_subtask_index = 2
    manager._current_scenario_number = 2

    manager.discard_recording(reset_subtask_index=True)

    assert manager._status == "idle"
    assert manager._record_episode_count == 2
    assert manager._current_subtask_index == 0
    assert manager._current_scenario_number == 0


def test_missing_subtasks_reports_gap_in_saved_segments(tmp_path):
    root = tmp_path / "Task_1234_archive_MCAP"
    manager = _make_manager(root, subtask_total=3)
    manager._current_full_episode_index = 0
    _write_segment(root, full_idx=0, subtask_idx=0, subtask_total=3)
    _write_segment(root, full_idx=0, subtask_idx=2, subtask_total=3)

    assert manager.saved_subtask_indices_for_full_episode() == {0, 2}
    assert manager.missing_subtasks_for_full_episode() == [1]


def test_active_segment_directory_without_episode_info_is_not_saved(tmp_path):
    root = tmp_path / "Task_1234_archive_MCAP"
    manager = _make_manager(root, subtask_total=3)
    manager._current_full_episode_index = 0
    _write_segment(root, full_idx=0, subtask_idx=0, subtask_total=3)
    active_segment = root / "0" / "segments" / "1"
    active_segment.mkdir(parents=True)
    (active_segment / "segment_1.mcap").write_bytes(b"recording")

    assert manager.saved_subtask_indices_for_full_episode() == {0}
    assert manager.missing_subtasks_for_full_episode() == [1, 2]


def test_saved_subtask_indices_uses_cache_when_segments_dir_missing(monkeypatch, tmp_path):
    root = tmp_path / "Task_1234_archive_MCAP"
    manager = _make_manager(root, subtask_total=3)
    manager._current_full_episode_index = 4
    manager._saved_subtasks_cache = {4: {0, 2}}
    monkeypatch.setattr(
        manager,
        "_episode_dirs_for_full_subtask",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("status lookup must not scan the whole task root")
        ),
    )

    assert manager.saved_subtask_indices_for_full_episode() == {0, 2}
    assert manager.missing_subtasks_for_full_episode() == [1]


def test_episode_dirs_for_full_subtask_uses_nested_segments_without_root_scan(
    monkeypatch,
    tmp_path,
):
    root = tmp_path / "Task_1234_archive_MCAP"
    manager = _make_manager(root, subtask_total=2)
    first = _write_segment(root, full_idx=0, subtask_idx=0, subtask_total=2)
    second = _write_segment(root, full_idx=0, subtask_idx=1, subtask_total=2)
    monkeypatch.setattr(
        manager,
        "_collect_episode_info_entries",
        lambda: (_ for _ in ()).throw(
            AssertionError("nested layout should not fall back to root scan")
        ),
    )

    assert manager._episode_dirs_for_full_subtask(0) == [first, second]
    assert manager._episode_dirs_for_full_subtask(0, 1) == [second]
    assert manager._saved_subtasks_cache[0] == {0, 1}


def test_update_task_info_license_toggle_does_not_rescan(monkeypatch, tmp_path):
    root = tmp_path / "Task_1234_archive_MCAP"
    manager = _make_manager(root, subtask_total=2)
    manager._status = "idle"
    manager._current_full_episode_index = 3
    manager._current_subtask_index = 1
    manager._current_scenario_number = 1
    manager.current_instruction = "old instruction"
    manager._include_robotis_license = False
    monkeypatch.setattr(
        manager,
        "_validate_existing_segment_count",
        lambda: (_ for _ in ()).throw(
            AssertionError("same layout refresh must not rescan validation")
        ),
    )
    monkeypatch.setattr(
        manager,
        "_find_next_subtask_position",
        lambda: (_ for _ in ()).throw(
            AssertionError("same layout refresh must not recompute cursor")
        ),
    )
    task_info = SimpleNamespace(
        task_instruction=["updated instruction"],
        subtask_instruction=["subtask 0", "subtask 1"],
        include_robotis_license=True,
    )

    manager.update_task_info(task_info)

    assert manager._include_robotis_license is True
    assert manager._current_full_episode_index == 3
    assert manager._current_subtask_index == 1
    assert manager.current_instruction == "updated instruction"


@pytest.mark.parametrize("legacy", [False, True])
def test_refresh_reads_each_manifest_once_and_observes_new_segments(tmp_path, monkeypatch, legacy):
    manager = _make_manager(tmp_path, subtask_total=3)
    manager._status = "idle"
    manager._single_task = False

    def add(index):
        segment = _write_segment(tmp_path, full_idx=0, subtask_idx=index, subtask_total=3)
        if legacy:
            segment.rename(tmp_path / str(20 - index))

    add(2)
    add(0)
    reads = []
    original = manager._read_episode_info

    def read(path):
        reads.append(path)
        return original(path)

    monkeypatch.setattr(manager, "_read_episode_info", read)
    # Current-layout segments still need FINISH; legacy flat folders retain
    # their original cursor semantics.
    for count, expected in [(2, (0, 1)), (3, (1 if legacy else 0, 0))]:
        if count == 3:
            add(1)
        reads.clear()
        before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        manager.refresh_episode_position()
        assert len(reads) == len(set(reads)) == count
        assert (manager._current_full_episode_index, manager._current_subtask_index) == expected
        assert {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()} == before


def test_repeated_incompatible_layout_never_changes_session(tmp_path):
    manager = _make_manager(tmp_path, subtask_total=2)
    manager._status = "idle"
    manager._current_full_episode_index, manager._current_subtask_index = 0, 1
    original_task_info = manager._task_info
    _write_segment(tmp_path, full_idx=0, subtask_idx=0, subtask_total=2)
    bad = SimpleNamespace(task_instruction=["wrong task"], subtask_instruction=["a", "b", "c"])
    for _ in range(3):
        with pytest.raises(ValueError, match="Cannot mix subtask counts"):
            manager.update_task_info(bad)
        assert manager._task_info is original_task_info
        assert manager._physical_segment_total == 2
        assert manager._current_subtask_index == 1
    manager.update_task_info(SimpleNamespace(task_instruction=["original"],
                                            subtask_instruction=["a", "b"]))
    assert manager.current_instruction == "original"
    assert manager._current_subtask_index == 1


def test_full_episode_archive_errors_report_corrupt_saved_segment(tmp_path):
    root = tmp_path / "Task_1234_archive_MCAP"
    manager = _make_manager(root, subtask_total=1)
    manager._current_full_episode_index = 0
    segment = _write_segment(root, full_idx=0, subtask_idx=0, subtask_total=1)
    (segment / "metadata.yaml").unlink()
    for mcap in segment.glob("*.mcap"):
        mcap.unlink()

    assert manager.full_episode_archive_errors() == [
        "subtask 0: missing metadata.yaml",
        "subtask 0: missing .mcap file",
    ]


def test_archive_writes_korean_subtask_instruction_as_utf8(tmp_path):
    root = tmp_path / "Task_1234_archive_MCAP"
    manager = _make_manager(root, subtask_total=2)
    _write_segment(
        root,
        full_idx=0,
        subtask_idx=0,
        subtask_total=2,
        with_video=False,
        subtask_instruction="\ud654\uc7a5\ud488 \uc9d1\uae30",
    )
    _write_segment(
        root,
        full_idx=0,
        subtask_idx=1,
        subtask_total=2,
        with_video=False,
        subtask_instruction="\uc815\ub9ac\ud558\uae30",
    )

    out = manager._archive_full_episode(0)

    raw = (out / "episode_info.json").read_text(encoding="utf-8")
    assert "\ud654\uc7a5\ud488 \uc9d1\uae30" in raw
    assert "\\ud654" not in raw


@pytest.mark.parametrize('operation', ['download', 'upload'])
def test_hf_worker_discards_late_progress_on_retry(monkeypatch, operation):
    from queue import Queue

    from cyclo_data.hub.api_worker import HfApiWorker, _TaskProgressQueue

    worker = HfApiWorker()
    monkeypatch.setattr(worker, 'is_alive', lambda: True)
    worker.input_queue = Queue()
    worker.output_queue = Queue()
    worker.progress_queue = Queue()
    request = {'mode': operation, 'repo_id': 'owner/model', 'repo_type': 'model',
               'local_dir': '/workspace/model/rldx/custom', 'token': 'do-not-publish'}
    assert worker.send_request(request)
    job_id = worker.input_queue.get_nowait()['request_id']
    assert job_id and job_id == worker.job_id
    old = _TaskProgressQueue(worker.progress_queue, job_id)
    if operation == 'download':
        old.put_nowait({'message': 'Checking files and local cache...'})
        assert worker.check_task_status()['message'] == 'Checking files and local cache...'
    old.put_nowait({'percentage': 75.0, 'transferred_bytes': 75, 'total_bytes': 100})
    running = worker.check_task_status()
    assert running['job_id'] == job_id
    assert running['repo_type'] == 'model'
    assert running['local_path'] == request['local_dir']
    assert request['token'] not in str(running)
    assert running['progress']['percentage'] == 75
    assert not running['message']
    worker.output_queue.put_nowait(('success', 'done'))
    finished = worker.check_task_status()
    assert finished['job_id'] == job_id
    assert finished['progress']['percentage'] == 100
    assert worker.check_task_status()['job_id'] == ''
    assert worker.send_request(request)
    assert worker.job_id and worker.job_id != job_id
    old.put_nowait({'percentage': 90.0})
    assert worker.check_task_status()['progress']['percentage'] == 0
    monkeypatch.setattr(worker, 'is_alive', lambda: False)
    failed = worker.check_task_status()
    assert failed['job_id'] == worker.job_id
    assert failed['status'] == 'Failed'
    assert failed['local_path'] == request['local_dir']


@pytest.mark.parametrize('repo_type', ['model', 'dataset'])
@pytest.mark.parametrize('legacy', [False, True])
def test_upload_api_and_progress(monkeypatch, tmp_path, repo_type, legacy):
    from queue import Queue
    from unittest.mock import Mock

    method = 'upload_large_folder' if legacy else 'upload_folder'
    api = Mock(spec=['whoami', 'create_repo', 'create_tag', method])
    api.whoami.return_value = {'name': 'owner'}
    monkeypatch.setattr('cyclo_data.recorder.session_manager.HfApi', lambda **kwargs: api)
    updates = Queue()
    monkeypatch.setattr(DataManager, '_progress_queue', updates)
    (tmp_path / 'README.md').write_text('hello')
    (tmp_path / 'weights').write_bytes(b'x' * 995)
    assert DataManager.upload_huggingface_repo('owner/test', repo_type, tmp_path)
    assert updates.get_nowait()['total_bytes'] == 1000
    extra = {'print_report': True, 'print_report_every': 1} if legacy else {}
    getattr(api, method).assert_called_once_with(
        repo_id='owner/test', repo_type=repo_type, folder_path=tmp_path, **extra)
    assert api.create_tag.called == (repo_type == 'dataset')


def test_download_cli_initializes_terminal_size_when_tracking(tmp_path, monkeypatch):
    from subprocess import Popen
    from termios import tcgetwinsize
    from unittest.mock import Mock, patch

    from cyclo_data.hub.transfer_progress import TransferProgress

    tracker = Mock(revision='1' * 40)
    monkeypatch.setattr(DataManager, '_progress_queue', object())
    child = Mock(spec=Popen)
    child.poll.return_value = child.wait.return_value = 0

    def launch(command, *, stdout, **kwargs):
        assert command[-2:] == ['--revision', tracker.revision]
        assert all(tcgetwinsize(stdout))
        return child

    with (
        patch.object(TransferProgress, 'for_download', return_value=tracker),
        patch('subprocess.Popen', side_effect=launch) as start,
    ):
        result = DataManager.download_huggingface_repo('owner/repo', local_dir=tmp_path)

    assert result == str(tmp_path / 'owner/repo')
    start.assert_called_once()
