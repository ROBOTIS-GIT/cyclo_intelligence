# Copyright 2025 ROBOTIS CO., LTD.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""/data/recording service — RecordingCommand handler.

Part C2d progression (REVIEW §9.6):
  * B2:   stub callback publishes DataOperationStatus and returns OK.
  * C2d-1: RecordingService owns RosbagControl (client + action_event pub).
  * C2d-2: RecordingService owns DataManager capability + 5 Hz status
           publisher on /data/recording/status.
  * C2d-3: _callback dispatches the full 10-command set (REFRESH_TOPICS
           / START / STOP / FINISH / MOVE_TO_NEXT / RERECORD / CANCEL /
           SKIP_TASK / PAUSE / RESUME).
  * C2d-4: orchestrator's recording branch becomes a forwarder and the
           orchestrator-side DataManager / TaskStatus publish goes away.
  * D18:   the relay through /task/status is retired; UI subscribes
           /data/recording/status (RecordingStatus) directly. The phase
           field split into orthogonal record_phase / inference_phase
           (PLAN §10.3 D18, supersedes REVIEW §9.4).

Session-state boundary (REVIEW §9.3):
  This service owns DataManager + rosbag control + action events only.
  on_recording / on_inference / robot_type lookup / inference_manager —
  those stay on the orchestrator node. The forwarder sets its own
  flags before invoking us and after our response returns.
"""

import shutil
import threading
from contextlib import contextmanager, nullcontext
from contextvars import copy_context
from functools import partial
from pathlib import Path
from typing import Optional

from cyclo_data.recorder.camera_info_snapshot import CameraInfoSnapshot
from cyclo_data.recorder.camera_source import CameraSource
from cyclo_data.recorder.rosbag_control import RosbagControl
from cyclo_data.recorder.session_manager import DataManager
from cyclo_data.recorder.recording_log import recording_message, recording_request
from cyclo_data.recorder.transcoder import TranscodeWorker
from cyclo_data.recorder.video_recorder import VideoRecorder
from orchestrator.internal.device_manager.cpu_checker import CPUChecker
from orchestrator.internal.device_manager.ram_checker import RAMChecker
from orchestrator.internal.device_manager.storage_checker import StorageChecker
from shared.robot_configs import schema as robot_schema
from shared.recording_contract import MANUAL_RECORDING, INFERENCE_RECORDING

from interfaces.msg import DataOperationStatus, RecordingStatus
from interfaces.srv import RecordingCommand
from .command_receipts import CommandReceipts


_COMMAND_NAMES = {
    RecordingCommand.Request.START: 'START',
    RecordingCommand.Request.STOP: 'STOP',
    RecordingCommand.Request.PAUSE: 'PAUSE',
    RecordingCommand.Request.RESUME: 'RESUME',
    RecordingCommand.Request.FINISH: 'FINISH',
    RecordingCommand.Request.MOVE_TO_NEXT: 'MOVE_TO_NEXT',
    RecordingCommand.Request.RERECORD: 'RERECORD',
    RecordingCommand.Request.SKIP_TASK: 'SKIP_TASK',
    RecordingCommand.Request.CANCEL: 'CANCEL',
    RecordingCommand.Request.REFRESH_TOPICS: 'REFRESH_TOPICS',
    RecordingCommand.Request.START_SEGMENT: 'START_SEGMENT',
    RecordingCommand.Request.STOP_SEGMENT: 'STOP_SEGMENT',
    RecordingCommand.Request.DISCARD_SEGMENT: 'DISCARD_SEGMENT',
    RecordingCommand.Request.FINISH_EPISODE: 'FINISH_EPISODE',
    RecordingCommand.Request.DISCARD_EPISODE: 'DISCARD_EPISODE',
    RecordingCommand.Request.SET_TASK_INFO: 'SET_TASK_INFO',
    RecordingCommand.Request.CANCEL_SEGMENT: 'CANCEL_SEGMENT',
}


class RecordingService:
    SERVICE_NAME = MANUAL_RECORDING.service
    STATUS_TOPIC = MANUAL_RECORDING.status
    STATUS_PERIOD_SEC = 0.2  # 5 Hz

    # Matches orchestrator.OrchestratorNode.DEFAULT_SAVE_ROOT_PATH so the
    # on-disk layout is identical during the C2d-3 → C2d-4 handoff.
    DEFAULT_SAVE_ROOT_PATH = Path.home() / '.cache/huggingface/lerobot'

    def __init__(self, node, status_publisher, *, inference=False, transcoder=None,
                 peer=None):
        self._node = node
        self._destination_lock = peer._destination_lock if peer is not None else threading.RLock()
        self._peer = peer
        if peer is not None:
            peer._peer = self
        self._inference = inference
        self._camera_source = (peer._camera_source if peer is not None else CameraSource(
            node, callback_group=getattr(node, 'io_callback_group', None)))
        if inference:
            self.SERVICE_NAME = INFERENCE_RECORDING.service
            self.STATUS_TOPIC = INFERENCE_RECORDING.status
        self._shutting_down = False
        self._command_lock = threading.Lock()
        self._receipts = CommandReceipts()
        self._active_request_id = ''
        self._status_pub = status_publisher  # origin-specific operation events
        self._rosbag = (RosbagControl(
            node, service_name=INFERENCE_RECORDING.bag_service,
            action_event_topic=INFERENCE_RECORDING.action_event)
            if inference else RosbagControl(node))

        self._data_manager: Optional[DataManager] = None
        self._robot_type: str = ''
        # Recording format v2: per-camera MP4 + camera_info yaml. The
        # recorder/snapshot instances live from REFRESH_TOPICS (= robot_type
        # selection) through service shutdown — only the per-episode
        # writers toggle on START/STOP. ``_video_robot_type`` tracks the
        # robot_type the current subs were built for so reconfigure only
        # fires when it actually changes.
        self._video_recorder: Optional[VideoRecorder] = None
        self._camera_info: Optional[CameraInfoSnapshot] = None
        self._video_robot_type: str = ''
        self._last_image_topics: dict = {}
        self._last_camera_info_topics: dict = {}
        self._last_video_stats: dict = {}
        self._writers_stopped = False
        self._last_camera_info_files: dict = {}
        self._last_camera_rotations: dict = {}
        # rosbag_recorder's `prepare` always destroys + recreates its
        # subscriptions (service_bag_recorder.cpp:188-192), which resets
        # the topic monitor's EMA baseline and triggers a fresh wave of
        # zenoh liveliness declarations. We skip forwarding prepare when
        # the topic set hasn't changed since the last call so START
        # doesn't reissue what REFRESH_TOPICS already did.
        self._last_prepared_topics: tuple = ()
        # Background transcoder converts each episode's raw MJPEG MP4s
        # into H.264 after STOP. CycloDataNode shares a lazy pool between
        # both origins so simultaneous capture does not double its workers.
        self._transcoder: Optional[TranscodeWorker] = transcoder
        self._owns_transcoder = transcoder is None

        # The 5 Hz _publish_recording_status timer runs on io_callback_group
        # (Reentrant) while _callback runs on state_callback_group
        # (MutuallyExclusive). Under MultiThreadedExecutor the timer can
        # therefore observe a torn TOCTOU on _data_manager (one read sees
        # a manager, the next sees None as a callback completes teardown).
        # _session_lock just brackets the pointer reads/writes — DataManager
        # has its own internal _state_lock so we never need to nest locks.
        self._session_lock = threading.Lock()
        self._finish_episode_lock = threading.Lock()
        self._finish_episode_thread: Optional[threading.Thread] = None

        # Idle-state metrics: filled into the 5 Hz status publish before any
        # session_manager exists so the UI's CPU/RAM/Storage panel keeps
        # rendering live values between recordings. Once a DataManager is
        # active, its own CPUChecker takes over (this one stays unused).
        self._cpu_checker = None if inference else CPUChecker()

        self._recording_status_pub = node.create_publisher(
            RecordingStatus, self.STATUS_TOPIC, 10)
        self._status_timer = node.create_timer(
            self.STATUS_PERIOD_SEC,
            self._publish_recording_status,
            callback_group=node.io_callback_group,
        )

        self._server = node.create_service(
            RecordingCommand,
            self.SERVICE_NAME,
            self._callback,
            callback_group=node.io_callback_group,
        )
        node.get_logger().info(f'Service advertised: {self.SERVICE_NAME}')
        node.get_logger().info(
            f'Status topic: {self.STATUS_TOPIC} '
            f'({int(1.0 / self.STATUS_PERIOD_SEC)} Hz, '
            'system metrics published continuously)')

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def shutdown(self) -> None:
        self._shutting_down = True
        with self._command_lock:
            self._shutdown()

    def _shutdown(self) -> None:
        if self._status_timer is not None:
            try:
                self._status_timer.cancel()
            except Exception:  # noqa: BLE001
                pass
            self._status_timer = None
        # Stop the remote writer while ROS is alive, then drain local writers.
        # Shutdown preserves an interrupted episode; it is neither Save nor
        # Discard and must not advance counters or claim an episode was saved.
        self._rosbag.shutdown()
        with self._session_lock:
            self._data_manager = None
        # Release persistent video/camera_info subscriptions held since
        # REFRESH_TOPICS. rclpy's node.destroy_node() would clean them
        # up anyway, but doing it explicitly lets leak audits see a
        # clean state.
        if self._video_recorder is not None:
            try:
                self._video_recorder.close()
            except Exception as exc:  # noqa: BLE001
                self._node.get_logger().warning(
                    f'VideoRecorder.close failed: {exc}')
            self._video_recorder = None
        if self._camera_info is not None:
            try:
                self._camera_info.close()
            except Exception as exc:  # noqa: BLE001
                self._node.get_logger().warning(
                    f'CameraInfoSnapshot.close failed: {exc}')
            self._camera_info = None
        if self._transcoder is not None and getattr(self, '_owns_transcoder', True):
            try:
                self._transcoder.shutdown(wait=False)
            except Exception as exc:  # noqa: BLE001
                self._node.get_logger().warning(
                    f'TranscodeWorker.shutdown failed: {exc}')
            self._transcoder = None

    # ------------------------------------------------------------------
    # Background episode archive
    # ------------------------------------------------------------------

    def _finish_episode_in_progress(self) -> bool:
        with self._finish_episode_lock:
            thread = self._finish_episode_thread
            return thread is not None and thread.is_alive()

    def _start_finish_episode_thread(self, data_manager: DataManager) -> bool:
        with self._finish_episode_lock:
            thread = self._finish_episode_thread
            if thread is not None and thread.is_alive():
                return False
            thread = threading.Thread(
                target=copy_context().run,
                args=(self._finish_episode_worker, data_manager, getattr(self, '_active_request_id', '')),
                name='cyclo_finish_episode',
                daemon=True,
            )
            self._finish_episode_thread = thread
            thread.start()
            return True

    def _finish_episode_worker(self, data_manager: DataManager, request_id='') -> None:
        if request_id:
            self._receipts.archive(request_id, 'running')
        self._publish_umbrella_status(
            DataOperationStatus.RUNNING,
            'FINISH_EPISODE',
            'Episode archive started',
            job_id=request_id,
        )
        try:
            errors = self._archive_errors_for_finish(data_manager)
            if errors:
                raise ValueError('; '.join(errors))
            archived_dir = data_manager.finish_full_episode()
            if archived_dir is not None:
                archived_dir = Path(archived_dir)
                info = DataManager._read_episode_info(archived_dir)
                status = info.get('transcoding_status')
                if (
                    status == 'pending'
                    or (status is None and (archived_dir / 'videos').exists())
                ):
                    self._submit_transcode(archived_dir)
        except Exception as exc:  # noqa: BLE001
            if request_id:
                self._receipts.archive(request_id, 'failed')
            self._node.get_logger().error(
                recording_message(f'FINISH_EPISODE archive failed: {exc!r}'))
            self._publish_umbrella_status(
                DataOperationStatus.FAILED,
                'FINISH_EPISODE',
                f'Episode finish failed: {exc}',
                job_id=request_id,
            )
        else:
            if request_id:
                self._receipts.archive(request_id, 'completed')
            self._publish_umbrella_status(
                DataOperationStatus.COMPLETED,
                'FINISH_EPISODE',
                'Episode archived',
                job_id=request_id,
            )
        finally:
            with self._finish_episode_lock:
                if self._finish_episode_thread is threading.current_thread():
                    self._finish_episode_thread = None

    # ------------------------------------------------------------------
    # DataManager management
    # ------------------------------------------------------------------

    @contextmanager
    def edit_task(self, task_dir: Path, *, guard_transcoder=True):
        """Allow idle deletion without racing commands or video conversion."""
        # Recording commands need free executor threads for rosbag responses.
        if not self._command_lock.acquire(blocking=False):
            raise RuntimeError('Recording command or dataset edit in progress; retry shortly')
        try:
            if self._shutting_down:
                raise RuntimeError('Recording shutdown in progress')
            with self._session_lock:
                dm = self._data_manager
            # Even unrelated deletion must not hold up STOP of a live recording.
            if (dm is not None and dm.get_status() != 'idle') or self._finish_episode_in_progress():
                raise RuntimeError('Stop recording and wait for saving before editing this task')
            selected = dm is not None and Path(dm._save_rosbag_path).resolve() == task_dir.resolve()
            if selected and dm.saved_subtask_indices_for_full_episode():
                raise RuntimeError('Finish or discard the current episode before editing this task')
            worker = self._transcoder
            with worker.edit_task(task_dir) if worker is not None and guard_transcoder else nullcontext():
                try:
                    yield
                finally:
                    if selected:
                        # A filesystem error can leave a partially edited dataset too.
                        dm.refresh_episode_position()
                        self._publish_recording_status()
        finally:
            self._command_lock.release()

    def _ensure_data_manager(self, task_info, robot_type: str) -> DataManager:
        with getattr(self, '_destination_lock', nullcontext()):
            peer = getattr(self, '_peer', None)
            if peer is not None:
                name = DataManager._make_save_repo_name(self.DEFAULT_SAVE_ROOT_PATH, task_info)
                with peer._session_lock:
                    other = peer._data_manager
                if other is not None and other._save_repo_name == name:
                    raise ValueError('Manual and inference sessions must use different recording folders')
            return self._ensure_local_data_manager(task_info, robot_type)

    def _ensure_local_data_manager(self, task_info, robot_type: str) -> DataManager:
        with self._session_lock:
            existing = self._data_manager
            if existing is not None and existing.is_recording():
                if robot_type and robot_type != self._robot_type:
                    raise ValueError('Cannot change robot while recording')
                return existing
        if existing is not None and existing.get_status() != 'idle':
            raise ValueError('Wait for recording to become idle before changing sessions')
        if self._finish_episode_in_progress():
            raise ValueError('Wait for episode archive before changing recording settings')
        target = existing
        save_repo_name = DataManager._make_save_repo_name(
            self.DEFAULT_SAVE_ROOT_PATH,
            task_info,
        )
        if (target is not None and robot_type == self._robot_type
                and getattr(target, '_save_repo_name', None) == save_repo_name):
            # Keep pending metadata frozen; refresh settings only between episodes.
            if target.saved_subtask_indices_for_full_episode():
                old = target._task_info
                if (old.task_num, old.task_name, list(old.task_instruction), list(old.subtask_instruction)) != (
                        task_info.task_num, task_info.task_name, list(task_info.task_instruction), list(task_info.subtask_instruction)):
                    raise ValueError('Finish or discard this pending episode before changing task settings')
            else:
                target.update_task_info(task_info)
            with self._session_lock:
                self._data_manager = target
                self._robot_type = robot_type
            return target

        if target is not None and (
                target.get_status() != 'idle'
                or target.saved_subtask_indices_for_full_episode()):
            raise ValueError('Save or Discard the pending episode before changing recording folders')

        candidate = DataManager(
            save_root_path=self.DEFAULT_SAVE_ROOT_PATH,
            robot_type=robot_type,
            task_info=task_info,
            logger=self._node.get_logger(),
        )
        with self._session_lock:
            self._data_manager = candidate
            self._robot_type = robot_type
        self._node.get_logger().info(
            f'DataManager selected: repo={candidate._save_repo_name} robot_type={robot_type}')
        return candidate

    def _clear_data_manager(self) -> None:
        with self._session_lock:
            dm = self._data_manager
            self._data_manager = None
        if dm is not None:
            self._node.get_logger().info(
                f'DataManager cleared (repo={dm._save_repo_name})')

    # ------------------------------------------------------------------
    # Status fan-out
    # ------------------------------------------------------------------

    def _publish_recording_status(self) -> None:
        # Snapshot once — a concurrent _callback teardown could otherwise
        # null self._data_manager between this check and the method call.
        with self._session_lock:
            dm = self._data_manager
            robot_type = self._robot_type
        if dm is not None:
            try:
                status: RecordingStatus = (dm.get_current_record_status(include_system_metrics=False)
                                           if getattr(self, '_inference', False)
                                           else dm.get_current_record_status())
            except Exception as exc:  # noqa: BLE001
                self._node.get_logger().warn(
                    f'DataManager.get_current_record_status() raised: {exc}')
                return
        else:
            # No active session — emit a minimal RecordingStatus carrying
            # only system metrics so the UI's resource panel has data
            # between recordings. record_phase=READY signals "idle" to UI
            # state machines (taskSlice / RecordPhase).
            status = RecordingStatus()
            status.record_phase = RecordingStatus.READY
            if not getattr(self, '_inference', False):
                status.used_cpu = float(self._cpu_checker.get_cpu_usage())
                ram_total, ram_used = RAMChecker.get_ram_gb()
                status.used_ram_size = float(ram_used)
                status.total_ram_size = float(ram_total)
                total_storage, used_storage = StorageChecker.get_storage_gb('/')
                status.used_storage_size = float(used_storage)
                status.total_storage_size = float(total_storage)
        if robot_type:
            status.robot_type = robot_type
        if self._video_recorder is not None and hasattr(status, 'recording_warnings'):
            try:
                status.recording_warnings = self._video_recorder.recording_warnings()
            except Exception as exc:  # noqa: BLE001
                self._node.get_logger().warn(
                    f'VideoRecorder.recording_warnings() raised: {exc}')
        if self._video_recorder is not None and hasattr(status, 'camera_monitor_names'):
            try:
                camera_monitor = self._video_recorder.camera_monitor_snapshot()
                status.camera_monitor_names = camera_monitor.get('names', [])
                status.camera_monitor_topics = camera_monitor.get('topics', [])
                status.camera_monitor_rates_hz = camera_monitor.get('rates_hz', [])
                status.camera_monitor_baseline_hz = camera_monitor.get(
                    'baseline_hz', [])
                status.camera_monitor_seconds_since_last = camera_monitor.get(
                    'seconds_since_last', [])
                status.camera_monitor_status = camera_monitor.get('status', [])
                status.camera_monitor_timestamp_skew_s = camera_monitor.get(
                    'timestamp_skew_s', [])
                status.camera_monitor_timestamp_status = camera_monitor.get(
                    'timestamp_status', [])
            except Exception as exc:  # noqa: BLE001
                self._node.get_logger().warn(
                    f'VideoRecorder.camera_monitor_snapshot() raised: {exc}')
        self._recording_status_pub.publish(status)

    def _publish_umbrella_status(self, status: int, stage: str, message: str, *, job_id='') -> None:
        msg = DataOperationStatus()
        msg.operation_type = DataOperationStatus.OP_RECORDING
        msg.status = status
        msg.job_id = job_id
        msg.progress_percentage = 0.0
        msg.stage = stage
        msg.message = message
        self._status_pub.publish(msg)

    # ------------------------------------------------------------------
    # Top-level dispatch
    # ------------------------------------------------------------------

    def _reject(self, request, response, message):
        response.success = False
        response.message = message
        command = getattr(request, 'command', None)
        name = _COMMAND_NAMES.get(command, command)
        # Only the receipt lookup populates the response with a validated UUID.
        request_id = getattr(response, 'request_id', '')
        detail = f'RecordingCommand.{name} rejected: {message} | service={self.SERVICE_NAME}'
        if request_id:
            detail += f' request_id={request_id}'
        self._node.get_logger().warning(detail)
        return response

    def _callback(self, request, response):
        request_id = getattr(request, 'request_id', '')
        if request_id:
            try:
                if request.command == RecordingCommand.Request.GET_RESULT:
                    return self._receipts.lookup(request_id, response)
                self._receipts.validate(request_id)
                known = self._receipts.lookup(request_id, response, request)
                if known.command_state != 'unknown':
                    if known.command_state == 'rejected':
                        return self._reject(request, known, known.message)
                    return known
                if not self._command_lock.acquire(blocking=False):
                    response.command_state = 'rejected'
                    return self._reject(
                        request, response, 'Recording command or dataset edit in progress; retry shortly')
                try:
                    if not self._receipts.reserve(request):
                        return self._receipts.lookup(request_id, response, request)
                    self._active_request_id = request_id
                    try:
                        with recording_request(request_id):
                            result = self._dispatch(request, response)
                    except Exception as exc:
                        response.success = False
                        response.message = f'Recording command failed: {exc}'
                        self._node.get_logger().error(
                            f'{response.message} | service={self.SERVICE_NAME} request_id={request_id}')
                        result = response
                    self._receipts.complete(request_id, result)
                    return self._receipts.lookup(request_id, response)
                finally:
                    self._active_request_id = ''
                    self._command_lock.release()
            except (ValueError, AttributeError) as exc:
                response.command_state = 'rejected'
                return self._reject(request, response, str(exc))
        with self._command_lock:
            return self._dispatch(request, response)

    def _dispatch(self, request, response):
        if getattr(self, '_shutting_down', False):
            return self._reject(request, response, 'Recording shutdown in progress')
        command_name = _COMMAND_NAMES.get(request.command)
        if command_name is None:
            return self._reject(request, response, f'Unknown recording command: {request.command}')

        task_num = request.task_info.task_num or '<unset>'
        self._node.get_logger().info(recording_message(
            f'RecordingCommand.{command_name} received | service={self.SERVICE_NAME} '
            f'task_num={task_num} robot_type={request.robot_type or "<unset>"} '
            f'segment_index={int(getattr(request, "segment_index", 0) or 0)}'))

        cmd = request.command
        Req = RecordingCommand.Request

        try:
            # Endpoints own disjoint writers and folders, never a selected
            # global session. A stale UI must not operate the inference writer.
            if cmd != Req.REFRESH_TOPICS:
                origin = bool(getattr(request.task_info, 'record_inference_mode', False))
                if origin != getattr(self, '_inference', False):
                    raise ValueError('Recording origin does not match this service')
            if cmd == Req.REFRESH_TOPICS:
                return self._do_refresh_topics(request, response)
            if cmd == Req.SET_TASK_INFO:
                return self._do_set_task_info(request, response)
            if cmd in (Req.START, Req.START_SEGMENT):
                return self._do_start(request, response)
            if cmd in (Req.STOP, Req.FINISH, Req.MOVE_TO_NEXT, Req.STOP_SEGMENT):
                return self._do_stop_and_save(
                    request, response, command_name, event='finish')
            if cmd == Req.CANCEL_SEGMENT:
                return self._do_cancel(request, response)
            if cmd == Req.DISCARD_SEGMENT:
                return self._do_discard_saved_segment(request, response)
            if cmd == Req.FINISH_EPISODE:
                return self._do_finish_episode(request, response)
            if cmd == Req.DISCARD_EPISODE:
                return self._do_discard_episode(request, response)
            if cmd == Req.RERECORD:
                return self._do_cancel_with_review(
                    request, response, event='cancel')
            if cmd == Req.CANCEL:
                return self._do_cancel(request, response)
            if cmd == Req.SKIP_TASK:
                return self._do_skip_task(request, response)
            if cmd == Req.PAUSE:
                return self._do_pause(request, response)
            if cmd == Req.RESUME:
                return self._do_resume(request, response)

            # Shouldn't reach here — command_name gate catches unknowns.
            return self._reject(request, response, f'No dispatch for {command_name}')
        except Exception as exc:  # noqa: BLE001
            self._node.get_logger().error(
                recording_message(f'RecordingCommand.{command_name} raised: {exc}'))
            response.success = False
            response.message = f'{command_name} failed: {exc}'
            self._publish_umbrella_status(
                DataOperationStatus.FAILED, command_name, str(exc))
            return response

    # ------------------------------------------------------------------
    # Command handlers
    # ------------------------------------------------------------------

    def _do_refresh_topics(self, request, response):
        topics = list(request.topics or [])
        if not topics:
            return self._reject(request, response, 'REFRESH_TOPICS requires non-empty topics[]')
        with self._session_lock:
            manager = self._data_manager
            if manager is not None and manager.is_recording():
                unchanged = (
                    (not request.robot_type or request.robot_type == self._robot_type)
                    and tuple(sorted(topics)) == self._last_prepared_topics
                )
                if not unchanged:
                    return self._reject(request, response, 'Cannot change robot or topics while recording')
                response.success = True
                response.message = 'Recording topics unchanged'
                return response
            if request.robot_type and request.robot_type != self._robot_type:
                if self._finish_episode_in_progress() or (manager is not None and (
                        manager.get_status() != 'idle' or manager.saved_subtask_indices_for_full_episode())):
                    raise ValueError('Finish or discard this recording session before changing robot')
                self._data_manager = None
        if not self._rosbag.is_available():
            return self._reject(request, response, 'rosbag_recorder service unavailable')
        self._prepare_rosbag_topics(topics)

        # When the orchestrator forwards REFRESH_TOPICS from
        # set_robot_type_callback, it carries the freshly-selected
        # robot_type. That's our trigger to build the persistent
        # video/camera_info subscriptions so subsequent START commands
        # don't fire a zenoh declaration storm. Failures here don't
        # poison the response — rosbag is already prepared, and the
        # next REFRESH_TOPICS will retry.
        if request.robot_type:
            with self._session_lock:
                self._robot_type = request.robot_type
            try:
                self._ensure_video_pipeline(request.robot_type)
            except Exception as exc:  # noqa: BLE001
                self._node.get_logger().error(
                    f'REFRESH_TOPICS video pipeline setup failed: {exc!r}')

        response.success = True
        response.message = f'Topics refreshed ({len(topics)} topics)'
        return response

    def _prepare_rosbag_topics(self, topics: list) -> None:
        """Forward `prepare` to rosbag_recorder only when the set changes.

        rosbag_recorder rebuilds its subscriptions on every prepare
        (service_bag_recorder.cpp:188-192) — that resets the topic
        monitor's EMA baseline and fires a fresh zenoh liveliness
        declaration wave. Caching by sorted-tuple lets the no-op case
        (REFRESH_TOPICS already prepared this set, and START hands us
        the same one) skip the round-trip entirely.
        """
        new_set = tuple(sorted(topics))
        if new_set == self._last_prepared_topics:
            return
        self._rosbag.prepare_rosbag(topics=topics)
        self._last_prepared_topics = new_set

    def _ensure_video_pipeline(self, robot_type: str) -> None:
        """Build or reconfigure the persistent video/camera_info subscriptions.

        Called from ``_do_refresh_topics`` whenever the orchestrator
        forwards a REFRESH_TOPICS with a robot_type. First call builds
        the subscriptions; subsequent calls with the same robot_type
        are no-ops; a different robot_type triggers reconfigure on both
        components.
        """
        if not robot_type:
            return
        if self._video_robot_type == robot_type and (
            self._video_recorder is not None or self._camera_info is not None
        ):
            return

        image_topics, camera_info_topics, rotations = self._resolve_video_topics(
            robot_type)
        self._last_image_topics = image_topics
        self._last_camera_info_topics = camera_info_topics
        self._last_camera_rotations = rotations

        if self._video_recorder is None:
            if image_topics:
                self._video_recorder = VideoRecorder(
                    node=self._node, cameras=image_topics,
                    callback_group=getattr(self._node, 'io_callback_group', None),
                    camera_source=self._camera_source,
                )
        else:
            try:
                self._video_recorder.reconfigure(image_topics)
            except Exception as exc:  # noqa: BLE001
                self._node.get_logger().error(
                    f'VideoRecorder.reconfigure failed: {exc!r}')

        if self._camera_info is None:
            if camera_info_topics:
                self._camera_info = CameraInfoSnapshot(
                    node=self._node, camera_info_topics=camera_info_topics,
                    callback_group=getattr(self._node, 'io_callback_group', None),
                )
        else:
            try:
                self._camera_info.reconfigure(camera_info_topics)
            except Exception as exc:  # noqa: BLE001
                self._node.get_logger().error(
                    f'CameraInfoSnapshot.reconfigure failed: {exc!r}')

        self._video_robot_type = robot_type
        self._node.get_logger().info(
            f'Video pipeline ready for robot_type={robot_type!r} '
            f'(cameras={len(image_topics)}, '
            f'camera_info={len(camera_info_topics)})')

    def _resolve_video_topics(self, robot_type: str):
        """Return ``(image_topics, camera_info_topics, rotations)`` for a robot.

        ``image_topics`` and ``camera_info_topics`` are ``{cam_name: topic}``
        dicts. ``rotations`` is ``{cam_name: degrees}`` (0/90/180/270) so
        the recorder can stash it in ``episode_info.json`` and the
        background transcoder can apply ``-vf transpose=N`` later.

        Loads the robot section from the yaml on every call rather than
        caching — recording is infrequent enough that the IO is
        negligible.
        """
        try:
            section = robot_schema.load_robot_section(robot_type)
        except Exception as exc:
            self._node.get_logger().error(
                f'Failed to load robot section for {robot_type!r}: {exc!r}')
            return {}, {}, {}
        image_groups = robot_schema.get_image_topics(section)
        image_topics = {
            cam: cfg['topic'] for cam, cfg in image_groups.items()
        }
        rotations = {
            cam: int(cfg.get('rotation_deg', 0) or 0)
            for cam, cfg in image_groups.items()
        }
        camera_info_topics = robot_schema.get_camera_info_topics(section)
        return image_topics, camera_info_topics, rotations

    def _do_start(self, request, response):
        if self._finish_episode_in_progress():
            return self._reject(request, response, 'START blocked: episode archive still running')
        if not request.robot_type:
            return self._reject(request, response, 'START requires robot_type')
        if not self._rosbag.is_available():
            return self._reject(request, response, 'rosbag_recorder service unavailable')
        dm = self._ensure_data_manager(request.task_info, request.robot_type)
        if dm.is_recording():
            response.success = False
            response.message = 'START blocked: recording already active'
            self._node.get_logger().warning(recording_message(response.message))
            return response
        if request.command == RecordingCommand.Request.START_SEGMENT:
            if not self._validate_start_segment(dm, request, response):
                return response
            dm.set_current_subtask_index(int(request.segment_index))

        # rosbag_recorder is normally prepared at REFRESH_TOPICS time
        # (= robot_type selection) — _prepare_rosbag_topics short-circuits
        # when the topic set hasn't changed, so this call is a no-op in
        # the common case. If REFRESH_TOPICS never ran (tests, recovery)
        # and request.topics is empty, warn so the caller knows the bag
        # will be empty.
        topics = list(request.topics or [])
        if topics:
            self._prepare_rosbag_topics(topics)
        elif not self._last_prepared_topics:
            self._node.get_logger().warn(
                'START: topics[] empty and rosbag never prepared — '
                'caller should populate from '
                'orchestrator.Communicator.get_mcap_topics().')

        if getattr(request.task_info, 'task_type', '') == 'inference':
            from shared.inference_recording import validate_folder
            root = Path(dm._save_rosbag_path)
            root.mkdir(parents=True, exist_ok=True)
            validate_folder(root.parent, dm._task_info.task_num, request.robot_type)
            # Reserve the whole episode, not only its segment. A cached manager
            # must never reuse a slot created by another writer in the meantime.
            dm._full_episode_dir(dm.get_current_full_episode_index()).mkdir(exist_ok=False)
        rosbag_path = dm.get_save_rosbag_path(allow_idle=True)
        if not rosbag_path:
            return self._reject(request, response, 'Failed to resolve rosbag path')

        episode_dir = Path(rosbag_path)
        if (getattr(request.task_info, 'task_type', '') == 'inference'
                and episode_dir.exists() and any(episode_dir.iterdir())):
            raise ValueError(f'Refusing to overwrite an existing episode: {episode_dir}')
        rosbag_started = False
        dm_started = False
        try:
            # Recording format v2: per-camera MP4 writers + one-shot
            # camera_info snapshotter live in ``videos/`` and ``camera_info/``
            # subdirs of the rosbag episode dir. Spin them up AFTER the
            # rosbag service starts — rosbag_recorder's storage plugin
            # treats the URI as a fresh bag root and may rewrite it on open,
            # which would wipe any subdirectory we created first.
            self._rosbag.start_rosbag(rosbag_uri=rosbag_path)
            rosbag_started = True

            episode_dir.mkdir(parents=True, exist_ok=True)

            # Subscriptions were built up-front in REFRESH_TOPICS, so START
            # only opens the per-episode writers. Defensive ensure for the
            # rare case where START arrived without a preceding
            # REFRESH_TOPICS (tests, recovery paths) — same robot_type re-
            # entry is a no-op inside _ensure_video_pipeline.
            self._ensure_video_pipeline(request.robot_type)
            if self._video_recorder is not None:
                self._video_recorder.start_episode(episode_dir)
            if self._camera_info is not None:
                self._camera_info.start_episode(episode_dir)

            dm.start_recording()
            dm_started = True
            self._writers_stopped = False
            self._inference_archive_pending = False
        except Exception as exc:  # noqa: BLE001
            self._cleanup_failed_start(
                episode_dir=episode_dir,
                data_manager=dm if dm_started else None,
                rosbag_started=rosbag_started,
            )
            if getattr(request.task_info, 'task_type', '') == 'inference':
                # Release only an empty reservation owned by this failed START.
                # Any surviving data keeps the slot protected from overwrite.
                for directory in (episode_dir.parent, episode_dir.parent.parent):
                    try:
                        directory.rmdir()
                    except FileNotFoundError:
                        pass
                    except OSError:
                        break
            response.success = False
            response.message = f'START failed: {exc}'
            self._node.get_logger().error(recording_message(response.message))
            self._publish_umbrella_status(
                DataOperationStatus.FAILED, 'START', response.message)
            return response
        self._rosbag.publish_action_event('start')

        self._node.get_logger().info(recording_message(
            f'Recording started | service={self.SERVICE_NAME} path={rosbag_path}'))
        self._publish_umbrella_status(
            DataOperationStatus.RUNNING, 'START',
            f'Recording started at {rosbag_path}')

        response.success = True
        response.message = 'Recording started'
        return response

    def _cleanup_failed_start(
        self,
        *,
        episode_dir: Path,
        data_manager: Optional[DataManager],
        rosbag_started: bool,
    ) -> None:
        """Best-effort rollback for failures after rosbag START.

        START spans multiple resources: rosbag, per-camera writers, and
        DataManager state. If any writer setup fails after rosbag has opened
        the directory, leaving the bag active would make the next user action
        operate on a half-started recording. Roll back everything we may have
        touched and let the caller return a failed START response.
        """
        try:
            self._stop_video_writer()
            self._discard_camera_snapshot()
        except Exception as exc:  # pragma: no cover - defensive
            self._node.get_logger().warning(
                f'Failed-start writer cleanup raised: {exc!r}')

        if rosbag_started:
            try:
                self._rosbag.stop_and_delete_rosbag()
            except Exception as exc:  # noqa: BLE001
                self._node.get_logger().warning(
                    f'Failed-start rosbag cleanup raised: {exc!r}')

        if episode_dir.exists():
            try:
                shutil.rmtree(episode_dir)
            except Exception as exc:  # noqa: BLE001
                self._node.get_logger().warning(
                    f'Failed-start episode cleanup raised: {episode_dir}: {exc!r}')

        if data_manager is not None:
            try:
                data_manager.discard_recording(reset_subtask_index=False)
            except Exception as exc:  # pragma: no cover - defensive
                self._node.get_logger().warning(
                    f'Failed-start DataManager cleanup raised: {exc!r}')

    def _do_set_task_info(self, request, response):
        if not request.robot_type:
            response.success = True
            response.message = 'task_info cached upstream; robot_type not set yet'
            return response
        self._ensure_data_manager(request.task_info, request.robot_type)
        self._publish_recording_status()
        response.success = True
        response.message = 'task_info cached'
        return response

    def _ensure_transcoder(self) -> TranscodeWorker:
        if self._transcoder is None:
            self._transcoder = TranscodeWorker(logger=self._node.get_logger())
        return self._transcoder

    def _submit_transcode(self, episode_dir):
        """Fire-and-forget queue a finished episode for H.264 transcoding.

        Defensive: any failure to enqueue is logged but never propagated
        — STOP/FINISH must always succeed from the caller's perspective.
        The pending raw MJPEG remains on disk so a future ``submit_pending_recovery``
        call (on next service start) will retry.
        """
        # A callback can run after a different recording command has started.
        context = recording_message(f'service={self.SERVICE_NAME}')
        try:
            worker = self._ensure_transcoder()
        except Exception as exc:
            self._node.get_logger().error(
                f"Transcoder pool unavailable: {exc!r}; "
                f"episode {episode_dir} will need manual transcode | {context}"
            )
            return
        try:
            worker.submit(episode_dir, on_complete=partial(self._on_transcode_done, context=context))
        except Exception as exc:
            self._node.get_logger().error(
                f"Transcoder submit failed for {episode_dir}: {exc!r} | {context}"
            )

    def _on_transcode_done(self, result, *, context='recovery=true'):
        if result.success:
            self._node.get_logger().info(
                f"Transcode done: {result.episode_dir} "
                f"({len(result.cameras_done)} cameras, "
                f"{result.elapsed_sec:.1f}s, {result.encoder}) | {context}"
            )
        else:
            self._node.get_logger().error(
                f"Transcode failed: {result.episode_dir} "
                f"failures={result.cameras_failed} error={result.error} | {context}"
            )

    def resume_pending_transcodes(self, workspace_root):
        """Called by cyclo_data_node on startup — process any episodes
        left in pending/running state after a previous crash."""
        try:
            worker = self._ensure_transcoder()
            futures = worker.submit_pending_recovery(
                workspace_root, on_complete=self._on_transcode_done,
            )
            if futures:
                self._node.get_logger().info(
                    f"Resumed {len(futures)} pending transcode job(s) under {workspace_root}"
                )
        except Exception as exc:
            self._node.get_logger().error(
                f"Transcoder resume scan failed: {exc!r}"
            )

    def _stop_video_writer(self):
        self._last_video_stats = {}
        if self._video_recorder is not None:
            try:
                self._last_video_stats = self._video_recorder.stop_episode() or {}
            except Exception as exc:  # pragma: no cover - defensive
                self._node.get_logger().error(
                    recording_message(f'VideoRecorder.stop_episode raised: {exc!r}'))

    def _discard_camera_snapshot(self):
        self._last_camera_info_files = {}
        if self._camera_info is not None:
            self._camera_info.discard_episode()

    def _stop_episode_writers(self):
        """Drain video and save available calibration; keep subscriptions alive."""
        self._stop_video_writer()
        self._last_camera_info_files = {}
        if self._camera_info is not None:
            try:
                produced = self._camera_info.stop_episode() or {}
                self._last_camera_info_files = {
                    cam: str(p) for cam, p in produced.items()
                }
            except Exception as exc:  # pragma: no cover - defensive
                self._node.get_logger().error(
                    recording_message(f'CameraInfoSnapshot.stop_episode raised: {exc!r}'))

    def _stop_writers_for_save(self):
        # A failed metadata write retains the session and its original video stats.
        if not self._writers_stopped:
            self._rosbag.stop_rosbag()
            self._stop_episode_writers()
            self._writers_stopped = True

    def _do_stop_and_save(self, request, response, command_name: str, event: str):
        """STOP / FINISH / MOVE_TO_NEXT — save metadata, stop rosbag,
        stop DataManager, fire action_event.

        No-op (without raising) when no recording is active. The
        inference page's Clear button forwards FINISH to land here even
        when only inference (no recording) was running; without this
        guard the 'finish' action_event would fire and the UI's
        ACTION_VOICE_MAP would play "Recording finished" — confusing in
        an inference-only context.
        """
        if command_name == 'FINISH' and not self._validate_finish_target(request, response, active=True):
            return response
        if self._data_manager is None:
            if command_name == 'STOP_SEGMENT':
                return self._reject(request, response, f'{command_name}: no active recording session')
            response.success = True
            response.message = f'{command_name}: no DataManager — no-op'
            return response
        if not self._data_manager.is_recording():
            if command_name == 'STOP_SEGMENT':
                return self._reject(request, response, f'{command_name}: no active recording')
            response.success = True
            response.message = f'{command_name}: no active recording — no-op'
            return response
        if command_name == 'STOP_SEGMENT' and not self._validate_active_segment(
                request, response, command_name):
            return response

        if getattr(getattr(self._data_manager, '_task_info', None), 'task_type', '') == 'inference':
            return self._save_inference_episode(request, response, event)

        episode_dir = Path(self._data_manager.get_save_rosbag_path() or '')
        self._stop_writers_for_save()

        self._data_manager.save_robotis_metadata(
            urdf_path=getattr(request, 'urdf_path', '') or '',
            video_stats=self._last_video_stats,
            camera_info_files=self._last_camera_info_files,
            camera_rotations=self._last_camera_rotations,
            image_topics=self._last_image_topics,
            camera_info_topics=self._last_camera_info_topics,
        )

        is_segmented_storage = bool(
            getattr(self._data_manager, '_segmented_storage_mode', False)
        )
        finishes_full_episode = command_name not in (
            'MOVE_TO_NEXT', 'STOP_SEGMENT',
        )

        # Fire the H.264 transcode in the background for normal episodes.
        # Segmented recordings are archived into their full-episode folder
        # on FINISH_EPISODE/FINISH, so per-segment video transcodes would
        # race with that archival cleanup.
        if (not is_segmented_storage
                and episode_dir.exists()
                and (episode_dir / 'videos').exists()):
            self._submit_transcode(episode_dir)

        self._data_manager.stop_recording(
            finish_full_episode=(
                finishes_full_episode and not is_segmented_storage
            )
        )
        if is_segmented_storage and finishes_full_episode:
            self._start_finish_episode_thread(self._data_manager)
        self._rosbag.publish_action_event(event)

        if not (is_segmented_storage and finishes_full_episode):
            # The archive worker owns the terminal status for a final save.
            self._node.get_logger().info(recording_message(
                f'{command_name} saved | service={self.SERVICE_NAME} path={episode_dir}'))
            self._publish_umbrella_status(
                DataOperationStatus.COMPLETED, command_name,
                f'{command_name} saved — '
                f'next_episode={self._data_manager._record_episode_count}')

        response.success = True
        response.message = {
            'STOP': 'Recording stopped and saved',
            'FINISH': 'Recording finished and saved',
            'MOVE_TO_NEXT': 'Episode saved',
            'STOP_SEGMENT': 'Subtask saved',
        }.get(command_name, f'{command_name} completed')
        return response

    def _save_inference_episode(self, request, response, event):
        """Keep recording ownership until metadata and archival both succeed."""
        dm = self._data_manager
        self._stop_writers_for_save()
        if not getattr(self, '_inference_archive_pending', False):
            dm.save_robotis_metadata(
                urdf_path=getattr(request, 'urdf_path', '') or '',
                video_stats=self._last_video_stats,
                camera_info_files=self._last_camera_info_files,
                camera_rotations=self._last_camera_rotations,
                image_topics=self._last_image_topics,
                camera_info_topics=self._last_camera_info_topics,
            )
            self._inference_archive_pending = True
        archived_dir = dm.finish_full_episode()
        if archived_dir is None:
            raise RuntimeError('Inference episode archive did not produce an episode')
        dm.stop_recording(finish_full_episode=False)
        self._inference_archive_pending = False
        if (Path(archived_dir) / 'videos').exists():
            self._submit_transcode(Path(archived_dir))
        try:
            self._rosbag.publish_action_event(event)
            self._publish_umbrella_status(
                DataOperationStatus.COMPLETED, 'STOP', 'Inference recording saved')
        except Exception as exc:
            self._node.get_logger().warning(f'Saved recording notification failed: {exc}')
        response.success = True
        response.message = 'Inference recording saved'
        return response

    def _do_discard_saved_segment(self, request, response):
        if self._data_manager is None:
            return self._reject(request, response, 'DISCARD_SEGMENT: no DataManager yet')
        if self._finish_episode_in_progress():
            return self._reject(request, response, 'DISCARD_SEGMENT: episode archive still running')
        if self._data_manager.is_recording():
            return self._reject(request, response, 'DISCARD_SEGMENT: stop/cancel active recording first')
        segment_index = int(request.segment_index)
        deleted = self._data_manager.discard_saved_subtask(segment_index)
        response.success = True
        response.message = (
            f'Subtask {segment_index + 1} discarded'
            if deleted else 'No saved subtask found to discard'
        )
        self._publish_umbrella_status(
            DataOperationStatus.CANCELLED, 'DISCARD_SEGMENT',
            response.message)
        return response

    def _validate_finish_target(self, request, response, *, active):
        """A delayed UI Save must not stop another segment or archive another task."""
        task = getattr(request, 'task_info', None)
        targets = [tag.partition(':')[2] for tag in (getattr(task, 'tags', None) or [])
                   if tag.partition(':')[0].strip() in ('recording_full_episode_index', 'full_episode_index')]
        if not targets:
            return True  # Untargeted legacy commands retain their original contract.
        dm = self._data_manager
        owner = getattr(dm, '_task_info', None)
        if (len(targets) != 1 or not targets[0].isascii() or not targets[0].isdigit()
                or dm is None or owner is None or owner.task_type != 'record'
                or (owner.task_num, owner.task_name) != (task.task_num, task.task_name)
                or dm.get_current_full_episode_index() != int(targets[0])):
            self._reject(request, response, 'Save target does not match the current recording episode')
            return False
        if active:
            if not dm.is_recording() or dm.missing_subtasks_for_full_episode() != [request.segment_index]:
                self._reject(request, response, 'Final Save requires the last unsaved subtask to be recording')
                return False
            return self._validate_active_segment(request, response, 'FINISH')
        return True

    def _do_finish_episode(self, request, response):
        if not self._validate_finish_target(request, response, active=False):
            return response
        if self._data_manager is None:
            return self._reject(request, response, 'FINISH_EPISODE: no DataManager yet')
        if self._data_manager.is_recording():
            return self._reject(request, response, 'FINISH_EPISODE: save active subtask first')
        archive_errors = self._archive_errors_for_finish(self._data_manager)
        if archive_errors:
            response.success = False
            response.message = 'FINISH_EPISODE: ' + '; '.join(archive_errors)
            self._node.get_logger().warning(recording_message(response.message))
            return response
        if not self._start_finish_episode_thread(self._data_manager):
            response.success = True
            response.message = 'Episode finish already in progress'
            return response
        response.success = True
        response.message = 'Episode finish started'
        return response

    def _do_discard_episode(self, request, response):
        if self._data_manager is None:
            return self._reject(request, response, 'DISCARD_EPISODE: no DataManager yet')
        if self._finish_episode_in_progress():
            return self._reject(request, response, 'DISCARD_EPISODE: episode archive still running')
        target_full_idx = self._extract_full_episode_index(request)

        def discard_saved():
            if target_full_idx is not None:
                return self._data_manager.discard_full_episode(target_full_idx)
            return self._data_manager.discard_current_full_episode()

        if self._data_manager.is_recording():
            if target_full_idx is not None:
                active_idx = self._data_manager.get_current_full_episode_index()
                if target_full_idx != active_idx:
                    return self._reject(
                        request, response,
                        f'DISCARD_EPISODE: active episode is {active_idx}, '
                        f'but request targeted {target_full_idx}')
            response = self._do_discard(
                request,
                response,
                event='cancel',
                reset_subtask_index=True,
            )
            if not response.success:
                return response
            deleted = discard_saved()
            response.message = (
                f'Episode discarded ({deleted} saved subtask(s) removed)'
                if deleted else 'Episode discarded'
            )
            self._publish_umbrella_status(
                DataOperationStatus.CANCELLED, 'DISCARD_EPISODE',
                response.message)
            return response
        deleted = discard_saved()
        response.success = True
        response.message = (
            f'Episode discarded ({deleted} saved subtask(s) removed)'
            if deleted else 'No saved subtasks found to discard'
        )
        self._publish_umbrella_status(
            DataOperationStatus.CANCELLED, 'DISCARD_EPISODE',
            response.message)
        return response

    @staticmethod
    def _extract_full_episode_index(request):
        encoded = int(getattr(request, 'segment_index', 0) or 0)
        if encoded > 0:
            return encoded - 1

        # Transitional compatibility: intermediate builds may have carried
        # the explicit target via generated fields or TaskInfo tags.
        if bool(getattr(request, 'has_full_episode_index', False)):
            return int(getattr(request, 'full_episode_index', 0))
        task_info = getattr(request, 'task_info', None)
        for tag in getattr(task_info, 'tags', []) or []:
            text = str(tag)
            if ':' not in text:
                continue
            key, value = text.split(':', 1)
            if key.strip() in {'recording_full_episode_index', 'full_episode_index'}:
                try:
                    return int(value)
                except (TypeError, ValueError):
                    return None
        return None

    def _do_cancel_with_review(self, request, response, event: str):
        """RERECORD — stop current episode and save (no review flag).

        Historically this also stamped ``needs_review=True`` on the
        episode_info.json, but that field has been removed (downstream
        tooling never consumed it). RERECORD now behaves like STOP
        save-wise; the path is kept distinct because the action_event
        the orchestrator publishes here is ``cancel`` rather than
        ``finish``, which other consumers may still discriminate on.
        """
        if self._data_manager is None:
            return self._reject(request, response, 'RERECORD: no active recording session')

        retrying_save = self._writers_stopped and self._data_manager.is_recording()
        self._stop_writers_for_save()

        if request.urdf_path or retrying_save:
            self._data_manager.save_robotis_metadata(
                urdf_path=request.urdf_path,
                video_stats=self._last_video_stats,
                camera_info_files=self._last_camera_info_files,
                camera_rotations=self._last_camera_rotations,
                image_topics=self._last_image_topics,
                camera_info_topics=self._last_camera_info_topics,
            )

        self._data_manager.stop_recording()
        self._rosbag.publish_action_event(event)

        self._publish_umbrella_status(
            DataOperationStatus.CANCELLED, 'RERECORD',
            'Recording cancelled — data saved')

        response.success = True
        response.message = 'Recording cancelled (data saved)'
        return response

    def _do_cancel(self, request, response):
        """CANCEL — discard the active episode entirely.

        On active recording: delete the on-disk bag + mp4/yaml
        siblings and leave the episode counter where it was so the
        slot is reused next START.

        On idle (no active recording): there's nothing to discard.
        Previously this path toggled the prior episode's
        ``needs_review`` flag, but that flag was removed (downstream
        never read it), so idle CANCEL now responds with a no-op.
        """
        if self._data_manager is None:
            return self._reject(request, response, 'CANCEL: no DataManager yet')

        if self._data_manager.is_recording():
            if (
                request.command == RecordingCommand.Request.CANCEL_SEGMENT
                and not self._validate_active_segment(request, response, 'CANCEL_SEGMENT')
            ):
                return response
            return self._do_discard(request, response, event='cancel')

        is_segment_cancel = (
            request.command == RecordingCommand.Request.CANCEL_SEGMENT
        )
        if is_segment_cancel:
            self._reject(request, response, 'CANCEL_SEGMENT: no active recording')
        else:
            response.success = True
            response.message = 'CANCEL: no active recording — nothing to discard'
        self._publish_umbrella_status(
            DataOperationStatus.IDLE, 'CANCEL', response.message)
        return response

    def _do_discard(
        self,
        request,
        response,
        event: str,
        reset_subtask_index: bool = False,
    ):
        """Active-recording CANCEL — drop the episode without saving.

        Order matters: drain VideoRecorder writers
        first so no ffmpeg subprocess is still holding files open in
        ``episode_dir``, then tell rosbag_recorder to stop and delete
        the bag (which removes ``episode_dir`` outright), then defensively
        rmtree anything that survived (e.g. if rosbag's delete was
        partial). Finally flip DataManager to idle *without* bumping
        the episode counter so the next START reuses the same slot.
        """
        if self._data_manager is None:
            return self._reject(request, response, 'CANCEL: no active recording session')

        try:
            episode_dir = self._data_manager.active_discard_path()
        except ValueError as exc:
            return self._reject(request, response, f'CANCEL: {exc}')

        # 1. Close mp4/parquet writers + ffmpeg before the bag dir is
        #    deleted underneath them.
        inference_recording = getattr(
            getattr(self._data_manager, '_task_info', None), 'task_type', '') == 'inference'
        already_stopped = self._writers_stopped
        if not already_stopped:
            self._stop_video_writer()

        # 2. rosbag_recorder stops + removes its bag directory
        #    (= episode_dir). Synchronous so we don't race with step 3.
        try:
            if not already_stopped:
                self._rosbag.stop_and_delete_rosbag()
            if inference_recording:
                self._writers_stopped = True
        except Exception as exc:  # noqa: BLE001
            if inference_recording:
                raise
            self._node.get_logger().warning(
                recording_message(f'stop_and_delete_rosbag failed: {exc!r} | path={episode_dir}'))

        # Once bag deletion is accepted the path can already be gone.
        # Do not let shutdown write calibration there if the final sweep fails.
        if not already_stopped:
            self._discard_camera_snapshot()

        # 3. Belt-and-braces: if anything (videos/, camera_info/, stray
        #    .mcap.tmp from a crash) survived, sweep it.
        if episode_dir.exists():
            try:
                shutil.rmtree(episode_dir)
            except Exception as exc:  # noqa: BLE001
                if inference_recording or already_stopped:
                    raise
                self._node.get_logger().warning(
                    recording_message(f'episode_dir cleanup failed: {exc!r} | path={episode_dir}'))

        # 4. Flip session to idle without bumping the episode counter.
        self._data_manager.discard_recording(
            reset_subtask_index=reset_subtask_index,
        )
        self._node.get_logger().info(recording_message(
            f'Recording cancelled | service={self.SERVICE_NAME} path={episode_dir}'))
        self._inference_archive_pending = False
        try:
            self._rosbag.publish_action_event(event)
            self._publish_umbrella_status(
                DataOperationStatus.CANCELLED, 'CANCEL',
                f'Recording discarded — episode removed: {episode_dir.name}')
        except Exception as exc:
            if not inference_recording:
                raise
            self._node.get_logger().warning(f'Discard notification failed: {exc}')

        response.success = True
        response.message = 'Recording discarded'
        return response

    def _validate_active_segment(self, request, response, command_name: str) -> bool:
        if self._data_manager is None:
            return True
        if not bool(getattr(self._data_manager, '_segmented_storage_mode', False)):
            return True
        requested = int(getattr(request, 'segment_index', 0) or 0)
        getter = getattr(self._data_manager, 'get_current_subtask_index', None)
        active = int(
            getter() if callable(getter)
            else getattr(self._data_manager, '_current_subtask_index', 0)
        )
        if requested == active:
            return True
        response.success = False
        response.message = (
            f'{command_name}: active subtask is {active}, '
            f'but request targeted {requested}'
        )
        self._node.get_logger().warning(recording_message(response.message))
        return False

    def _validate_start_segment(self, data_manager, request, response) -> bool:
        if not bool(getattr(data_manager, '_segmented_storage_mode', False)):
            return True

        requested = int(getattr(request, 'segment_index', 0) or 0)
        missing_getter = getattr(
            data_manager,
            'missing_subtasks_for_full_episode',
            None,
        )
        if callable(missing_getter):
            missing = [int(idx) for idx in missing_getter()]
        else:
            current_getter = getattr(data_manager, 'get_current_subtask_index', None)
            missing = [
                int(
                    current_getter() if callable(current_getter)
                    else getattr(data_manager, '_current_subtask_index', 0)
                )
            ]

        if not missing:
            response.success = False
            response.message = (
                'START_SEGMENT: current episode already has all subtasks; '
                'finish or discard episode before starting again'
            )
            self._node.get_logger().warning(recording_message(response.message))
            return False

        expected = missing[0]
        if requested == expected:
            return True

        response.success = False
        response.message = (
            f'START_SEGMENT: next available subtask is {expected}, '
            f'but request targeted {requested}'
        )
        self._node.get_logger().warning(recording_message(response.message))
        return False

    @staticmethod
    def _archive_errors_for_finish(data_manager) -> list[str]:
        if not bool(getattr(data_manager, '_segmented_storage_mode', False)):
            return []
        errors_getter = getattr(
            data_manager,
            'full_episode_archive_errors',
            None,
        )
        if callable(errors_getter):
            return [str(error) for error in errors_getter()]

        missing_getter = getattr(
            data_manager,
            'missing_subtasks_for_full_episode',
            None,
        )
        if not callable(missing_getter):
            return []
        missing = [int(idx) for idx in missing_getter()]
        return [f'missing subtask(s) {missing}'] if missing else []

    def _do_skip_task(self, request, response):
        # Orchestrator never defined SKIP_TASK dispatch in send_command —
        # the command exists in RecordingCommand.srv for UI completeness.
        # TODO(C2d-follow-up): define semantics with user (skip without save
        # + advance to next task? requires orchestrator coordination).
        response.success = True
        response.message = 'SKIP_TASK acknowledged — no-op (pending design)'
        self._publish_umbrella_status(
            DataOperationStatus.IDLE, 'SKIP_TASK', response.message)
        return response

    def _do_pause(self, request, response):
        # DataManager does not currently expose a pause() method. PAUSE
        # is new in RecordingCommand.srv (PLAN §10.3 D8). For now this
        # is a status-only acknowledgement.
        # TODO(C2d-follow-up): extend DataManager with pause/resume,
        # or gate pause via orchestrator's operation_mode transitions.
        response.success = True
        response.message = 'PAUSE acknowledged — no-op (DataManager pause pending)'
        self._publish_umbrella_status(
            DataOperationStatus.RUNNING, 'PAUSE', response.message)
        return response

    def _do_resume(self, request, response):
        response.success = True
        response.message = 'RESUME acknowledged — no-op (DataManager resume pending)'
        self._publish_umbrella_status(
            DataOperationStatus.RUNNING, 'RESUME', response.message)
        return response
