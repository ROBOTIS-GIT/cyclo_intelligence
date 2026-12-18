#!/usr/bin/env python3
#
# Copyright 2025 ROBOTIS CO., LTD.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Author: Dongyun Kim, Seongwoo Kim

from datetime import datetime
from copy import deepcopy
from contextlib import contextmanager
import glob
import json
import math
import os
from pathlib import Path
from queue import Empty, Full, Queue
import threading
import time
import traceback
import uuid
from typing import Optional
from urllib.parse import urlsplit

from ament_index_python.packages import get_package_share_directory
from interfaces.msg import (
    BrowserItem,
    DataOperationStatus,
    InferenceStatus,
    TaskInfo,
    TrainingStatus,
)
from interfaces.srv import (
    BrowseFile,
    GetDatasetList,
    GetHFUser,
    GetModelWeightList,
    GetPolicyList,
    GetReplayData,
    GetRobotInfo,
    GetRobotTypeList,
    GetTrainingInfo,
    GetUserList,
    HFEndpointList,
    RecordingCommand,
    SelectHFEndpoint,
    SendCommand,
    SendTrainingCommand,
    SetHFUser,
    SetRobotType,
)

from orchestrator.internal.communication.communicator import Communicator
from orchestrator.internal.communication.cyclo_data_client import CycloDataClient
from orchestrator.internal.communication.inference_recording import InferenceRecording
from orchestrator.operations_log import redact_credentials
from shared.policy_catalog import execution_mode
from shared.recording_contract import MANUAL_RECORDING
# DataManager is imported only for its whoami_huggingface @staticmethod
# used by set_hf_user / get_hf_user callbacks. Session-state ownership
# lives in cyclo_data.RecordingService (Step 3 Part C2d).
# TODO(post-C2d): relocate whoami_huggingface to cyclo_data.hub and drop
# this import.
from cyclo_data.recorder.session_manager import DataManager
from cyclo_data.hub.endpoint_store import HFEndpointStore
from cyclo_data.recorder.replay_handler import ReplayDataHandler
from orchestrator.internal.communication.container_service_client import (
    ContainerServiceClient,
)
from orchestrator.internal.communication.inference_mode import (
    canonical_policy_parameters_json,
    inference_runtime_signature,
    inference_timing_from_task_info,
    publish_to_robot_from_task_info,
)
from orchestrator.timer.timer_manager import TimerManager
from orchestrator.training.zenoh_training_manager import ZenohTrainingManager
from orchestrator.internal.file_browser.file_browse_utils import FileBrowseUtils
from shared.robot_configs import schema as robot_schema
from cyclo_data.visualization.video_file_server import VideoFileServer

import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node


def _env_int(name, default):
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return int(default)


class OrchestratorNode(Node):
    # Define operation modes (constants taken from Communicator)

    DEFAULT_SAVE_ROOT_PATH = Path.home() / '.cache/huggingface/lerobot'
    DEFAULT_TOPIC_TIMEOUT = 5.0  # seconds
    PUB_QOS_SIZE = 10
    TRAINING_STATUS_TIMER_FREQUENCY = 0.5  # seconds
    VIDEO_SERVER_PORT = _env_int('CYCLO_VIDEO_SERVER_PORT', '7082')

    class RosbagNotReadyException(Exception):
        """Exception raised when rosbag recording cannot start yet."""

        pass

    def __init__(self):
        # Phase 4: yaml is now nested (observation.images.<cam>.topic, …) —
        # let rclpy auto-declare every override that comes in via the
        # launch's parameters file so init_ros_params can read groups
        # back via get_parameters_by_prefix instead of declaring each
        # name by hand.
        super().__init__(
            'orchestrator',
            automatically_declare_parameters_from_overrides=True,
        )
        self.get_logger().info('Start Cyclo Intelligence Orchestrator')

        # Callback groups for MultiThreadedExecutor.
        # Separating service servers from service clients prevents deadlock
        # when a service callback needs to call another service (e.g., FINISH
        # calling /groot/stop).
        self._service_cb_group = MutuallyExclusiveCallbackGroup()
        self._task_cb_group = ReentrantCallbackGroup()
        self._client_cb_group = ReentrantCallbackGroup()

        # _state_lock protects the session-state group below:
        #   on_recording / on_inference / start_recording_time
        #   is_training / training_thread / training_manager
        #   container_service_client
        # These are written by the inference daemon thread
        # (_load_and_start in user_interaction_callback) and the training
        # daemon thread, while service callbacks (MutuallyExclusive on
        # _service_cb_group) and subscription / timer callbacks (Reentrant
        # on _client_cb_group) read them. Without serialisation
        # _teardown_inference_client can null container_service_client
        # mid-call, and the joystick / user_interaction TOCTOU on
        # (on_recording, on_inference) can branch on stale state.
        #
        # IMPORTANT: never hold this lock across a ROS service call /
        # .call() / .call_async() — it would deadlock with any callback
        # that needs to acquire it. The lock only brackets pointer
        # reads/writes and the snapshot helper.
        self._state_lock = threading.RLock()
        # UI service callbacks and joystick subscriptions can both forward
        # recording commands; serialize those calls without holding state_lock.
        self._recording_command_lock = threading.RLock()
        self._recording_command_depth = 0
        self._pending_recording_command = None
        self._recording_status_events = Queue(maxsize=32)
        # Serialize commands within each subsystem without making an inference
        # Stop wait for recorder I/O (or making Record wait for model loading).
        self._inference_command_lock = threading.RLock()
        self._conversion_command_lock = threading.RLock()
        self._loaded_inference_instruction = None
        self._recording_task_info = None
        self._recording_start_command = None
        self._recording_finishing = False
        self._recording_archive_request_id = ''
        # LOAD/START and STOP/UNLOAD must not cross in flight. The UI can send
        # Clear then Start faster than the policy container can release CUDA.
        self._inference_lifecycle_lock = threading.Lock()

        self.params = None
        self.robot_section = None
        self.robot_type = ''
        self.on_recording = False
        self.on_inference = False

        self.robot_type_list = self.get_robot_type_list()
        self.start_recording_time: float = 0.0

        self.training_thread = None
        self.is_training = False
        self.training_status_timer = None

        # Session scratch — used by recording-command forwarder to skip
        # init_robot_control_parameters_from_user_task when the task
        # identity hasn't changed. Tracks the orchestrator's view of
        # "what task are we configured for?" (cyclo_data owns the live
        # DataManager separately).
        self._current_task_name: Optional[str] = None
        self._last_ui_task_info: Optional[TaskInfo] = None
        self._prepared_record_task_info: Optional[TaskInfo] = None
        self._prepared_inference_task_info: Optional[TaskInfo] = None
        self._trigger_record_active_segment_index = 0
        self._trigger_record_next_segment_index = 0

        self._init_core_components()

        self._init_ros_publisher()
        self._init_cyclo_data_bridge()
        self._init_ros_service()

        self._setup_timer_callbacks()
        self._start_inference_status_monitor()

        self.goal_repo_id = None

    def _init_core_components(self):
        self.communicator: Optional[Communicator] = None
        # DataManager ownership moved to cyclo_data.RecordingService
        # (Step 3 Part C2d-2/-5). Orchestrator forwards via CycloDataClient.
        self.timer_manager: Optional[TimerManager] = None
        self.heartbeat_timer: Optional[TimerManager] = None
        self.training_timer: Optional[TimerManager] = None
        # Zenoh managers for training (Docker container communication)
        self.training_manager: Optional[ZenohTrainingManager] = None
        # InferenceCommand service client — lazily (re)created per service
        # prefix (/lerobot, /groot, …). The container owns the policy life-
        # cycle + 100 Hz control loop (§5.5); orchestrator only dispatches
        # LOAD / START / PAUSE / RESUME / STOP / UNLOAD from UI commands.
        self.container_service_client: Optional[ContainerServiceClient] = None
        self._loaded_inference_policy_path: str = ''
        self._loaded_inference_policy_id: str = ''
        self._loaded_inference_policy_parameters_json: str = '{}'
        self._loaded_inference_publish_to_robot: bool = False
        self._loaded_inference_acceleration_mode: str = 'pytorch'
        self._loaded_inference_acceleration_engine_path: str = ''
        self._loaded_inference_action_request_mode: str = 'async'
        self._loaded_inference_control_hz: int = 100
        self._loaded_inference_inference_hz: int = 15
        self._loaded_inference_chunk_align_window_s: float = 0.3
        self._loaded_inference_initial_pose_sync: bool = False
        self._loaded_inference_initial_pose_sync_duration_s: float = 5.0
        self._initial_pose_sync_status_active = False
        self._initial_pose_sync_hold_pending: bool = False
        self._init_inference_status_monitor()

        # HF endpoint registry — orchestrator-owned because the
        # set/get/list/select_hf_endpoint services also read and mutate
        # it. The HfApiWorker itself and the /huggingface/status
        # publisher moved to cyclo_data.HubService (Step 3 Part C2c).
        self.hf_endpoint_store = HFEndpointStore()

        # MP4 Conversion Worker lifecycle moved to
        # cyclo_data.ConversionService (Step 3 Part C2e). orchestrator
        # forwards CONVERT_MP4 commands via CycloDataClient.start_conversion;
        # cyclo_data publishes record_phase=CONVERTING on
        # /data/recording/status directly for the UI (D18).

        # Initialize ReplayDataHandler for replay viewer
        self.replay_data_handler = ReplayDataHandler(logger=self.get_logger())

        # Initialize FileBrowseUtils for file browsing
        self.file_browse_utils = FileBrowseUtils(
            max_workers=8,
            logger=self.get_logger()
        )

        # Initialize Video File Server for replay viewer
        self._init_video_server()

    def _init_cyclo_data_bridge(self):
        """Wire the orchestrator ↔ cyclo_data bridge (Step 3 Part C2a+).

        C2a:  client wrapper + /data/status (umbrella) subscriber.
        D18:  /data/recording/status is now the UI-facing record-side
              topic — UI subscribes directly, no relay through
              orchestrator. The C2d-4 relay was retired when the phase
              field split into orthogonal record_phase / inference_phase
              (PLAN §10.3 D18, supersedes REVIEW §9.4).
        """
        self._cyclo_data = CycloDataClient(self, self._client_cb_group)
        self._inference_recording = InferenceRecording(self._cyclo_data)
        self._data_operation_status_sub = self.create_subscription(
            DataOperationStatus,
            MANUAL_RECORDING.operations,
            self._data_operation_status_callback,
            self.PUB_QOS_SIZE,
            callback_group=self._client_cb_group,
        )
        self.get_logger().info(
            'cyclo_data bridge initialised (CycloDataClient + '
            '/data/status subscriber active).'
        )

    def _snapshot_session_state(self):
        """Atomic read of (on_recording, on_inference) under _state_lock.

        Service / joystick callbacks that branch on both flags must read
        them together — otherwise the inference daemon thread can flip
        on_inference between the two bare reads and the wrong branch
        fires (e.g. "not recording" route while inference is starting).
        """
        with self._state_lock:
            return self.on_recording, self.on_inference

    def _set_session_active(self, *, on_recording=None, on_inference=None,
                             start_time=None):
        """Atomic write of any subset of (on_recording, on_inference,
        start_recording_time) under _state_lock. ``None`` means leave alone.
        """
        with self._state_lock:
            if on_recording is not None:
                self.on_recording = on_recording
            if on_inference is not None:
                self.on_inference = on_inference
            if start_time is not None:
                self.start_recording_time = start_time

    def _apply_cyclo_data_response(self, cd_result, response) -> None:
        """Mirror a CycloDataClient CallResult onto a SendCommand.Response.

        Small helper used by every Part C2d-4 forwarder branch so
        "cyclo_data said X" rides back on the SendCommand reply consistently.
        Preserves message-level detail when cyclo_data itself returned a
        structured response; falls back to the transport-level message
        (timeout / unreachable) when no response came back.
        """
        if cd_result.response is not None:
            response.success = bool(cd_result.response.success)
            response.message = (
                cd_result.response.message
                or cd_result.message
                or ''
            )
        else:
            response.success = False
            response.message = cd_result.message or 'cyclo_data call failed'

    def _forward_recording(self, command: int, task_info=None,
                           include_topics: bool = False,
                           segment_index: int = 0):
        """DRY helper for every recording forwarder site.

        Populates topics + urdf_path from orchestrator-owned state
        (Communicator's topic inventory, `self.params['urdf_path']`) so
        call sites stay one-liners.
        """
        topics = (
            self.communicator.get_mcap_topics()
            if include_topics and self.communicator is not None
            else []
        )
        urdf_path = self.params.get('urdf_path', '') if self.params else ''
        # Timeout never cancels remote work. Retain the receipt and reconcile it
        # before accepting another recording command, without blocking forever.
        with self._command_scope(self._recording_command_lock):
            result = self._cyclo_data.send_recording_command(
                command=command,
                task_info=(
                    task_info if task_info is not None
                    else self._last_ui_task_info
                ),
                robot_type=getattr(self, 'robot_type', ''),
                topics=topics,
                urdf_path=urdf_path,
                segment_index=segment_index,
                timeout_sec=5.0,
            )
            if getattr(result, 'outcome_unknown', False):
                self._pending_recording_command = {
                    'request_id': result.request_id, 'command': command,
                    'task_info': deepcopy(task_info), 'segment_index': segment_index,
                    'lifecycle': False,
                }
            return result

    @staticmethod
    def _task_info_record_signature(task_info: Optional[TaskInfo]):
        if task_info is None:
            return None
        return (
            str(getattr(task_info, 'task_type', '') or ''),
            str(getattr(task_info, 'task_num', '') or ''),
            str(getattr(task_info, 'task_name', '') or ''),
            tuple(
                str(item or '')
                for item in (getattr(task_info, 'subtask_instruction', []) or [])
            ),
        )

    def _validate_action_steps_edit(self, task_info):
        value = getattr(task_info, 'action_steps', 0)
        if type(value) is not int or not 0 <= value <= 2147483647:
            raise ValueError('Action Steps must be a non-negative integer (0 means all)')
        if value:
            policy_id = str(getattr(task_info, 'policy_id', '') or '')
            if not policy_id:
                service = str(getattr(task_info, 'service_type', '') or '')
                policy = str(getattr(task_info, 'policy_type', '') or '')
                policy_id = f'{service}:{policy}' if service and policy else ''
            if not policy_id:
                with self._state_lock:
                    previous = getattr(self, '_inference_settings_task_info', None)
                    policy_id = str(getattr(previous, 'policy_id', '') or '')
            mode = execution_mode(policy_id)
            if mode == 'step':
                # Canonicalize centrally so old clients and other UIs see All too.
                task_info.action_steps = value = 0
            elif mode != 'chunk':
                raise ValueError('Action Steps support is unknown; use All until execution metadata is available')
        with self._state_lock:
            previous = getattr(self, '_inference_settings_task_info', None)
            phase = getattr(self, '_inference_status_snapshot', {}).get('phase', InferenceStatus.READY)
            if (value != getattr(previous, 'action_steps', 0)
                    and phase not in {InferenceStatus.READY, InferenceStatus.PAUSED}):
                raise ValueError('Pause or Stop before changing Action Steps')

    def _cache_ui_task_info(self, task_info: TaskInfo, source: str) -> None:
        """Cache latest UI task_info for UI and joystick-triggered starts."""
        previous_record_signature = self._task_info_record_signature(
            getattr(self, '_prepared_record_task_info', None)
        )
        is_inference_task = getattr(task_info, 'task_type', '') == 'inference'
        if is_inference_task:
            self._validate_action_steps_edit(task_info)
            with self._state_lock:
                self._last_ui_task_info = deepcopy(task_info)
                self._prepared_inference_task_info = deepcopy(task_info)
                self._inference_settings_task_info = deepcopy(task_info)
                self._inference_task_info_revision = (
                    getattr(self, '_inference_task_info_revision', 0) + 1
                )
                self._broadcast_inference_status()
            return

        task_info = deepcopy(task_info)
        # Record settings are manual; linked starts mark only their private copy.
        task_info.record_inference_mode = False
        next_record_signature = self._task_info_record_signature(task_info)
        self._last_ui_task_info = deepcopy(task_info)
        self._prepared_record_task_info = deepcopy(task_info)
        if (previous_record_signature != next_record_signature
                and getattr(self, '_recording_task_info', None) is None):
            self._trigger_record_active_segment_index = 0
            self._trigger_record_next_segment_index = 0

        if not self.robot_type:
            self.get_logger().info(
                f'{source}: cached record task_info; robot_type not set yet')
            return

        task_name = f'{self.robot_type}_{task_info.task_name}'
        if (getattr(self, '_current_task_name', None) != task_name
                and not self.on_inference):
            self.get_logger().info(
                f'{source}: initialising task config (task={task_name})')
            self.init_robot_control_parameters_from_user_task(task_info)
            self._current_task_name = task_name
        else:
            self.get_logger().info(
                f'{source}: cached task_info for existing task={task_name}')

    @staticmethod
    def _copy_task_info(task_info: TaskInfo) -> TaskInfo:
        copied = TaskInfo()
        for field_name in (
            'task_num',
            'task_name',
            'task_type',
            'task_instruction',
            'subtask_instruction',
            'policy_path',
            'tags',
            'record_inference_mode',
            'control_hz',
            'inference_hz',
            'chunk_align_window_s',
            'action_steps',
            'include_robotis_license',
            'service_type',
            'inference_mode',
            'action_request_mode',
            'acceleration_mode',
            'acceleration_engine_path',
            'initial_pose_sync',
            'initial_pose_sync_duration_s',
            'policy_id',
            'policy_parameters_json',
        ):
            value = getattr(task_info, field_name)
            if isinstance(value, list):
                value = list(value)
            setattr(copied, field_name, value)
        return copied

    def _infer_conversion_robot_type(self, roots):
        """Infer a recorded dataset's robot_type from episode_info.json files."""
        robot_types = {}
        for root in roots:
            root_path = Path(root)
            if not root_path.exists():
                continue
            try:
                info_paths = (
                    [root_path]
                    if root_path.is_file() and root_path.name == 'episode_info.json'
                    else sorted(root_path.rglob('episode_info.json'))
                )
            except Exception as exc:  # noqa: BLE001
                self.get_logger().warning(
                    f'Failed to scan {root_path} for episode_info.json: {exc}'
                )
                continue

            for info_path in info_paths:
                try:
                    with open(info_path, 'r', encoding='utf-8') as f:
                        info = json.load(f) or {}
                except Exception as exc:  # noqa: BLE001
                    self.get_logger().warning(
                        f'Failed to read {info_path}: {exc}'
                    )
                    continue

                robot_type = str(info.get('robot_type') or '').strip()
                if robot_type:
                    robot_types.setdefault(robot_type, []).append(str(info_path))

        if len(robot_types) > 1:
            details = ', '.join(
                f'{robot_type} ({len(paths)} episodes)'
                for robot_type, paths in sorted(robot_types.items())
            )
            return '', f'Mixed robot_type values in source dataset(s): {details}'

        if not robot_types:
            return '', ''

        return next(iter(robot_types.keys())), ''

    def _command_inference_recording(self, command):
        """Legacy command IDs use the Record task, never a separate model folder."""
        with self._command_scope(self._recording_command_lock):
            task_info = None
            segment_index = 0
            if command == RecordingCommand.Request.START:
                task_info = getattr(self, '_prepared_record_task_info', None)
                if task_info is None:
                    raise ValueError('Prepare the Record session first')
                command = RecordingCommand.Request.START_SEGMENT
                segment_index = getattr(self, '_trigger_record_next_segment_index', 0)
            return self._command_recording(command, task_info, segment_index)

    def _inference_recording_task(self):
        task = getattr(self, '_prepared_record_task_info', None)
        if task is None or not task.task_num.strip():
            raise ValueError('Complete the task number in Record, or uncheck Record')
        task = deepcopy(task)
        task.record_inference_mode = True
        task.subtask_instruction = []
        return task

    def _validate_linked_recording(self):
        # Manual recording/saving never blocks the independent inference writer.
        self._inference_recording_task()
        if not self.robot_type or self.communicator is None:
            raise ValueError('Select a robot and prepare the Record session')

    @contextmanager
    def _record_with_start(self, client, enabled, stop_generation):
        """Start the inference-only writer immediately before START/RESUME."""
        if not enabled:
            yield
            return

        def check_session():
            with self._state_lock:
                if (self.container_service_client is not client
                        or getattr(self, '_inference_cleanup_client', None) is client
                        or self._inference_stop_generation != stop_generation):
                    raise ValueError('Inference Start cancelled before recording was ready')

        started = False
        attempted = False
        try:
            check_session()
            self._validate_linked_recording()
            recorder = self._inference_recording
            attempted = recorder.owner is None
            started = recorder.start(
                client, self._inference_recording_task(), robot_type=self.robot_type,
                topics=self.communicator.get_mcap_topics(),
                urdf_path=self.params.get('urdf_path', '') if self.params else '')
            check_session()
            yield
            check_session()
        except Exception:
            if started or attempted:
                # A timeout is not proof that START failed. Stop before saving;
                # retain the recording for manual recovery if Stop is unconfirmed.
                stopped = self._pause_inference_client(client)
                if stopped.success:
                    self._save_linked_recording(client)
            raise

    def _save_linked_recording(self, client):
        self._inference_recording.save(client)

    def _command_recording(self, command, task_info=None, segment_index=0, *, inference_recording=False):
        """One recording lifecycle for UI and leader commands, independent of inference."""
        if inference_recording:
            raise ValueError('Inference recording is controlled by Inference Start/Stop only')
        req = RecordingCommand.Request
        with self._command_scope(self._recording_command_lock):
            if getattr(self, '_recording_finishing', False):
                raise ValueError('Recording episode archive is still in progress')
            starting = command in (req.START, req.START_SEGMENT)
            owned_task = getattr(self, '_recording_task_info', None)
            if starting:
                if self.on_recording:
                    raise ValueError('Record requires no active recording')
                if not self.robot_type or self.communicator is None:
                    raise ValueError('Select a robot and prepare recording first')
                if task_info is None:
                    raise ValueError('Configure recording task info first')
                if task_info.task_type == 'inference':
                    raise ValueError('Use the Record task settings to start recording')
                owned_task = getattr(self, '_recording_task_info', None)
                if (owned_task is not None
                        and self._task_info_record_signature(task_info)
                        != self._task_info_record_signature(owned_task)):
                    raise ValueError('Save or Discard the pending episode before changing recording task')
                task_info = deepcopy(owned_task if owned_task is not None else task_info)
                task_info.record_inference_mode = inference_recording
            else:
                # A page change or inference Clear must not retarget Save/Discard.
                target_tags = []
                if (command in (req.FINISH, req.FINISH_EPISODE, req.DISCARD_EPISODE)
                        and task_info is not None):
                    target_tags = [tag for tag in task_info.tags
                                   if tag.partition(':')[0].strip() in
                                   {'recording_full_episode_index', 'full_episode_index'}]
                    if ((target_tags or (command == req.DISCARD_EPISODE and segment_index > 0))
                            and owned_task is not None
                            and self._task_info_record_signature(task_info)
                            != self._task_info_record_signature(owned_task)):
                        raise ValueError('Recording target does not match the active recording task')
                task_info = deepcopy(owned_task if owned_task is not None else task_info)
                if target_tags and task_info is not None:
                    task_info.tags = [tag for tag in task_info.tags
                                      if tag.partition(':')[0].strip() not in
                                      {'recording_full_episode_index', 'full_episode_index'}] + target_tags
                if getattr(self, '_recording_start_command', None) == req.START_SEGMENT:
                    if command in (req.STOP, req.FINISH) and not target_tags:
                        command = req.FINISH if self.on_recording else req.FINISH_EPISODE
                    elif command == req.CANCEL:
                        command = req.DISCARD_EPISODE
            if task_info is None:
                raise ValueError('No recording session prepared')
            if command == req.MOVE_TO_NEXT:
                # MOVE_TO_NEXT saves the recorder's active segment; its request
                # index is not a target (unlike STOP_SEGMENT / CANCEL_SEGMENT).
                segment_index = getattr(self, '_trigger_record_active_segment_index', 0)
            result = self._forward_recording(
                command, task_info=task_info, include_topics=starting,
                segment_index=segment_index,
            )
            if getattr(result, 'outcome_unknown', False):
                self._pending_recording_command['lifecycle'] = True
            self._apply_recording_ack(result, command, task_info, segment_index)
            return result

    def _apply_recording_ack(self, result, command, task_info, segment_index):
        req = RecordingCommand.Request
        if not (result.success and result.response is not None and result.response.success):
            return
        if command in (req.START, req.START_SEGMENT):
            self._recording_task_info = deepcopy(task_info)
            self._recording_start_command = command
            self._trigger_record_active_segment_index = segment_index
            self._set_session_active(on_recording=True, start_time=time.perf_counter())
            if self.timer_manager:
                self.timer_manager.start(timer_name='collection')
        elif command in (req.STOP_SEGMENT, req.MOVE_TO_NEXT, req.CANCEL_SEGMENT, req.DISCARD_SEGMENT):
            self._set_session_active(on_recording=False)
            if command in (req.STOP_SEGMENT, req.MOVE_TO_NEXT):
                self._advance_trigger_record_cursor_after_save(segment_index)
            else:
                self._trigger_record_next_segment_index = segment_index
        elif command == req.FINISH_EPISODE or (
                command in (req.STOP, req.FINISH) and task_info.task_type != 'inference'):
            self._set_session_active(on_recording=False)
            self._recording_task_info = deepcopy(task_info)
            # Episode targets belong to one command, not to the retained task.
            self._recording_task_info.tags = [
                tag for tag in self._recording_task_info.tags
                if tag.partition(':')[0].strip() not in {'recording_full_episode_index', 'full_episode_index'}]
            self._trigger_record_next_segment_index = self._record_trigger_total_segments()
            self._recording_finishing = True
            self._recording_archive_request_id = getattr(result, 'request_id', '')
            self._apply_archive_receipt(result.response)
        else:
            self._set_session_active(on_recording=False)
            self._clear_recording_owner()

    def _recover_recording_command(self):
        pending = getattr(self, '_pending_recording_command', None)
        if pending is None:
            return
        result = self._cyclo_data.query_recording_result(pending['request_id'])
        if result.outcome_unknown:
            raise ValueError(result.message)
        if pending['lifecycle']:
            self._apply_recording_ack(result, pending['command'], pending['task_info'], pending['segment_index'])
        self._pending_recording_command = None
        self._drain_recording_status()
        # The current click may be a retry of Save. Do not interpret it as a
        # second operation after reconciling the first operation's receipt.
        raise ValueError(f'Previous recording command reconciled: {result.message}. Review status and retry.')

    def _apply_archive_receipt(self, response):
        state = getattr(response, 'archive_state', '')
        if state == 'completed':
            self._clear_recording_owner()
        elif state == 'failed':
            self._recording_finishing = False
            self._recording_archive_request_id = ''

    def _recover_recording_archive(self):
        request_id = getattr(self, '_recording_archive_request_id', '')
        if getattr(self, '_recording_finishing', False) and request_id:
            result = self._cyclo_data.query_recording_result(request_id)
            if not result.outcome_unknown:
                self._apply_archive_receipt(result.response)

    def _clear_recording_owner(self):
        self._recording_task_info = None
        self._recording_start_command = None
        self._recording_finishing = False
        self._recording_archive_request_id = ''
        self._trigger_record_active_segment_index = 0
        self._trigger_record_next_segment_index = 0

    @contextmanager
    def _command_scope(self, lock, *, blocking=True):
        """Serialize commands; ROS ingress never waits for an occupied lock."""
        if not lock.acquire(blocking=blocking):
            raise ValueError('Command already in progress; retry when it completes')
        recording = lock is self._recording_command_lock
        try:
            if recording:
                if not self._recording_command_depth:
                    self._recover_recording_command()
                    self._recover_recording_archive()
                self._drain_recording_status()
                self._recording_command_depth += 1
            try:
                yield
            finally:
                if recording:
                    self._recording_command_depth -= 1
                    self._drain_recording_status()
        finally:
            lock.release()
            if recording:
                # A callback can enqueue between the last drain and release.
                self._drain_recording_status()

    def _drain_recording_status(self):
        if not self._recording_command_lock.acquire(blocking=False):
            return
        try:
            if self._recording_command_depth or getattr(self, '_pending_recording_command', None) is not None:
                return
            while True:
                try:
                    request_id, status = self._recording_status_events.get_nowait()
                except Empty:
                    return
                if getattr(self, '_recording_finishing', False):
                    if request_id != getattr(self, '_recording_archive_request_id', ''):
                        continue
                    if status == DataOperationStatus.COMPLETED:
                        self._clear_recording_owner()
                    elif status in (DataOperationStatus.FAILED, DataOperationStatus.CANCELLED):
                        self._recording_finishing = False
        finally:
            self._recording_command_lock.release()

    def _data_operation_status_callback(self, msg: DataOperationStatus):
        """Queue terminal archive events, including events arriving before ACK.

        Archive events carry the originating recording request ID. Unrelated
        or stale completions must not release the current recording owner.
        """
        if (msg.operation_type == DataOperationStatus.OP_RECORDING
                and msg.stage == 'FINISH_EPISODE'
                and msg.status in (DataOperationStatus.COMPLETED,
                                   DataOperationStatus.FAILED, DataOperationStatus.CANCELLED)):
            try:
                self._recording_status_events.put_nowait((msg.job_id, msg.status))
            except Full:
                self.get_logger().error('Recording status queue full; archive ownership retained')
            self._drain_recording_status()
        type_name = {
            DataOperationStatus.OP_RECORDING: 'RECORDING',
            DataOperationStatus.OP_CONVERSION: 'CONVERSION',
            DataOperationStatus.OP_HF: 'HF',
            DataOperationStatus.OP_EDIT: 'EDIT',
        }.get(msg.operation_type, f'OP_{msg.operation_type}')
        status_name = {
            DataOperationStatus.IDLE: 'IDLE',
            DataOperationStatus.RUNNING: 'RUNNING',
            DataOperationStatus.COMPLETED: 'COMPLETED',
            DataOperationStatus.FAILED: 'FAILED',
            DataOperationStatus.CANCELLED: 'CANCELLED',
        }.get(msg.status, f'STATUS_{msg.status}')
        self.get_logger().debug(
            f'[cyclo_data/status] type={type_name} status={status_name} '
            f'job_id={msg.job_id or "-"} stage={msg.stage or "-"} '
            f'msg={msg.message or "-"}'
        )

    def _init_video_server(self):
        """Initialize the video file server for replay viewer."""
        try:
            # Allow serving files from home directory and workspace
            allowed_paths = [
                str(Path.home()),
                '/workspace',  # Docker workspace directory
            ]
            self.video_server = VideoFileServer(
                port=self.VIDEO_SERVER_PORT,
                allowed_paths=allowed_paths,
                replay_data_handler=self.replay_data_handler
            )
            self.video_server.start()
            self.get_logger().info(
                f'Video file server started on port {self.VIDEO_SERVER_PORT}'
            )
            self.get_logger().info(
                f'Replay data API available at http://0.0.0.0:{self.VIDEO_SERVER_PORT}/replay-data/'
            )
        except Exception as e:
            self.get_logger().error(f'Failed to start video server: {e}')
            self.video_server = None

    def _init_ros_publisher(self):
        self.get_logger().info('Initializing ROS publishers...')
        pub_qos_size = 100
        self._inference_status_publisher = self.create_publisher(
            InferenceStatus, '/task/inference_status', pub_qos_size,
        )
        self.training_status_publisher = self.create_publisher(
            TrainingStatus,
            '/training/status',
            pub_qos_size
        )

    def _init_ros_service(self):
        self.get_logger().info('Initializing ROS services...')
        service_definitions = [
            ('/task/command', SendCommand, self.user_interaction_callback),
            ('/get_robot_types', GetRobotTypeList, self.get_robot_types_callback),
            ('/get_robot_info', GetRobotInfo, self.get_robot_info_callback),
            ('/set_robot_type', SetRobotType, self.set_robot_type_callback),
            ('/register_hf_user', SetHFUser, self.set_hf_user_callback),
            ('/get_registered_hf_user', GetHFUser, self.get_hf_user_callback),
            ('/huggingface/list_endpoints', HFEndpointList, self.list_hf_endpoints_callback),
            ('/huggingface/select_endpoint', SelectHFEndpoint, self.select_hf_endpoint_callback),
            ('/training/command', SendTrainingCommand, self.user_training_interaction_callback),
            ('/training/get_available_policy', GetPolicyList, self.get_available_list_callback),
            ('/training/get_user_list', GetUserList, self.get_user_list_callback),
            ('/training/get_dataset_list', GetDatasetList, self.get_dataset_list_callback),
            (
                '/training/get_model_weight_list',
                GetModelWeightList,
                self.get_model_weight_list_callback
            ),
            ('/training/get_training_info', GetTrainingInfo, self.get_training_info_callback),
            ('/replay/get_data', GetReplayData, self.get_replay_data_callback),
            ('/browse_file', BrowseFile, self.browse_file_callback),
        ]

        for service_name, service_type, callback in service_definitions:
            self.create_service(
                service_type, service_name, callback,
                callback_group=(self._task_cb_group if service_name == '/task/command'
                                else self._service_cb_group),
            )

        self.get_logger().info('ROS services initialized successfully')

    def _setup_timer_callbacks(self):
        # Inference no longer needs an orchestrator-side 100 Hz timer.
        # The central Policy Runtime owns the control loop. Its lifecycle status
        # is monitored separately, not on the joystick-pump timer.
        self.timer_callback_dict = {
            'collection': self._data_collection_timer_callback,
        }

    def init_ros_params(self, robot_type):
        self.get_logger().info(f'Initializing ROS parameters for robot type: {robot_type}')
        # Phase 4: yaml is auto-declared as ROS2 params via the
        # automatically_declare_parameters_from_overrides flag on
        # super().__init__ (so `ros2 param get` introspection still works
        # on every nested key). Internally we read the yaml directly via
        # the schema helper — get_parameters_by_prefix would round-trip
        # through ROS2's flat string encoding for no benefit.
        self.robot_section = robot_schema.load_robot_section(robot_type)
        self.params = {
            'urdf_path': robot_schema.get_urdf_path(self.robot_section),
            'robot_name': robot_schema.get_robot_name(self.robot_section),
        }

        self.communicator = Communicator(
            node=self,
            robot_section=self.robot_section,
        )

        if self.heartbeat_timer is None:
            self.heartbeat_timer = TimerManager(node=self)
            self.heartbeat_timer.set_timer(
                timer_name='heartbeat',
                timer_frequency=1.0,
                callback_function=self.communicator.heartbeat_timer_callback
            )
            self.heartbeat_timer.start(timer_name='heartbeat')

        # Register joystick handler for immediate processing
        self.communicator.register_joystick_handler(self.handle_joystick_trigger)

        self.get_logger().info(
            f'ROS parameters initialized successfully for robot type: {robot_type}')

    def get_training_status(self):
        msg = TrainingStatus()
        # Snapshot both manager and flag together so the
        # _start_training_thread / _cleanup_training_on_completion
        # race (which can null training_manager and flip is_training)
        # can't tear the read across the dereference below.
        with self._state_lock:
            training_manager = self.training_manager
            is_training = self.is_training
        if training_manager is None:
            return
        try:
            current_status = training_manager.get_current_training_status()
            training_info = current_status.training_info
            current_step = current_status.current_step
            current_loss = current_status.current_loss
            msg.training_info = training_info
            msg.current_step = current_step
            msg.current_loss = current_loss
            msg.is_training = is_training
            msg.error = ''
        except Exception as e:
            msg.current_step = 0
            msg.current_loss = float('nan')
            msg.error = str(e)
            self.get_logger().error(f'Error publishing training status: {msg.error}')
            return msg
        return msg

    def init_robot_control_parameters_from_user_task(
            self,
            task_info):
        self.get_logger().info(
            'Initializing robot control parameters from user task...')
        # DataManager ownership moved to cyclo_data.RecordingService
        # in Step 3 Part C2d-2/-5 — orchestrator no longer instantiates one.
        # The rest of this function still drives inference-side config
        # (control_hz, joint_order, params) which stays on this node.

        control_hz, inference_hz, chunk_align_window_s = (
            inference_timing_from_task_info(task_info)
        )
        self._control_hz = control_hz
        self._inference_hz = inference_hz
        self._chunk_align_window_s = chunk_align_window_s

        # Model execution runs in the Worker. Its initialization must not stop
        # the independently running leader recording trigger pump.
        with self._state_lock:
            if self.timer_manager is None:
                self.timer_manager = TimerManager(node=self)
                for timer_name, callback in self.timer_callback_dict.items():
                    self.timer_manager.set_timer(
                        timer_name=timer_name,
                        timer_frequency=control_hz,
                        callback_function=callback,
                    )
        self.get_logger().info(
            'Robot control parameters initialized '
            f'(control_hz={control_hz} inference_hz={inference_hz} '
            f'chunk_align_window_s={chunk_align_window_s})'
        )

    def clear_parameters(self):
        if self.timer_manager is not None:
            self.timer_manager.stop_all()
            self.timer_manager = None

        if self.heartbeat_timer is not None:
            self.heartbeat_timer.stop_all()
            self.heartbeat_timer = None

        if self.training_timer is not None:
            self.training_timer.stop_all()
            self.training_timer = None

        communicator = self.communicator
        self.communicator = None
        if communicator is not None:
            communicator.cleanup()

        self.params = None
        self.robot_section = None

    def set_hf_user_callback(self, request, response):
        """Validate ``token`` against ``endpoint`` and persist on success.

        The previous flow validated against a single global token; this one
        keeps a per-endpoint store so the user can have one token for the
        official hub and another for the internal hub at the same time.

        Trailing '/' is stripped: HfApi appends '/api/whoami-v2' verbatim,
        so 'http://host:1000/' becomes 'http://host:1000//api/whoami-v2'
        — nginx 404s the double-slash path and (in some configs) emits a
        Location header that flips the scheme to https, which then trips
        an SSL handshake against the same HTTP port and surfaces as
        'SSL: WRONG_VERSION_NUMBER'.
        """
        endpoint = (request.endpoint or '').strip().rstrip('/')
        label = (request.label or '').strip()
        token = (request.token or '').strip()

        if not endpoint:
            response.user_id_list = []
            response.success = False
            response.message = 'endpoint is required'
            return response
        if not token:
            response.user_id_list = []
            response.success = False
            response.message = 'token is required'
            return response

        try:
            host = urlsplit(endpoint).hostname or '<unknown>'
        except ValueError:
            host = '<invalid>'
        try:
            self.get_logger().info(f'Validating HF credentials | host={host}')
            user_ids = DataManager.whoami_huggingface(endpoint, token)
            if not user_ids:
                self.get_logger().warning(f'HF credential validation timed out | host={host}')
                response.user_id_list = []
                response.success = False
                response.message = (
                    f'Token validation timed out for endpoint {endpoint}'
                )
                return response

            primary_user = user_ids[0] if user_ids else ''
            self.hf_endpoint_store.set(
                endpoint=endpoint,
                label=label,
                token=token,
                user_id=primary_user,
            )
            self.get_logger().info(f'Registered HF credentials | host={host}')
            response.user_id_list = user_ids
            response.success = True
            response.message = (
                f'Token validated and stored for {endpoint} ({primary_user})'
            )
        except Exception as e:
            self.get_logger().error(f'HF credential registration failed: {type(e).__name__}')
            response.user_id_list = []
            response.success = False
            response.message = f'Error: {str(e)}'

        return response

    def get_hf_user_callback(self, request, response):
        """Return the user list for ``request.endpoint`` (empty = active)."""
        endpoint = (request.endpoint or '').strip().rstrip('/')
        try:
            entry = self.hf_endpoint_store.resolve(endpoint)
            if entry is None:
                response.user_id_list = []
                response.success = False
                response.message = (
                    'No HuggingFace endpoint registered yet — register a token '
                    'from the UI first.'
                )
                return response

            user_ids = DataManager.whoami_huggingface(entry.endpoint, entry.token)
            if not user_ids:
                self.get_logger().warning('HF user lookup timed out')
                response.user_id_list = []
                response.success = False
                response.message = (
                    f'Token validation timed out for {entry.endpoint}'
                )
                return response

            response.user_id_list = user_ids
            response.success = True
            response.message = (
                f'Resolved {len(user_ids)} user id(s) for {entry.endpoint}'
            )
        except Exception as e:
            self.get_logger().error(f'HF user lookup failed: {type(e).__name__}')
            response.user_id_list = []
            response.success = False
            response.message = f'Error: {str(e)}'

        return response

    def list_hf_endpoints_callback(self, request, response):
        """Return every registered endpoint plus the currently active one."""
        try:
            entries = self.hf_endpoint_store.list()
            active = self.hf_endpoint_store.get_active()
            response.endpoints = [e.endpoint for e in entries]
            response.labels = [e.label for e in entries]
            response.user_ids = [e.user_id for e in entries]
            response.active = active.endpoint if active else ''
            response.success = True
            response.message = f'{len(entries)} endpoint(s) registered'
        except Exception as e:
            self.get_logger().error(f'Error in list_hf_endpoints_callback: {str(e)}')
            response.endpoints = []
            response.labels = []
            response.user_ids = []
            response.active = ''
            response.success = False
            response.message = f'Error: {str(e)}'
        return response

    def select_hf_endpoint_callback(self, request, response):
        """Set the active endpoint. Empty string clears the selection."""
        endpoint = (request.endpoint or '').strip().rstrip('/')
        try:
            ok = self.hf_endpoint_store.set_active(endpoint)
            if not ok:
                response.success = False
                response.message = (
                    f'Endpoint not registered: {endpoint}. Register a token '
                    f'for it first.'
                )
                return response
            response.success = True
            response.message = (
                f'Active endpoint set to {endpoint or "<none>"}'
            )
        except Exception as e:
            self.get_logger().error(f'HF endpoint selection failed: {type(e).__name__}')
            response.success = False
            response.message = f'Error: {str(e)}'
        return response

    def get_robot_type_list(self):
        # Robot config YAMLs live in the shared package
        # (shared/robot_configs/) alongside urdf/ + ffw_description/.
        # Match the launch file's discovery so the list of available
        # robots stays in lock-step with what was loaded as ROS params.
        shared_dir = get_package_share_directory('shared')
        config_dir = os.path.join(shared_dir, 'robot_configs')
        config_files = glob.glob(os.path.join(config_dir, '*_config.yaml'))
        config_files.sort()

        robot_type_list = []
        for config_file in config_files:
            robot_type = os.path.splitext(os.path.basename(config_file))[0]
            if robot_type.endswith('_config'):
                robot_type = robot_type[:-7]
            robot_type_list.append(robot_type)

        self.get_logger().info(f'Available robot types: {robot_type_list}')
        return robot_type_list

    # handle_rosbag_recording / stop_recording_and_save / cancel_current_recording
    # all moved to cyclo_data.services.recording_service.RecordingService in
    # Step 3 Part C2d-3/-5. Orchestrator dispatches through
    # self._forward_recording(...) — the rosbag state machine is no longer
    # driven from this node.

    def _data_collection_timer_callback(self):
        """Pump joystick triggers at control rate.

        Recording status / rosbag lifecycle both live in cyclo_data now
        (Part C2d-4/-5). RecordingStatus reaches the UI via
        /data/recording/status (cyclo_data → UI direct, D18). This
        callback is reduced to a joystick pump and may collapse further
        once Step 4 Brain Migrator finishes inference restructuring.
        """
        communicator = self.communicator
        if communicator is None:
            return

        updated, mode = communicator.consume_joystick_update()
        if updated:
            self.handle_joystick_trigger(joystick_mode=mode)

    def _publish_inference_phase(self, phase: int, error: str = '') -> None:
        """Publish command progress; invalidate any earlier STATUS request."""
        with self._state_lock:
            self._inference_status_generation += 1
            if phase in (InferenceStatus.READY, InferenceStatus.LOADING):
                self._inference_status_snapshot['observed_chunk_size'] = 0
            self._inference_status_snapshot.update(
                phase=phase, error=error, status_known=True,
                runtime_state={
                    InferenceStatus.READY: 'unloaded',
                    InferenceStatus.LOADING: 'loading',
                    InferenceStatus.SYNCING: 'syncing',
                    InferenceStatus.INFERENCING: 'running',
                    InferenceStatus.PAUSED: 'paused',
                }[phase],
                model_path=self._loaded_inference_policy_path,
                policy_id=self._loaded_inference_policy_id,
                publish_to_robot=self._loaded_inference_publish_to_robot,
            )
            self._broadcast_inference_status()
        self._inference_status_wake.set()

    def _init_inference_status_monitor(self) -> None:
        self._inference_status_client = None
        self._inference_status_thread = None
        self._inference_status_stop = threading.Event()
        self._inference_status_wake = threading.Event()
        self._inference_status_generation = 0
        # RESUME's own observer changes status generation, but not STOP intent.
        self._inference_stop_generation = 0
        self._inference_commands_pending = 0
        self._inference_verified_stop = None
        self._handoff_recording_error = None
        self._inference_record_requested = False
        self._inference_handoff_pending = False
        self._inference_status_snapshot = dict(
            phase=InferenceStatus.READY, error='', status_known=False,
            runtime_state='unknown', model_path='', policy_id='',
            publish_to_robot=False, source_id=str(uuid.uuid4()), sequence=0,
            observed_chunk_size=0,
        )

    def _broadcast_inference_status(self) -> None:
        # Called under _state_lock, including publication, to preserve ordering.
        self._inference_status_snapshot['sequence'] += 1
        fields = dict(self._inference_status_snapshot)
        fields['inference_phase'] = fields.pop('phase')
        task_info = getattr(self, '_inference_settings_task_info', None)
        task_info = deepcopy(task_info) if task_info is not None else TaskInfo()
        self._inference_status_publisher.publish(InferenceStatus(
            robot_type=getattr(self, 'robot_type', '') or '', **fields,
            has_task_info=getattr(self, '_inference_settings_task_info', None) is not None,
            task_info_revision=getattr(self, '_inference_task_info_revision', 0),
            task_info=task_info,
        ))

    def _observe_inference_command(self, starting: bool) -> None:
        with self._state_lock:
            if starting:
                self._inference_verified_stop = None
            self._inference_commands_pending += 1 if starting else -1
            self._inference_status_generation += 1
        self._inference_status_wake.set()

    def _start_inference_status_monitor(self) -> None:
        """One reader regardless of how many browsers are connected."""
        def monitor():
            try:
                while not self._inference_status_stop.is_set():
                    self._inference_status_wake.clear()
                    self._poll_inference_status_once()
                    with self._state_lock:
                        fast = (self._initial_pose_sync_status_active
                                or self._initial_pose_sync_hold_pending)
                        handoff_active = (
                            self._inference_status_snapshot.get('publish_to_robot', False)
                            and (self._inference_status_snapshot.get('runtime_state')
                                 in {'running', 'preparing', 'syncing'}
                                 or self._inference_handoff_pending))
                    self._inference_status_wake.wait(0.1 if fast else (0.25 if handoff_active else 2.0))
            finally:
                if self._inference_status_client is not None:
                    self._inference_status_client.disconnect()

        self._inference_status_thread = threading.Thread(
            target=monitor, name='inference-status', daemon=True,
        )
        self._inference_status_thread.start()

    def _stop_inference_status_monitor(self) -> None:
        self._inference_status_stop.set()
        self._inference_status_wake.set()
        if self._inference_status_thread is not None:
            self._inference_status_thread.join()

    def _inference_status_busy(self) -> bool:
        return (self._inference_commands_pending > 0
                or self._inference_lifecycle_lock.locked()
                or (self._inference_status_snapshot['phase'] == InferenceStatus.LOADING
                    and self._inference_status_snapshot['runtime_state'] != 'preparing'))

    def _poll_inference_status_once(self) -> None:
        recorder = getattr(self, '_inference_recording', None)
        recording_error = recorder.poll() if recorder is not None else ''
        with self._state_lock:
            if self._inference_status_busy():
                self._broadcast_inference_status()
                return
            generation = self._inference_status_generation
            active_client = self.container_service_client
            stop_generation = self._inference_stop_generation
            syncing = (self._initial_pose_sync_status_active
                       or self._initial_pose_sync_hold_pending)
        try:
            if self._inference_status_client is None:
                self._inference_status_client = ContainerServiceClient(
                    node=self, service_prefix='/policy',
                    callback_group=self._client_cb_group, inference_only=True,
                )
                if not self._inference_status_client.connect():
                    self._inference_status_client.disconnect()
                    self._inference_status_client = None
                    raise RuntimeError('Failed to create policy runtime status client')
            result = self._inference_status_client.inference_command(
                ContainerServiceClient.CMD_STATUS, timeout_sec=1.0 if syncing else 2.0,
            )
            data = getattr(result, 'data', {}) or {}
            runtime_state = str(data.get('runtime_state', '') or '').lower()
            if not result.success:
                raise RuntimeError(result.message or 'Policy runtime status unavailable')
            if runtime_state not in {
                'unloaded', 'loaded', 'preparing', 'syncing', 'running', 'paused', 'error'
            }:
                raise ValueError(f'Invalid policy runtime state: {runtime_state!r}')
            error = ''
        except Exception as exc:
            result, error = None, str(exc)

        with self._state_lock:
            if (self._inference_status_stop.is_set()
                    or generation != self._inference_status_generation
                    or active_client is not self.container_service_client
                    or self._inference_status_busy()):
                return
            if result is None:
                # Unreachable is not unloaded. Keep phase/hold and last model.
                self._inference_status_snapshot.update(
                    status_known=False, runtime_state='unknown', error=error,
                )
            else:
                try:
                    self._apply_inference_runtime_status(result)
                    self._inference_handoff_pending = bool(data.get('handoff_token'))
                except Exception as exc:
                    self._inference_status_snapshot.update(
                        status_known=False, runtime_state='unknown', error=str(exc),
                    )
                    result = None
            if recording_error and not self._inference_status_snapshot.get('error'):
                self._inference_status_snapshot['error'] = recording_error
            self._broadcast_inference_status()

        if result is not None and active_client is not None:
            self._coordinate_recording_handoff(active_client, data, stop_generation, generation)

    def _coordinate_recording_handoff(self, client, data, stop_generation, generation):
        """Only a Runtime-issued pending transition can authorize automatic resume."""
        token = str(data.get('handoff_token', '') or '')
        if not (token and data.get('orchestrated_handoff')
                and data.get('publish_to_robot') and data.get('runtime_state') == 'paused'):
            return
        if not self._inference_lifecycle_lock.acquire(blocking=False):
            return
        try:
            with self._state_lock:
                if (self.container_service_client is not client
                        or self._inference_stop_generation != stop_generation
                        or self._inference_status_generation != generation
                        or getattr(self, '_inference_cleanup_client', None) is client):
                    return
                previous = getattr(self, '_handoff_recording_error', None)
                if previous and previous[:2] == (client, token):
                    self._inference_status_snapshot['error'] = previous[2]
                    self._broadcast_inference_status()
                    return
            self._save_linked_recording(client)
            if not self._inference_recording.ready_for_start():
                return
            if not data.get('handoff_ready'):
                return
            with self._state_lock:
                settings = getattr(self, '_inference_settings_task_info', None)
                record = (bool(settings.record_inference_mode) if settings is not None
                          else self._inference_record_requested)
            self._resume_inference_client(
                client, task_instruction='', publish_to_robot=True,
                initial_pose_sync_duration_s=0, record=record,
                handoff_token=token, expected_stop_generation=stop_generation,
                lifecycle_locked=True,
            )
            self._handoff_recording_error = None
        except Exception as exc:
            message = f'Automatic resume paused: {exc}. Check Record and retry Start.'
            with self._state_lock:
                self._handoff_recording_error = (client, token, message)
                if self.container_service_client is client:
                    self._inference_status_snapshot['error'] = message
                    self._broadcast_inference_status()
            self.get_logger().error(message)
        finally:
            self._inference_lifecycle_lock.release()

    @staticmethod
    def _runtime_state_to_inference_phase(runtime_state: str) -> int:
        state = str(runtime_state or '').strip().lower()
        if state == 'preparing':
            return InferenceStatus.LOADING
        if state == 'syncing':
            return InferenceStatus.SYNCING
        if state == 'running':
            return InferenceStatus.INFERENCING
        if state in {'loaded', 'paused'}:
            return InferenceStatus.PAUSED
        if state == 'error':
            return InferenceStatus.PAUSED
        return InferenceStatus.READY

    def _apply_inference_runtime_status(self, result) -> None:
        """Recover session metadata from the one global Runtime, not UI selection."""
        runtime_state = str(result.data.get('runtime_state', '') or '').lower()
        if runtime_state != 'unloaded':
            with self._state_lock:
                if self.container_service_client is None:
                    policy_id = str(result.data.get('loaded_policy_id', '') or '')
                    runtime_id = policy_id.split(':', 1)[0]
                    client = ContainerServiceClient(
                        node=self, service_prefix=f'/{runtime_id}' if runtime_id else '/policy',
                        callback_group=self._client_cb_group,
                        command_observer=self._observe_inference_command,
                    )
                    client.connect()
                    self.container_service_client = client
                self._loaded_inference_policy_path = str(
                    result.data.get('loaded_model_path', '') or ''
                )
                self._loaded_inference_policy_id = str(
                    result.data.get('loaded_policy_id', '') or ''
                )
                self._loaded_inference_policy_parameters_json = str(
                    result.data.get('loaded_policy_parameters_json', '{}') or '{}'
                )
                self._loaded_inference_publish_to_robot = bool(
                    result.data.get('publish_to_robot', False)
                )
                self._loaded_inference_acceleration_mode = str(
                    result.data.get('loaded_acceleration_mode', '') or ''
                )
                self._loaded_inference_acceleration_engine_path = (
                    str(result.data.get(
                        'loaded_acceleration_engine_path', '') or ''
                    )
                )
                self._loaded_inference_action_request_mode = str(
                    result.data.get('loaded_action_request_mode', '') or ''
                )
                self._loaded_inference_control_hz = int(
                    result.data.get('loaded_control_hz', 0) or 0
                )
                self._loaded_inference_inference_hz = int(
                    result.data.get('loaded_inference_hz', 0) or 0
                )
                self._loaded_inference_chunk_align_window_s = (
                    float(result.data.get(
                        'loaded_chunk_align_window_s', 0.0
                    ) or 0.0)
                )
                self._loaded_inference_initial_pose_sync = bool(result.data.get(
                    'loaded_initial_pose_sync', False
                ))
                self._loaded_inference_initial_pose_sync_duration_s = float(
                    result.data.get(
                        'loaded_initial_pose_sync_duration_s', 0.0
                    ) or 0.0
                )
            self._set_session_active(on_inference=True)
        else:
            self._set_session_active(on_inference=self._initial_pose_sync_hold_pending)
            if not self._initial_pose_sync_hold_pending:
                self._loaded_inference_policy_path = ''
                self._loaded_inference_policy_id = ''
                self._loaded_inference_publish_to_robot = False

        phase = self._runtime_state_to_inference_phase(runtime_state)
        error = str(result.data.get('runtime_error', '') or '')
        if runtime_state == 'paused' and not error and getattr(result, 'success', False):
            # The existing status field also carries non-error handoff guidance.
            message = str(getattr(result, 'message', '') or '').strip()
            if message.lower() not in ('', 'paused', 'loaded'):
                error = message
        if self._initial_pose_sync_hold_pending:
            # Only the verified STOP/PAUSE path can discharge a failed hold.
            phase = InferenceStatus.SYNCING
            error = self._inference_status_snapshot['error'] or error
        else:
            self._initial_pose_sync_status_active = runtime_state == 'syncing'
        self._inference_status_snapshot.update(
            phase=phase, error=error, status_known=True, runtime_state=runtime_state,
            model_path=str(result.data.get('loaded_model_path', '') or ''),
            policy_id=str(result.data.get('loaded_policy_id', '') or ''),
            publish_to_robot=bool(result.data.get('publish_to_robot', False)),
            observed_chunk_size=(
                max(0, int(result.data.get('observed_chunk_size', 0) or 0))
                if runtime_state not in ('unloaded', 'loading') else 0
            ),
        )

    def _handle_get_inference_status(self, task_info, response):
        # Legacy callers receive the cache too; never issue a per-browser RPC.
        with self._state_lock:
            snapshot = dict(self._inference_status_snapshot)
        response.success = snapshot['status_known']
        response.message = snapshot['error'] or snapshot['runtime_state']
        response.inference_status_known = snapshot['status_known']
        response.inference_phase = snapshot['phase']
        response.inference_runtime_state = snapshot['runtime_state']
        response.inference_model_path = snapshot['model_path']
        response.inference_policy_id = snapshot['policy_id']
        response.inference_publish_to_robot = snapshot['publish_to_robot']
        response.inference_error = snapshot['error']
        return response

    def _begin_initial_pose_sync_status(
        self,
        client: ContainerServiceClient,
        _duration_s: float,
    ) -> None:
        """Publish SYNCING until the central Runtime reports its real state."""
        with self._state_lock:
            if self.container_service_client is not client:
                return
            self._initial_pose_sync_hold_pending = False
            self._initial_pose_sync_status_active = True
            self._publish_inference_phase(InferenceStatus.SYNCING)

    def _cancel_initial_pose_sync_status(
        self,
        expected_client: Optional[ContainerServiceClient] = None,
    ) -> bool:
        with self._state_lock:
            if (
                expected_client is not None
                and self.container_service_client is not expected_client
            ):
                return False
            was_active = self._initial_pose_sync_status_active
            self._initial_pose_sync_status_active = False
            self._inference_status_generation += 1
            return was_active

    def _initial_pose_sync_is_active(
        self,
        client: ContainerServiceClient,
    ) -> bool:
        with self._state_lock:
            return (
                self.container_service_client is client
                and (
                    self._initial_pose_sync_status_active
                    or self._initial_pose_sync_hold_pending
                )
            )

    def _mark_initial_pose_sync_hold_failed(
        self,
        client: ContainerServiceClient,
        message: str,
    ) -> None:
        with self._state_lock:
            if self.container_service_client is not client:
                return
            self._initial_pose_sync_hold_pending = True
        self._publish_inference_phase(InferenceStatus.SYNCING, error=message)

    def _clear_initial_pose_sync_hold_pending(
        self,
        client: ContainerServiceClient,
    ) -> None:
        with self._state_lock:
            if self.container_service_client is client:
                self._initial_pose_sync_hold_pending = False

    def _pause_inference_client(
        self,
        client: ContainerServiceClient,
    ):
        with self._state_lock:
            if self.container_service_client is not client:
                raise RuntimeError('Inference session changed before Pause')
            self._inference_stop_generation += 1
        sync_was_active = self._initial_pose_sync_is_active(client)
        if sync_was_active:
            self._cancel_initial_pose_sync_status(expected_client=client)
        try:
            result = client.inference_command(ContainerServiceClient.CMD_PAUSE)
        except Exception as exc:
            if sync_was_active:
                self._mark_initial_pose_sync_hold_failed(client, str(exc))
            raise
        if result.success:
            self._clear_initial_pose_sync_hold_pending(client)
        elif sync_was_active:
            self._mark_initial_pose_sync_hold_failed(
                client,
                result.message or 'Current-pose hold failed',
            )
        return result

    def _resume_inference_client(
        self, client, *, task_instruction, publish_to_robot,
        initial_pose_sync_duration_s, restart_timer=False, action_steps=None, record=False,
        handoff_token='', expected_stop_generation=None, lifecycle_locked=False,
    ):
        # LOAD and cleanup run on background threads. Do not queue a stale
        # RESUME behind their long RPCs or hold the state lock during transport.
        if not lifecycle_locked and not self._inference_lifecycle_lock.acquire(blocking=False):
            raise RuntimeError('Inference lifecycle operation in progress; retry when it finishes')
        try:
            def check_owner():
                if (self.container_service_client is not client
                        or getattr(self, '_inference_cleanup_client', None) is client):
                    raise RuntimeError('Inference session changed or cleanup is pending; RESUME cancelled')
                if self._inference_stop_generation != stop_generation:
                    raise RuntimeError('Stop or Pause requested while RESUME was pending; RESUME cancelled')

            with self._state_lock:
                stop_generation = (self._inference_stop_generation if expected_stop_generation is None
                                   else expected_stop_generation)
                check_owner()
            with self._record_with_start(client, record and publish_to_robot, stop_generation):
                result = client.inference_command(
                    ContainerServiceClient.CMD_RESUME,
                    task_instruction=task_instruction,
                    publish_to_robot=publish_to_robot,
                    orchestrated_handoff=publish_to_robot,
                    handoff_token=handoff_token,
                    **({} if action_steps is None else {'action_steps': action_steps}),
                )
                if (record or handoff_token) and not result.success:
                    raise RuntimeError(result.message or 'RESUME failed')
            with self._state_lock:
                check_owner()
                if result.success:
                    if not handoff_token:
                        self._inference_record_requested = record
                        settings = getattr(self, '_inference_settings_task_info', None)
                        if settings is not None and settings.record_inference_mode != record:
                            for name in ('_inference_settings_task_info', '_prepared_inference_task_info'):
                                info = getattr(self, name, None)
                                if info is not None:
                                    info.record_inference_mode = record
                            self._inference_task_info_revision += 1
                    if action_steps is not None:
                        settings = getattr(self, '_inference_settings_task_info', None)
                        if settings is not None and settings.action_steps != action_steps:
                            for name in ('_inference_settings_task_info', '_prepared_inference_task_info'):
                                info = getattr(self, name, None)
                                if info is not None:
                                    info.action_steps = action_steps
                            self._inference_task_info_revision += 1
                    self._loaded_inference_publish_to_robot = publish_to_robot
                    if task_instruction:
                        self._loaded_inference_instruction = task_instruction
                    self._set_session_active(
                        on_inference=True,
                        start_time=time.perf_counter() if restart_timer else None,
                    )
                    if (getattr(result, 'data', None) or {}).get('runtime_state') == 'preparing':
                        self._apply_inference_runtime_status(result)
                        self._broadcast_inference_status()
                    elif (result.message or '').strip().lower() == 'syncing':
                        self._begin_initial_pose_sync_status(client, initial_pose_sync_duration_s)
                    else:
                        self._publish_inference_phase(InferenceStatus.INFERENCING)
            return result
        finally:
            if not lifecycle_locked:
                self._inference_lifecycle_lock.release()

    def _stop_initial_pose_sync_for_teardown(
        self,
        client: ContainerServiceClient,
        force: bool = False,
    ) -> bool:
        with self._state_lock:
            if self.container_service_client is not client:
                raise RuntimeError('Inference session changed before Stop')
            self._inference_stop_generation += 1
            self._inference_verified_stop = None
        sync_is_active = self._initial_pose_sync_is_active(client)
        if not sync_is_active and not force:
            return False
        if sync_is_active:
            self._cancel_initial_pose_sync_status(expected_client=client)
        # Stop remains available during a long lifecycle RPC. Only an exclusive
        # Stop can be reused as proof for a later UNLOAD without another Stop.
        exclusive = self._inference_lifecycle_lock.acquire(blocking=False)
        try:
            try:
                stop_result = client.inference_command(ContainerServiceClient.CMD_STOP)
            except Exception as exc:
                message = f'Current-pose hold failed: {exc}'
                self._mark_initial_pose_sync_hold_failed(client, message)
                raise RuntimeError(message) from exc
            if not stop_result.success:
                message = stop_result.message or 'Current-pose hold failed; retry'
                self._mark_initial_pose_sync_hold_failed(client, message)
                raise RuntimeError(message)
            with self._state_lock:
                if self.container_service_client is not client:
                    raise RuntimeError('Inference session changed during Stop')
                self._clear_initial_pose_sync_hold_pending(client)
                if exclusive and self._inference_commands_pending == 0:
                    self._inference_verified_stop = (client, self._inference_status_generation)
            return True
        finally:
            if exclusive:
                self._inference_lifecycle_lock.release()

    def _prepare_active_initial_pose_sync_teardown(
        self,
    ) -> Optional[ContainerServiceClient]:
        with self._state_lock:
            client = self.container_service_client
        if client is not None and self._stop_initial_pose_sync_for_teardown(client):
            return client
        return None

    def user_training_interaction_callback(self, request, response):
        """
        Handle training command requests (START/FINISH).

        Supports both new training and resume functionality with proper validation.
        """
        try:
            if request.command == SendTrainingCommand.Request.START:
                # Reject second START before clobbering training_manager —
                # otherwise the prior manager / thread is orphaned and its
                # status publisher keeps running attached to a dead train().
                with self._state_lock:
                    prior_thread = self.training_thread
                if prior_thread is not None and prior_thread.is_alive():
                    response.success = False
                    response.message = 'Training is already in progress'
                    return response

                # Initialize training components (ROS2 services with rmw_zenoh)
                new_manager = ZenohTrainingManager(
                    node=self, client_cb_group=self._client_cb_group,
                )
                with self._state_lock:
                    self.training_manager = new_manager
                self.training_timer = TimerManager(node=self)
                self._setup_training_status_timer()

                # Extract resume parameters
                resume = getattr(request, 'resume', False)
                resume_model_path = getattr(request, 'resume_model_path', '').strip()

                # Log training request details
                output_folder_name = request.training_info.output_folder_name
                weight_save_root_path = ZenohTrainingManager.get_weight_save_root_path()
                self.get_logger().info(
                    f'Training request - Output: {output_folder_name}, '
                    f'Resume: {resume}, Model path: {resume_model_path}'
                )

                # Validate training configuration
                validation_result = self._validate_training_request(
                    resume, resume_model_path, output_folder_name, weight_save_root_path
                )
                if not validation_result['success']:
                    response.success = False
                    response.message = validation_result['message']
                    self._cleanup_training_on_error()
                    return response

                # Configure and start training
                self._configure_training_manager(request, resume, resume_model_path)
                self._start_training_thread()

                response.success = True
                response.message = 'Training started successfully'

            else:
                # Handle FINISH command
                if request.command == SendTrainingCommand.Request.FINISH:
                    self._stop_training()
                    response.success = True
                    response.message = 'Training stopped successfully'
                else:
                    response.success = False
                    response.message = f'Unknown command: {request.command}'

        except Exception as e:
            self.get_logger().error(f'Error in training callback: {str(e)}')
            response.success = False
            response.message = f'Training error: {str(e)}'
            self._cleanup_training_on_error()

        return response

    def _setup_training_status_timer(self):
        """Set up timer for publishing training status updates."""
        self.training_timer.set_timer(
            timer_name='training_status',
            timer_frequency=self.TRAINING_STATUS_TIMER_FREQUENCY,
            callback_function=lambda: self.training_status_publisher.publish(
                self.get_training_status()
            )
        )
        self.training_timer.start(timer_name='training_status')

    def _validate_training_request(
            self,
            resume,
            resume_model_path,
            output_folder_name,
            weight_save_root_path
    ):
        """
        Validate training request parameters.

        Returns
        -------
        dict
            {'success': bool, 'message': str}

        """
        # Check output folder conflicts for new training
        if not resume:
            output_path = weight_save_root_path / output_folder_name
            if output_path.exists():
                return {
                    'success': False,
                    'message': f'Output folder already exists: {output_path}'
                }

        # Validate resume configuration
        if resume:
            if not resume_model_path:
                return {
                    'success': False,
                    'message': 'Resume model path is required when resume=True'
                }

            # Check if resume config file exists
            full_config_path = weight_save_root_path / resume_model_path
            if not full_config_path.exists():
                return {
                    'success': False,
                    'message': f'Resume config file not found: {full_config_path}'
                }

        return {'success': True, 'message': 'Validation passed'}

    def _configure_training_manager(self, request, resume, resume_model_path):
        """Configure training manager with request parameters."""
        self.training_manager.training_info = request.training_info
        self.training_manager.resume = resume
        self.training_manager.resume_model_path = resume_model_path

    def _start_training_thread(self):
        """Start training in a separate thread."""
        def run_training():
            with self._state_lock:
                manager = self.training_manager
            try:
                if manager is not None:
                    manager.train()
            except Exception as e:
                self.get_logger().error(f'Training error: {str(e)}')
            finally:
                self._cleanup_training_on_completion()

        thread = threading.Thread(target=run_training, daemon=True)
        with self._state_lock:
            self.training_thread = thread
            self.is_training = True
        thread.start()

    def _stop_training(self):
        """Stop training gracefully."""
        with self._state_lock:
            self.is_training = False
            manager = self.training_manager
            thread = self.training_thread
        if manager is not None:
            manager.stop_event.set()
        if thread is not None and thread.is_alive():
            thread.join(timeout=self.DEFAULT_TOPIC_TIMEOUT)
        self._cleanup_training_on_completion()

    def _cleanup_training_on_completion(self):
        """Cleanup training resources on normal completion."""
        with self._state_lock:
            self.is_training = False
            manager = self.training_manager
        self.get_logger().info('Training completed.')
        training_status = self.get_training_status()
        self.training_status_publisher.publish(training_status)
        if manager is not None:
            manager.stop_event.set()
        if hasattr(self, 'training_timer'):
            self.training_timer.stop('training_status')

    def _cleanup_training_on_error(self):
        """Cleanup training resources on error."""
        with self._state_lock:
            self.is_training = False
            manager = self.training_manager
        training_status = self.get_training_status()
        self.training_status_publisher.publish(training_status)
        if manager is not None:
            manager.stop_event.set()
        if hasattr(self, 'training_timer'):
            self.training_timer.stop('training_status')

    def user_interaction_callback(self, request, response):
        req = SendCommand.Request
        inference_command = request.command in (
            req.START_INFERENCE, req.STOP_INFERENCE, req.RESUME_INFERENCE,
            req.UPDATE_INSTRUCTION, req.GET_INFERENCE_STATUS,
        ) or (request.command in (req.FINISH, req.SET_TASK_INFO)
              and request.task_info.task_type == 'inference')
        if request.command == req.CONVERT_MP4:
            lock = self._conversion_command_lock
        else:
            lock = self._inference_command_lock if inference_command else self._recording_command_lock
        failed = False
        try:
            with self._command_scope(lock, blocking=False):
                response = self._dispatch_user_interaction(request, response)
        except ValueError as exc:
            response.success = False
            response.message = str(exc)
        except RuntimeError as exc:
            failed = True
            response.success = False
            response.message = str(exc)
        if failed or (not response.success and request.command != req.GET_INFERENCE_STATUS):
            name = next((key for key in dir(req)
                         if key.isupper() and getattr(req, key) == request.command), request.command)
            log = self.get_logger().error if failed else self.get_logger().warning
            outcome = 'failed' if failed else 'rejected'
            log(f'SendCommand.{name} {outcome}: {redact_credentials(response.message)}')
        return response

    def _dispatch_user_interaction(self, request, response):
        """
        Dispatch independent recording and inference lifecycle commands.
        """
        try:
            if (request.command in (SendCommand.Request.START_INFERENCE, SendCommand.Request.RESUME_INFERENCE)
                    and getattr(request.task_info, 'record_inference_mode', False)
                    and (getattr(self, '_loaded_inference_publish_to_robot', False)
                         if request.command == SendCommand.Request.RESUME_INFERENCE
                         else publish_to_robot_from_task_info(request.task_info))):
                self._validate_linked_recording()
            if (request.command == SendCommand.Request.FINISH
                    and request.task_info.task_type == 'inference'):
                with self._state_lock:
                    client = self.container_service_client
                if client is None:
                    response.success = True
                    response.message = 'No inference session active'
                    return response
                verified = self._prepare_active_initial_pose_sync_teardown()
                self._teardown_inference_client(stop_verified_client=verified)
                self._set_session_active(on_inference=False)
                response.success = True
                response.message = 'Inference cleanup requested'
                return response
            if request.command == SendCommand.Request.SET_INFERENCE_RECORD_FOLDER:
                response.success = False
                response.message = 'Configure the recording destination in the Record panel'
                return response
            inference_record_commands = {
                SendCommand.Request.START_INFERENCE_RECORD: RecordingCommand.Request.START,
                SendCommand.Request.STOP_INFERENCE_RECORD: RecordingCommand.Request.STOP,
                SendCommand.Request.CANCEL_INFERENCE_RECORD: RecordingCommand.Request.CANCEL,
            }
            if request.command in inference_record_commands:
                result = self._command_inference_recording(inference_record_commands[request.command])
                self._apply_cyclo_data_response(result, response)
                return response
            recording_commands = {
                SendCommand.Request.START_RECORD: RecordingCommand.Request.START,
                SendCommand.Request.START_SEGMENT: RecordingCommand.Request.START_SEGMENT,
                SendCommand.Request.STOP: RecordingCommand.Request.STOP,
                SendCommand.Request.FINISH: RecordingCommand.Request.FINISH,
                SendCommand.Request.MOVE_TO_NEXT: RecordingCommand.Request.MOVE_TO_NEXT,
                SendCommand.Request.CANCEL: RecordingCommand.Request.CANCEL,
                SendCommand.Request.RERECORD: RecordingCommand.Request.RERECORD,
                SendCommand.Request.SKIP_TASK: RecordingCommand.Request.RERECORD,
                SendCommand.Request.STOP_SEGMENT: RecordingCommand.Request.STOP_SEGMENT,
                SendCommand.Request.CANCEL_SEGMENT: RecordingCommand.Request.CANCEL_SEGMENT,
                SendCommand.Request.DISCARD_SEGMENT: RecordingCommand.Request.DISCARD_SEGMENT,
                SendCommand.Request.FINISH_EPISODE: RecordingCommand.Request.FINISH_EPISODE,
                SendCommand.Request.DISCARD_EPISODE: RecordingCommand.Request.DISCARD_EPISODE,
            }
            if request.command in recording_commands:
                with self._command_scope(self._recording_command_lock):
                    command = recording_commands[request.command]
                    starting = command in (RecordingCommand.Request.START, RecordingCommand.Request.START_SEGMENT)
                    saved_episode_command = command in (
                        RecordingCommand.Request.DISCARD_EPISODE,
                        RecordingCommand.Request.DISCARD_SEGMENT,
                        RecordingCommand.Request.FINISH_EPISODE,
                    )
                    if starting and self.on_recording:
                        raise ValueError('Record requires no active recording')
                    origins = [tag.partition(':')[2] for tag in request.task_info.tags
                               if tag.partition(':')[0] == 'recording_origin']
                    expected = 'manual'
                    if origins and origins != [expected]:
                        raise ValueError('Recording session changed; review the Record panel and retry')
                    if (not starting and not saved_episode_command and not self.on_recording
                            and getattr(self, '_recording_task_info', None) is None):
                        response.success = command in (RecordingCommand.Request.CANCEL, RecordingCommand.Request.RERECORD)
                        response.message = 'No active recording to discard' if response.success else 'Not currently recording'
                        return response
                    if starting:
                        if request.task_info.task_type == 'inference':
                            raise ValueError('Use the Record task settings to start recording')
                        self._cache_ui_task_info(request.task_info, 'START_RECORD')
                    result = self._command_recording(
                        command, request.task_info, int(getattr(request, 'segment_index', 0)),
                        inference_recording=False)
                    self._apply_cyclo_data_response(result, response)
                    return response
            if request.command == SendCommand.Request.REFRESH_TOPICS:
                # Forward to cyclo_data /data/recording with the topic
                # inventory from our Communicator (Part C2d-4).
                if self.communicator is None:
                    response.success = False
                    response.message = 'Communicator not initialized'
                    return response
                rosbag_topics = self.communicator.get_mcap_topics()
                cd_result = self._forward_recording(
                    RecordingCommand.Request.REFRESH_TOPICS, include_topics=True,
                )
                self._apply_cyclo_data_response(cd_result, response)
                return response

            elif request.command == SendCommand.Request.PREPARE_SESSION:
                # Solo-recording entry point: cache task_info and prep the
                # pipeline so the leader joystick can drive episode 0
                # without anyone clicking the UI's RECORD button first.
                # Does NOT call cyclo_data START — DataManager / rosbag
                # stay idle. The joystick's first right-press takes the
                # not-recording branch and starts episode 0 normally.
                if request.task_info.task_type == 'inference':
                    raise ValueError('Prepare recording in the Record panel')
                if self.communicator is None:
                    response.success = False
                    response.message = 'Communicator not initialized'
                    return response
                if not self.robot_type:
                    response.success = False
                    response.message = (
                        'PREPARE_SESSION requires a robot_type — '
                        'select the robot first.'
                    )
                    return response

                task_info = request.task_info
                self._cache_ui_task_info(task_info, 'PREPARE_SESSION')
                if self.timer_manager:
                    self.timer_manager.start(timer_name='collection')

                # Forward REFRESH_TOPICS so cyclo_data's video pipeline
                # and rosbag prep are guaranteed to be live before the
                # first joystick press. Idempotent: video subs only
                # rebuild on robot_type change; _prepare_rosbag_topics
                # short-circuits when the set hasn't changed.
                rosbag_topics = self.communicator.get_mcap_topics()
                cd_result = self._forward_recording(
                    RecordingCommand.Request.REFRESH_TOPICS, include_topics=True,
                )
                if not cd_result.success or cd_result.response is None or not cd_result.response.success:
                    self._apply_cyclo_data_response(cd_result, response)
                    return response

                response.success = True
                response.message = (
                    f'Session prepared (task={self.robot_type}_{task_info.task_name}). '
                    'Use the leader joystick to start episode 0.'
                )
                return response


            elif request.command == SendCommand.Request.SET_TASK_INFO:
                self._cache_ui_task_info(request.task_info, 'SET_TASK_INFO')
                if (request.task_info.task_type == 'inference'
                        or getattr(self, '_recording_task_info', None) is not None):
                    response.success = True
                    response.message = 'Task settings saved'
                    return response
                cd_result = self._forward_recording(
                    RecordingCommand.Request.SET_TASK_INFO,
                    task_info=self._prepared_record_task_info,
                )
                self._apply_cyclo_data_response(cd_result, response)

            elif request.command == SendCommand.Request.GET_INFERENCE_STATUS:
                return self._handle_get_inference_status(
                    request.task_info,
                    response,
                )


            elif request.command == SendCommand.Request.START_INFERENCE:
                task_info = request.task_info
                self._cache_ui_task_info(task_info, 'START_INFERENCE')

                task_instruction = (
                    task_info.task_instruction[0]
                    if task_info.task_instruction
                    else ''
                )
                publish_to_robot = publish_to_robot_from_task_info(task_info)
                service_prefix = self._determine_service_prefix(task_info)
                requested_acceleration_mode, requested_acceleration_engine_path = (
                    self._acceleration_from_task_info(task_info)
                )
                requested_action_request_mode = (
                    self._action_request_mode_from_task_info(task_info)
                )
                (
                    requested_control_hz,
                    requested_inference_hz,
                    requested_chunk_align_window_s,
                ) = inference_timing_from_task_info(task_info)
                (
                    requested_initial_pose_sync,
                    requested_initial_pose_sync_duration_s,
                ) = self._initial_pose_sync_from_task_info(task_info)

                # If the requested policy is already loaded on this
                # container, treat START_INFERENCE as RESUME. If the user
                # selected a different checkpoint on the same backend, tear
                # down first so START performs a real fresh LOAD.
                #
                # A RESUME timeout does not prove the Runtime stopped or lost
                # its policy. Keep the session on failure; recovery through
                # Clear and a new Start must be explicitly requested.
                # Snapshot the client so a concurrent _teardown_inference_client
                # cannot null it between the prefix check and the call.
                requested_policy_path = self._normalize_policy_path(
                    task_info.policy_path
                )
                requested_policy_id = str(
                    getattr(task_info, 'policy_id', '') or ''
                ).strip()
                requested_policy_parameters_json = (
                    canonical_policy_parameters_json(
                        getattr(task_info, 'policy_parameters_json', '')
                    )
                )
                with self._state_lock:
                    existing_client = self.container_service_client
                    loaded_policy_path = self._loaded_inference_policy_path
                    loaded_policy_id = self._loaded_inference_policy_id
                    loaded_policy_parameters_json = (
                        self._loaded_inference_policy_parameters_json
                    )
                    loaded_acceleration_mode = (
                        self._loaded_inference_acceleration_mode
                    )
                    loaded_acceleration_engine_path = (
                        self._loaded_inference_acceleration_engine_path
                    )
                    loaded_action_request_mode = (
                        self._loaded_inference_action_request_mode
                    )
                    loaded_control_hz = self._loaded_inference_control_hz
                    loaded_inference_hz = self._loaded_inference_inference_hz
                    loaded_chunk_align_window_s = (
                        self._loaded_inference_chunk_align_window_s
                    )
                    loaded_initial_pose_sync = (
                        self._loaded_inference_initial_pose_sync
                    )
                    loaded_initial_pose_sync_duration_s = (
                        self._loaded_inference_initial_pose_sync_duration_s
                    )
                start_handled = False
                if (
                    existing_client is not None
                    and existing_client._service_prefix == service_prefix
                ):
                    loaded_signature = inference_runtime_signature(
                        loaded_policy_path,
                        loaded_acceleration_mode,
                        loaded_acceleration_engine_path,
                        loaded_action_request_mode,
                        loaded_control_hz,
                        loaded_inference_hz,
                        loaded_chunk_align_window_s,
                        loaded_initial_pose_sync,
                        loaded_initial_pose_sync_duration_s,
                        policy_id=loaded_policy_id,
                        policy_parameters_json=loaded_policy_parameters_json,
                    )
                    requested_signature = inference_runtime_signature(
                        requested_policy_path,
                        requested_acceleration_mode,
                        requested_acceleration_engine_path,
                        requested_action_request_mode,
                        requested_control_hz,
                        requested_inference_hz,
                        requested_chunk_align_window_s,
                        requested_initial_pose_sync,
                        requested_initial_pose_sync_duration_s,
                        policy_id=requested_policy_id,
                        policy_parameters_json=requested_policy_parameters_json,
                    )
                    if (
                        requested_policy_path
                        and loaded_policy_path
                        and requested_signature != loaded_signature
                    ):
                        self.get_logger().info(
                            'Requested inference policy/runtime changed '
                            f'({loaded_signature} -> {requested_signature}); '
                            'reloading policy'
                        )
                        self._teardown_inference_client()
                    else:
                        resume_result = self._resume_inference_client(
                            existing_client,
                            task_instruction=task_instruction,
                            publish_to_robot=publish_to_robot,
                            initial_pose_sync_duration_s=loaded_initial_pose_sync_duration_s,
                            restart_timer=True,
                            action_steps=getattr(task_info, 'action_steps', 0),
                            record=getattr(task_info, 'record_inference_mode', False),
                        )
                        if resume_result.success:
                            needs_initial_pose_sync = (
                                (resume_result.message or '').strip().lower()
                                == 'syncing'
                            )
                            response.success = True
                            response.message = (
                                'Initial pose sync started'
                                if needs_initial_pose_sync
                                else 'Inference resumed (model already loaded)'
                            )
                            start_handled = True
                        else:
                            response.success = False
                            response.message = resume_result.message or 'RESUME failed; session retained'
                            start_handled = True
                        self.get_logger().info(
                            f'RESUME inference result: {resume_result.message}'
                        )
                if not start_handled:
                    # Fresh start. LOAD on the policy container can take 10+
                    # minutes the first time (model load to GPU + on-disk
                    # TRT engine build), which would block the SendCommand
                    # srv well past any reasonable UI timeout. So we set up
                    # state synchronously (cheap), publish phase=LOADING,
                    # kick off LOAD → START on a daemon thread, and return
                    # success=True immediately. UI tracks progress via the
                    # /task/inference_status topic (LOADING → INFERENCING,
                    # or READY+error on failure). Mirrors the
                    # Container start pattern used across policy backends.
                    with self._state_lock:
                        existing_client = self.container_service_client
                    if existing_client is not None:
                        self._teardown_inference_client()

                    self.init_robot_control_parameters_from_user_task(task_info)

                    new_client = ContainerServiceClient(
                        node=self,
                        service_prefix=service_prefix,
                        callback_group=self._client_cb_group,
                        command_observer=self._observe_inference_command,
                    )
                    new_client.connect()
                    with self._state_lock:
                        self.container_service_client = new_client
                        stop_generation = self._inference_stop_generation

                    self._publish_inference_phase(InferenceStatus.LOADING)

                    # Capture state for the thread closure. self.* fields
                    # may change before the thread completes (e.g. another
                    # FINISH wipes container_service_client), so the thread
                    # operates on the client we just created.
                    client = new_client
                    model_path = task_info.policy_path
                    normalized_model_path = requested_policy_path
                    robot_type = self.robot_type

                    def _load_and_start():
                        def _owns_session():
                            with self._state_lock:
                                return (
                                    self.container_service_client is client
                                    and getattr(self, '_inference_cleanup_client', None) is not client
                                )

                        try:
                            def _call_load():
                                return client.inference_command(
                                    ContainerServiceClient.CMD_LOAD,
                                    model_path=model_path,
                                    embodiment_tag='new_embodiment',
                                    robot_type=robot_type,
                                    task_instruction=task_instruction,
                                    publish_to_robot=publish_to_robot,
                                    acceleration_mode=requested_acceleration_mode,
                                    acceleration_engine_path=(
                                        requested_acceleration_engine_path
                                    ),
                                    action_request_mode=requested_action_request_mode,
                                    action_steps=getattr(task_info, 'action_steps', 0),
                                    control_hz=requested_control_hz,
                                    inference_hz=requested_inference_hz,
                                    chunk_align_window_s=(
                                        requested_chunk_align_window_s
                                    ),
                                    initial_pose_sync=requested_initial_pose_sync,
                                    initial_pose_sync_duration_s=(
                                        requested_initial_pose_sync_duration_s
                                    ),
                                    policy_id=requested_policy_id,
                                    policy_parameters_json=(
                                        requested_policy_parameters_json
                                    ),
                                )

                            with self._inference_lifecycle_lock:
                                if not _owns_session():
                                    return

                                load_result = _call_load()
                                if not _owns_session():
                                    return
                                if (
                                    not load_result.success
                                    and self._is_policy_already_loaded_message(
                                        load_result.message
                                    )
                                ):
                                    self.get_logger().warning(
                                        'Policy container reports an already '
                                        'loaded model; issuing STOP/UNLOAD '
                                        'before retrying LOAD'
                                    )
                                    stop_result = client.inference_command(
                                        ContainerServiceClient.CMD_STOP
                                    )
                                    if not _owns_session():
                                        return
                                    if not stop_result.success:
                                        raise RuntimeError(
                                            'STOP before LOAD retry failed: '
                                            f'{stop_result.message}'
                                        )
                                    unload_result = client.inference_command(
                                        ContainerServiceClient.CMD_UNLOAD
                                    )
                                    if not _owns_session():
                                        return
                                    if not unload_result.success:
                                        raise RuntimeError(
                                            'UNLOAD before LOAD retry failed: '
                                            f'{unload_result.message}'
                                        )
                                    load_result = _call_load()
                                    if not _owns_session():
                                        return

                                if not load_result.success:
                                    raise RuntimeError(f'Async LOAD failed: {load_result.message}')

                                action_keys = load_result.data.get('action_keys', [])
                                self.get_logger().info(
                                    f'LOAD ok action_keys={action_keys}'
                                )

                                with self._record_with_start(client, getattr(task_info, 'record_inference_mode', False) and publish_to_robot, stop_generation):
                                    start_result = client.inference_command(
                                        ContainerServiceClient.CMD_START,
                                        publish_to_robot=publish_to_robot,
                                        orchestrated_handoff=publish_to_robot,
                                    )
                                    if not start_result.success:
                                        raise RuntimeError(f'Async START failed: {start_result.message}')
                                if not _owns_session():
                                    return

                                with self._state_lock:
                                    if not _owns_session():
                                        return

                                    self._loaded_inference_policy_path = (
                                        normalized_model_path
                                    )
                                    self._loaded_inference_policy_id = (
                                        requested_policy_id
                                    )
                                    self._loaded_inference_instruction = task_instruction
                                    self._loaded_inference_policy_parameters_json = (
                                        requested_policy_parameters_json
                                    )
                                    self._loaded_inference_publish_to_robot = (
                                        publish_to_robot
                                    )
                                    self._loaded_inference_acceleration_mode = (
                                        requested_acceleration_mode
                                    )
                                    self._loaded_inference_acceleration_engine_path = (
                                        requested_acceleration_engine_path
                                    )
                                    self._loaded_inference_action_request_mode = (
                                        requested_action_request_mode
                                    )
                                    self._loaded_inference_control_hz = (
                                        requested_control_hz
                                    )
                                    self._loaded_inference_inference_hz = (
                                        requested_inference_hz
                                    )
                                    self._loaded_inference_chunk_align_window_s = (
                                        requested_chunk_align_window_s
                                    )
                                    self._loaded_inference_initial_pose_sync = (
                                        requested_initial_pose_sync
                                    )
                                    self._loaded_inference_initial_pose_sync_duration_s = (
                                        requested_initial_pose_sync_duration_s
                                    )

                                    self._set_session_active(
                                        on_inference=True,
                                        start_time=time.perf_counter(),
                                    )
                                    if (getattr(start_result, 'data', None) or {}).get('runtime_state') == 'preparing':
                                        self._apply_inference_runtime_status(start_result)
                                        self._broadcast_inference_status()
                                    elif (
                                        (start_result.message or '').strip().lower()
                                        == 'syncing'
                                    ):
                                        self._begin_initial_pose_sync_status(
                                            client,
                                            requested_initial_pose_sync_duration_s,
                                        )
                                    else:
                                        self._publish_inference_phase(
                                            InferenceStatus.INFERENCING
                                        )
                        except Exception as e:
                            model_context = (
                                f'worker={service_prefix!r} policy_id={requested_policy_id!r} '
                                f'model_path={model_path!r}'
                            )
                            self.get_logger().error(
                                f'Async LOAD/START error: {e} | {model_context}\n{traceback.format_exc()}'
                            )
                            try:
                                with self._state_lock:
                                    if not _owns_session():
                                        return
                                    # Cleanup owns the eventual READY transition.
                                    # A rejected hold/unload must not appear ready.
                                    self._inference_status_generation += 1
                                    self._inference_status_snapshot['runtime_state'] = 'error'
                                    self._inference_status_snapshot['error'] = str(e)
                                    self._broadcast_inference_status()
                                self._teardown_inference_client(
                                    expected_client=client,
                                    completion_error=str(e),
                                )
                            except Exception as cleanup_error:
                                self.get_logger().error(
                                    f'Async LOAD/START error recovery failed: {cleanup_error!r} | {model_context}'
                                )

                    threading.Thread(
                        target=_load_and_start,
                        daemon=True,
                        name=f'inference-load-{service_prefix.strip("/")}',
                    ).start()

                    response.success = True
                    response.message = (
                        f'{service_prefix.strip("/").upper()} inference loading '
                        f'({"robot" if publish_to_robot else "simulation"} mode)'
                    )

            elif request.command == SendCommand.Request.CONVERT_MP4:
                # CONVERT_MP4 path resolution stays orchestrator-side
                # (knows /workspace/rosbag2, robot_type, UI-supplied
                # source_folders). The worker itself lives in
                # cyclo_data.ConversionService — Part C2e migration.
                task_info = request.task_info
                task_name = task_info.task_name
                source_folders = [s for s in task_info.task_instruction if s.strip()]

                base_path = Path('/workspace/rosbag2')
                dataset_path = base_path / task_name

                if len(source_folders) >= 2:
                    # Merge-then-convert mode — resolve each source.
                    source_paths = []
                    for folder_name in source_folders:
                        src = Path(folder_name) if folder_name.startswith('/') \
                            else base_path / folder_name
                        if not src.exists():
                            response.success = False
                            response.message = f'Source folder not found: {src}'
                            return response
                        source_paths.append(str(src))

                    if dataset_path.exists():
                        response.success = False
                        response.message = \
                            f'Output folder already exists: {dataset_path}'
                        return response
                else:
                    # Single-convert mode — dataset_path must exist.
                    source_paths = []
                    if not dataset_path.exists():
                        response.success = False
                        response.message = \
                            f'Dataset path does not exist: {dataset_path}'
                        return response

                conversion_sources = (
                    [Path(src) for src in source_paths]
                    if source_paths else [dataset_path]
                )
                inferred_robot_type, robot_type_error = (
                    self._infer_conversion_robot_type(conversion_sources)
                )
                if robot_type_error:
                    response.success = False
                    response.message = robot_type_error
                    return response

                conversion_robot_type = inferred_robot_type or self.robot_type
                if not conversion_robot_type:
                    response.success = False
                    response.message = (
                        'CONVERT_MP4 requires a robot_type. Select a robot '
                        'type and wait for /set_robot_type to complete before '
                        'converting, or convert a dataset with episode_info.json '
                        'containing robot_type.'
                    )
                    return response

                if (
                    inferred_robot_type and self.robot_type
                    and inferred_robot_type != self.robot_type
                ):
                    self.get_logger().warning(
                        'CONVERT_MP4 robot_type mismatch: '
                        f'current={self.robot_type}, '
                        f'dataset={inferred_robot_type}; '
                        f'using dataset robot_type={inferred_robot_type}'
                    )

                robot_config_path = os.path.join(
                    get_package_share_directory('shared'),
                    'robot_configs', f'{conversion_robot_type}_config.yaml'
                )
                if not os.path.exists(robot_config_path):
                    response.success = False
                    response.message = (
                        f'Robot config not found for {conversion_robot_type}: '
                        f'{robot_config_path}'
                    )
                    return response

                # Read conversion-only knobs off SendCommand.srv (defaulting
                # for old UIs that don't yet send these fields). When neither
                # format flag is set we run both — preserves the pre-D17
                # behaviour where every conversion produced both v2.1 + v3.0.
                conversion_fps = int(getattr(request, 'conversion_fps', 0) or 0)
                convert_v21 = bool(getattr(request, 'convert_v21', False))
                convert_v30 = bool(getattr(request, 'convert_v30', False))
                if not convert_v21 and not convert_v30:
                    convert_v21 = True
                    convert_v30 = True

                # Unpack selection-knob parallel arrays into dicts /
                # tuple before forwarding. cyclo_data_client repacks
                # them into the StartConversion srv's parallel arrays —
                # we keep the wire shape for the cross-node hop only.
                rot_keys = list(getattr(request, 'camera_rotation_keys', []) or [])
                rot_values = list(getattr(request, 'camera_rotation_values', []) or [])
                ui_rotations = {
                    rot_keys[i]: int(rot_values[i])
                    for i in range(min(len(rot_keys), len(rot_values)))
                    if rot_keys[i]
                }
                # yaml's ``rotation_deg`` is already baked into the raw
                # H.264 MP4 by the recorder's transcoder
                # (``cyclo_data/recorder/transcoder.py`` applies
                # ``-vf transpose=N`` during the live record-time encode).
                # The conversion's ``_sync_videos_to_grid`` treats whatever
                # we pass here as an *additional* rotation on top — so
                # merging the yaml defaults in causes a double rotation
                # (270° baked + 270° at convert = 540° = visually 180°
                # flipped + wrong dimensions). Forward only UI overrides;
                # cameras the user didn't touch get rotation=0 (= no extra
                # rotation), which is correct because the baseline already
                # carries the yaml rotation.
                camera_rotations = dict(ui_rotations)
                resize_h = int(getattr(request, 'image_resize_height', 0) or 0)
                resize_w = int(getattr(request, 'image_resize_width', 0) or 0)
                image_resize = (
                    (resize_h, resize_w)
                    if resize_h > 0 and resize_w > 0 else None
                )

                result = self._cyclo_data.start_conversion(
                    dataset_path=str(dataset_path),
                    robot_type=conversion_robot_type,
                    robot_config_path=robot_config_path,
                    source_folders=source_paths,
                    fps=conversion_fps,
                    conversion_output_name=request.conversion_output_name,
                    convert_v21=convert_v21,
                    convert_v30=convert_v30,
                    selected_cameras=list(
                        getattr(request, 'selected_cameras', []) or []
                    ),
                    camera_rotations=camera_rotations,
                    image_resize=image_resize,
                    selected_state_topics=list(
                        getattr(request, 'selected_state_topics', []) or []
                    ),
                    selected_action_topics=list(
                        getattr(request, 'selected_action_topics', []) or []
                    ),
                    selected_joints=list(
                        getattr(request, 'selected_joints', []) or []
                    ),
                )
                if not result.success or result.response is None:
                    response.success = False
                    response.message = result.message or \
                        'cyclo_data /data/convert failed.'
                else:
                    cd_response = result.response
                    response.success = bool(cd_response.success)
                    response.message = (
                        getattr(cd_response, 'message', '') or result.message
                    )
                    if cd_response.success:
                        self.get_logger().info(
                            f'MP4 conversion started for: {dataset_path} '
                            f'(job_id={getattr(cd_response, "job_id", "")})'
                        )

            elif request.command == SendCommand.Request.STOP_INFERENCE:
                with self._state_lock:
                    client = self.container_service_client
                if client is not None:
                    result = self._pause_inference_client(client)
                    if result.success:
                        self._publish_inference_phase(
                            InferenceStatus.PAUSED,
                        )
                        self._save_linked_recording(client)
                    response.success = result.success
                    response.message = result.message or 'Inference paused'
                else:
                    self._save_linked_recording(None)
                    response.success = True
                    response.message = 'No inference session active; pending recording save checked'

            elif request.command == SendCommand.Request.RESUME_INFERENCE:
                resume_action_steps = getattr(request.task_info, 'action_steps', -1)
                if resume_action_steps != -1:
                    self._validate_action_steps_edit(request.task_info)
                    resume_action_steps = request.task_info.action_steps
                with self._state_lock:
                    client = self.container_service_client
                    loaded_publish_to_robot = (
                        self._loaded_inference_publish_to_robot
                    )
                    loaded_initial_pose_sync_duration_s = (
                        self._loaded_inference_initial_pose_sync_duration_s
                    )
                if client is not None:
                    task_instruction = (
                        request.task_info.task_instruction[0]
                        if request.task_info.task_instruction
                        else ''
                    )
                    result = self._resume_inference_client(
                        client,
                        task_instruction=task_instruction,
                        publish_to_robot=loaded_publish_to_robot,
                        initial_pose_sync_duration_s=loaded_initial_pose_sync_duration_s,
                        action_steps=None if resume_action_steps == -1 else resume_action_steps,
                        record=getattr(request.task_info, 'record_inference_mode', False),
                    )
                    response.success = result.success
                    response.message = result.message or 'Inference resumed'
                else:
                    response.success = False
                    response.message = 'No inference session active'

            elif request.command == SendCommand.Request.UPDATE_INSTRUCTION:
                # Mid-run language re-conditioning. Lifecycle stays
                # at INFERENCING — no inference_phase publish.
                self._cache_ui_task_info(
                    request.task_info,
                    'UPDATE_INSTRUCTION',
                )
                with self._state_lock:
                    client = self.container_service_client
                if client is not None:
                    task_instruction = (
                        request.task_info.task_instruction[0]
                        if request.task_info.task_instruction
                        else ''
                    )
                    result = client.inference_command(
                        ContainerServiceClient.CMD_UPDATE_INSTRUCTION,
                        task_instruction=task_instruction,
                    )
                    if result.success:
                        self._loaded_inference_instruction = task_instruction.strip()
                    response.success = result.success
                    response.message = (
                        result.message or 'Instruction updated'
                    )
                else:
                    response.success = False
                    response.message = 'No inference session active'
            else:
                response.success = False
                response.message = 'Unsupported command'


        except Exception as exc:
            raise RuntimeError(f'Error in user interaction: {exc}') from exc
        return response

    def get_robot_types_callback(self, request, response):
        if self.robot_type_list is None:
            self.get_logger().error('Robot type list is not set')
            response.robot_types = []
            response.success = False
            response.message = 'Robot type list is not set'
            return response

        self.get_logger().info(f'Available robot types: {self.robot_type_list}')
        response.robot_types = self.robot_type_list
        response.success = True
        response.message = 'Robot type list retrieved successfully'
        return response

    def get_robot_info_callback(self, request, response):
        if self.robot_section is None:
            response.robot_type = ''
            response.robot_name = ''
            response.urdf_path = ''
            response.success = False
            response.message = 'Robot type has not been set yet'
            return response

        response.robot_type = getattr(self, 'robot_type', '') or ''
        response.robot_name = robot_schema.get_robot_name(self.robot_section)
        response.urdf_path = robot_schema.get_urdf_path(self.robot_section)
        response.state_joint_topics = robot_schema.get_joint_state_topics(
            self.robot_section
        )
        response.action_topics = robot_schema.get_action_topics(
            self.robot_section
        )
        response.action_topic_types = robot_schema.get_action_topic_types(
            self.robot_section
        )
        response.end_effector_links = (
            robot_schema.get_visualization_end_effector_links(
                self.robot_section
            )
        )
        joystick_topics = robot_schema.get_joystick_topics(self.robot_section)
        response.joystick_trigger_topic = joystick_topics['trigger_topic']
        response.joystick_mode_topic = joystick_topics['mode_topic']
        response.success = True
        response.message = 'Robot info retrieved successfully'
        return response

    def get_available_list_callback(self, request, response):
        response.success = True
        response.message = 'Policy and device lists retrieved successfully'
        response.policy_list, response.device_list = ZenohTrainingManager.get_available_list()
        return response

    def get_user_list_callback(self, request, response):
        try:
            if not self.DEFAULT_SAVE_ROOT_PATH.exists():
                response.user_list = []
                response.success = False
                response.message = f'Path {self.DEFAULT_SAVE_ROOT_PATH} does not exist.'
                return response

            folder_names = [
                name for name in os.listdir(self.DEFAULT_SAVE_ROOT_PATH)
                if (self.DEFAULT_SAVE_ROOT_PATH / name).is_dir()
            ]

            response.user_list = folder_names
            response.success = True
            response.message = f'Found {len(folder_names)} user(s).'

        except Exception as e:
            response.user_list = []
            response.success = False
            response.message = f'Error: {str(e)}'

        return response

    def get_dataset_list_callback(self, request, response):
        user_id = request.user_id
        user_path = self.DEFAULT_SAVE_ROOT_PATH / user_id

        try:
            if not user_path.exists() or not user_path.is_dir():
                response.dataset_list = []
                response.success = False
                response.message = f"User ID '{user_id}' does not exist at path: {user_path}"
                return response

            dataset_names = [
                name for name in os.listdir(user_path)
                if (user_path / name).is_dir()
            ]

            response.dataset_list = dataset_names
            response.success = True
            response.message = f"Found {len(dataset_names)} dataset(s) for user '{user_id}'."

        except Exception as e:
            response.dataset_list = []
            response.success = False
            response.message = f'Error: {str(e)}'

        return response

    def get_model_weight_list_callback(self, request, response):
        save_root_path = ZenohTrainingManager.get_weight_save_root_path()
        try:
            if not save_root_path.exists():
                response.success = False
                response.message = f'Path does not exist: {save_root_path}'
                response.model_weight_list = []
                return response

            model_folders = [
                f.name for f in save_root_path.iterdir()
                if f.is_dir()
            ]

            response.success = True
            response.message = f'Found {len(model_folders)} model weights'
            response.model_weight_list = model_folders

        except Exception as e:
            response.success = False
            response.message = f'Error: {str(e)}'
            response.model_weight_list = []

        return response

    def get_training_info_callback(self, request, response):
        """
        Retrieve training configuration from a saved model.

        Loads configuration from train_config.json and populates TrainingInfo message.
        """
        try:
            # Validate request
            if not request.train_config_path:
                response.success = False
                response.message = 'train_config_path is required'
                return response

            # Clean up path (remove leading/trailing whitespace)
            train_config_path = request.train_config_path.strip()
            weight_save_root_path = ZenohTrainingManager.get_weight_save_root_path()
            config_path = weight_save_root_path / train_config_path

            # Check if config file exists
            if not config_path.exists():
                response.success = False
                response.message = f'Model config file not found: {config_path}'
                return response

            # Load and parse configuration
            try:
                with open(config_path, 'r', encoding='utf-8') as f:
                    config_data = json.load(f)

                self.get_logger().info(f'Successfully loaded config from: {config_path}')

                # Populate TrainingInfo message from config
                training_info = response.training_info

                # Dataset configuration
                dataset_config = config_data.get('dataset', {})
                training_info.dataset = dataset_config.get('repo_id', '')

                # Policy configuration
                policy_config = config_data.get('policy', {})
                training_info.policy_type = policy_config.get('type', '')
                training_info.policy_device = policy_config.get('device', 'cuda')

                # Output directory (extract folder name)
                output_dir = config_data.get('output_dir', '')
                if output_dir:
                    training_info.output_folder_name = Path(output_dir).name
                else:
                    training_info.output_folder_name = ''

                # Training parameters with defaults
                training_info.seed = config_data.get('seed', 1000)
                training_info.num_workers = config_data.get('num_workers', 4)
                training_info.batch_size = config_data.get('batch_size', 8)
                training_info.steps = config_data.get('steps', 100000)
                training_info.eval_freq = config_data.get('eval_freq', 20000)
                training_info.log_freq = config_data.get('log_freq', 200)
                training_info.save_freq = config_data.get('save_freq', 1000)

                response.success = True
                response.message = \
                    f'Training configuration loaded successfully from {train_config_path}'

            except json.JSONDecodeError as e:
                response.success = False
                response.message = f'Invalid JSON in config file: {str(e)}'
                return response
            except KeyError as e:
                response.success = False
                response.message = f'Missing required field in config: {str(e)}'
                return response

        except Exception as e:
            self.get_logger().error(f'Error in get_training_info_callback: {str(e)}')
            response.success = False
            response.message = f'Failed to retrieve training info: {str(e)}'

        return response

    def set_robot_type_callback(self, request, response):
        try:
            self.get_logger().info(f'Setting robot type to: {request.robot_type}')
            with self._command_scope(self._inference_command_lock, blocking=False), \
                    self._command_scope(self._recording_command_lock, blocking=False):
                if request.robot_type == self.robot_type and self.communicator is not None:
                    response.success = True
                    response.message = f'Robot type already set to {self.robot_type}'
                    return response
                if request.robot_type != self.robot_type:
                    if (self.on_recording or self.on_inference or self._inference_recording.busy
                            or getattr(self, '_recording_task_info', None) is not None):
                        raise ValueError('Cannot change robot during an active task')
                self.robot_type = request.robot_type
                self.clear_parameters()
                self.init_ros_params(self.robot_type)

                # Prepare rosbag subscriptions on the cyclo_data side so the
                # first recording command starts without warmup delay. Part
                # C2d-5 — prior versions called self.communicator.prepare_rosbag
                # directly; that path now lives behind RecordingCommand.REFRESH_TOPICS.
                if self.communicator is not None:
                    rosbag_topics = self.communicator.get_mcap_topics()
                    cd_result = self._forward_recording(
                        RecordingCommand.Request.REFRESH_TOPICS, include_topics=True,
                    )
                    if cd_result.success and cd_result.response is not None \
                            and cd_result.response.success:
                        self.get_logger().info(
                            f'Rosbag prepared via cyclo_data '
                            f'({len(rosbag_topics)} topics) — ready for recording')
                    else:
                        self.get_logger().warn(
                            'cyclo_data REFRESH_TOPICS forward failed on set_robot_type — '
                            f'{cd_result.message or "no response"}')
                else:
                    self.get_logger().warn('Communicator not initialized — prepare skipped')

            response.success = True
            response.message = f'Robot type set to {self.robot_type}'
            return response

        except Exception as e:
            self.get_logger().error(f'Failed to set robot type: {str(e)}')
            response.success = False
            response.message = f'Failed to set robot type: {str(e)}'
            return response

    def get_replay_data_callback(self, request, response):
        """Handle replay data request for viewing recorded ROSbag data."""
        try:
            bag_path = request.bag_path
            self.get_logger().info(f'Getting replay data for: {bag_path}')

            result = self.replay_data_handler.get_replay_data(bag_path)

            response.success = result.get('success', False)
            response.message = result.get('message', '')

            if response.success:
                response.video_files = result.get('video_files', [])
                response.video_topics = result.get('video_topics', [])
                response.video_fps = result.get('video_fps', [])
                response.frame_indices = result.get('frame_indices', [])
                response.frame_timestamps = result.get('frame_timestamps', [])
                response.joint_timestamps = result.get('joint_timestamps', [])
                response.joint_names = result.get('joint_names', [])
                response.joint_positions = result.get('joint_positions', [])
                response.action_timestamps = result.get('action_timestamps', [])
                response.action_names = result.get('action_names', [])
                response.action_values = result.get('action_values', [])
                response.start_time = result.get('start_time', 0.0)
                response.end_time = result.get('end_time', 0.0)
                response.duration = result.get('duration', 0.0)
                response.video_server_port = self.VIDEO_SERVER_PORT
                response.bag_path = bag_path

            return response

        except Exception as e:
            self.get_logger().error(f'Error in get_replay_data_callback: {str(e)}')
            response.success = False
            response.message = f'Error getting replay data: {str(e)}'
            return response

    def browse_file_callback(self, request, response):
        """Handle file browsing requests."""
        try:
            if request.action == 'get_path':
                result = self.file_browse_utils.handle_get_path_action(
                    request.current_path)
            elif request.action == 'go_parent':
                target_files = None
                target_folders = None

                if hasattr(request, 'target_files') and request.target_files:
                    target_files = set(request.target_files)
                if hasattr(request, 'target_folders') and request.target_folders:
                    target_folders = set(request.target_folders)

                if target_files or target_folders:
                    result = self.file_browse_utils.handle_go_parent_with_target_check(
                        request.current_path,
                        target_files,
                        target_folders)
                else:
                    result = self.file_browse_utils.handle_go_parent_action(
                        request.current_path)
            elif request.action == 'browse':
                target_files = None
                target_folders = None

                if hasattr(request, 'target_files') and request.target_files:
                    target_files = set(request.target_files)
                if hasattr(request, 'target_folders') and request.target_folders:
                    target_folders = set(request.target_folders)

                if target_files or target_folders:
                    result = self.file_browse_utils.handle_browse_with_target_check(
                        request.current_path,
                        request.target_name,
                        target_files,
                        target_folders)
                else:
                    result = self.file_browse_utils.handle_browse_action(
                        request.current_path, request.target_name)
            else:
                result = {
                    'success': False,
                    'message': f'Unknown action: {request.action}',
                    'current_path': '',
                    'parent_path': '',
                    'selected_path': '',
                    'items': []
                }

            response.success = result['success']
            response.message = result['message']
            response.current_path = result['current_path']
            response.parent_path = result['parent_path']
            response.selected_path = result['selected_path']

            response.items = []
            for item_dict in result['items']:
                item = BrowserItem()
                item.name = item_dict['name']
                item.full_path = item_dict['full_path']
                item.is_directory = item_dict['is_directory']
                item.size = item_dict['size']
                item.modified_time = item_dict['modified_time']
                item.has_target_file = item_dict.get('has_target_file', False)
                response.items.append(item)

            return response

        except Exception as e:
            self.get_logger().error(f'Error in browse_file_callback: {str(e)}')
            response.success = False
            response.message = f'Error: {str(e)}'
            response.current_path = ''
            response.parent_path = ''
            response.selected_path = ''
            response.items = []
            return response

    @staticmethod
    def _normalize_policy_path(policy_path: str) -> str:
        """Normalize policy paths for same-checkpoint comparisons."""
        value = (policy_path or '').strip()
        if not value:
            return ''
        return os.path.normpath(value)

    @staticmethod
    def _is_policy_already_loaded_message(message: str) -> bool:
        value = str(message or '').lower()
        return 'already loaded' in value and 'unload' in value

    @staticmethod
    def _normalize_acceleration_mode(value: str) -> str:
        mode = str(value or '').strip().lower()
        if mode in {'', 'none', 'off', 'false', 'pytorch', 'eager'}:
            return 'pytorch'
        if mode in {'trt', 'tensorrt', 'tensorrt_dit', 'dit', 'dit_only'}:
            return 'tensorrt_dit'
        if mode in {
            'trt_full_pipeline',
            'tensorrt_full_pipeline',
            'full_pipeline',
        }:
            return 'tensorrt_full_pipeline'
        return mode

    @classmethod
    def _acceleration_from_task_info(cls, task_info) -> tuple[str, str]:
        mode = cls._normalize_acceleration_mode(
            getattr(task_info, 'acceleration_mode', '')
        )
        engine_path = cls._normalize_policy_path(
            getattr(task_info, 'acceleration_engine_path', '')
        )
        if mode == 'pytorch':
            engine_path = ''
        return mode, engine_path

    @staticmethod
    def _normalize_action_request_mode(value: str) -> str:
        mode = str(value or '').strip().lower()
        if mode == 'sync':
            return 'sync'
        return 'async'

    @classmethod
    def _action_request_mode_from_task_info(cls, task_info) -> str:
        return cls._normalize_action_request_mode(
            getattr(task_info, 'action_request_mode', '')
        )

    @staticmethod
    def _initial_pose_sync_from_task_info(task_info) -> tuple[bool, float]:
        enabled = bool(getattr(task_info, 'initial_pose_sync', False))
        raw_duration = getattr(task_info, 'initial_pose_sync_duration_s', 0.0)
        duration_s = float(raw_duration or 5.0)
        if not math.isfinite(duration_s) or not 1.0 <= duration_s <= 60.0:
            raise ValueError(
                'Initial Pose Sync duration must be between 1.0 and 60.0 seconds'
            )
        return enabled, duration_s

    def _determine_service_prefix(self, task_info) -> str:
        """Determine inference service prefix from task_info or policy config.

        1. If policy_id is namespaced, route by its runtime component.
        2. If task_info has service_type field, use it directly.
        3. Otherwise, use the historical GR00T default.
        """
        policy_id = str(getattr(task_info, 'policy_id', '') or '').strip()
        if ':' in policy_id:
            runtime_id = policy_id.split(':', 1)[0].strip().strip('/')
            if runtime_id:
                prefix = f'/{runtime_id}'
                self.get_logger().info(f'Service prefix from policy_id: {prefix}')
                return prefix

        # Check for explicit service_type in task_info
        service_type = getattr(task_info, 'service_type', None)
        if service_type:
            prefix = f'/{service_type.strip("/")}'
            self.get_logger().info(f'Service prefix from task_info: {prefix}')
            return prefix

        # Default to groot for backward compatibility
        return '/groot'

    def _teardown_inference_client(
        self,
        expected_client=None,
        stop_verified_client=None,
        completion_error='',
    ):
        """Tear down the container service client (STOP + UNLOAD + disconnect).

        Called on inference session end (FINISH), on LOAD/START failure so
        the container is left in a clean state, and before starting a new
        session against a different service prefix. Non-blocking — the
        UNLOAD call happens on a background thread so UI keeps responding
        while CUDA memory releases.
        """
        with self._state_lock:
            client = self.container_service_client
            if expected_client is not None and client is not expected_client:
                return
            if client is None or getattr(self, '_inference_cleanup_client', None) is client:
                return
            sync_was_active = (
                client is not None
                and (
                    self._initial_pose_sync_status_active
                    or self._initial_pose_sync_hold_pending
                )
            )
            sync_stop_required = (
                sync_was_active
                or (
                    client is not None
                    and self._loaded_inference_publish_to_robot
                    and self._loaded_inference_initial_pose_sync
                )
            )

            stop_verified = (stop_verified_client is client and
                             self._inference_verified_stop == (client, self._inference_status_generation))
        if sync_stop_required and not stop_verified:
            stop_verified = self._stop_initial_pose_sync_for_teardown(
                client,
                force=True,
            )

        # Reserve cleanup, but retain ownership until STOP and UNLOAD succeed.
        # Long model predictions can temporarily reject UNLOAD after Stop.
        with self._state_lock:
            if self.container_service_client is not client:
                return
            if expected_client is not None and client is not expected_client:
                return
            if client is None or getattr(self, '_inference_cleanup_client', None) is client:
                return
            stop_verified = (stop_verified and self._inference_verified_stop ==
                             (client, self._inference_status_generation))
            self._inference_cleanup_client = client
            self._inference_status_generation += 1
            self._observe_inference_command(True)
            stop_generation = self._inference_status_generation if stop_verified else None

        def _cleanup():
            completed = False
            try:
                with self._inference_lifecycle_lock:
                    with self._state_lock:
                        if self.container_service_client is not client:
                            # Both clients address the same global runtime. A
                            # replacement LOAD may have won this lock first;
                            # release only the obsolete local client in that case.
                            completed = True
                            return
                        stop_is_current = (stop_generation is not None and
                                           stop_generation == self._inference_status_generation)
                    if not stop_is_current:
                        stopped = client.inference_command(ContainerServiceClient.CMD_STOP)
                        if not stopped.success:
                            raise RuntimeError(f'STOP rejected: {stopped.message}')
                    self._save_linked_recording(client)
                    with self._state_lock:
                        if self.container_service_client is not client:
                            completed = True
                            return
                    unloaded = client.inference_command(ContainerServiceClient.CMD_UNLOAD)
                    if not unloaded.success:
                        raise RuntimeError(f'UNLOAD rejected: {unloaded.message}')
                    self._inference_recording.detach(client)
                    with self._state_lock:
                        if self.container_service_client is client:
                            self.container_service_client = None
                            self._loaded_inference_policy_path = ''
                            self._loaded_inference_policy_id = ''
                            self._loaded_inference_policy_parameters_json = '{}'
                            self._loaded_inference_publish_to_robot = False
                            self._loaded_inference_acceleration_mode = 'pytorch'
                            self._loaded_inference_acceleration_engine_path = ''
                            self._loaded_inference_action_request_mode = 'async'
                            self._loaded_inference_control_hz = 100
                            self._loaded_inference_inference_hz = 15
                            self._loaded_inference_chunk_align_window_s = 0.3
                            self._loaded_inference_initial_pose_sync = False
                            self._loaded_inference_initial_pose_sync_duration_s = 5.0
                            self._initial_pose_sync_status_active = False
                            self._initial_pose_sync_hold_pending = False
                            self._publish_inference_phase(
                                InferenceStatus.READY, error=completion_error,
                            )
                    completed = True
            except Exception as e:
                self.get_logger().error(f'Error tearing down inference: {e}')
                with self._state_lock:
                    if self.container_service_client is client:
                        self._inference_status_snapshot['error'] = str(e)
                        self._broadcast_inference_status()
            finally:
                if completed:
                    try:
                        client._cancelled.set()
                        client.disconnect()
                    except Exception:
                        pass
                with self._state_lock:
                    if self._inference_cleanup_client is client:
                        self._inference_cleanup_client = None
                self._observe_inference_command(False)

        threading.Thread(target=_cleanup, daemon=True).start()

    def _record_trigger_total_segments(self) -> int:
        task_info = (getattr(self, '_recording_task_info', None)
                     or self._prepared_record_task_info)
        if task_info is None:
            return 1
        subtasks = [
            item for item in (task_info.subtask_instruction or [])
            if str(item).strip()
        ]
        return max(1, len(subtasks))

    def _advance_trigger_record_cursor_after_save(self, saved_index: int) -> None:
        total = self._record_trigger_total_segments()
        if saved_index >= total - 1:
            self._trigger_record_active_segment_index = saved_index
            self._trigger_record_next_segment_index = total
            return
        next_index = min(saved_index + 1, total - 1)
        self._trigger_record_active_segment_index = next_index
        self._trigger_record_next_segment_index = next_index

    def _start_record_trigger_segment(self, segment_index: int) -> bool:
        task_info = (getattr(self, '_recording_task_info', None)
                     or self._prepared_record_task_info)
        if task_info is None:
            self.get_logger().warning(
                'Trigger record start ignored: prepare the Record session first')
            return False
        if not self.robot_type:
            self.get_logger().warning(
                'Trigger record start ignored: robot_type is not set')
            return False

        task_name = f'{self.robot_type}_{task_info.task_name}'
        if (getattr(self, '_current_task_name', None) != task_name
                and not self.on_inference):
            self.get_logger().info(
                f'Trigger: initialising task config (task={task_name})')
            self.init_robot_control_parameters_from_user_task(task_info)
            self._current_task_name = task_name

        if self.timer_manager:
            self.timer_manager.start(timer_name='collection')

        self.get_logger().info(
            f'Trigger: START_SEGMENT segment={segment_index}')
        cd_result = self._command_recording(
            RecordingCommand.Request.START_SEGMENT,
            task_info=task_info,
            segment_index=segment_index,
            # Continuing an existing episode must keep its destination.
            inference_recording=bool(getattr(task_info, 'record_inference_mode', False)),
        )
        if (cd_result.success
                and cd_result.response is not None
                and cd_result.response.success):
            return True
        message = (
            cd_result.response.message
            if cd_result.response is not None else cd_result.message
        )
        self.get_logger().error(f'Trigger START_SEGMENT failed: {message}')
        return False

    def _stop_record_trigger_segment(self) -> None:
        task_info = (getattr(self, '_recording_task_info', None)
                     or self._prepared_record_task_info)
        if task_info is None:
            self.get_logger().warning(
                'Trigger record save ignored: prepare the Record session first')
            return
        segment_index = int(self._trigger_record_active_segment_index)
        total = self._record_trigger_total_segments()

        final = segment_index >= total - 1
        command = RecordingCommand.Request.FINISH if final else RecordingCommand.Request.STOP_SEGMENT
        label = 'FINISH' if final else 'STOP_SEGMENT'
        self.get_logger().info(f'Trigger: {label} segment={segment_index}')
        cd_result = self._command_recording(
            command,
            task_info=task_info,
            segment_index=segment_index,
        )
        if not (cd_result.success
                and cd_result.response is not None
                and cd_result.response.success):
            message = (
                cd_result.response.message
                if cd_result.response is not None else cd_result.message
            )
            self.get_logger().error(f'Trigger {label} failed: {message}')
            return

        if final:
            return

        next_index = segment_index + 1
        self._trigger_record_next_segment_index = next_index
        self._start_record_trigger_segment(next_index)

    def _cancel_record_trigger_segment(self) -> None:
        task_info = (getattr(self, '_recording_task_info', None)
                     or self._prepared_record_task_info)
        if task_info is None:
            self.get_logger().warning(
                'Trigger record cancel ignored: prepare the Record session first')
            return
        segment_index = int(self._trigger_record_active_segment_index)
        self.get_logger().info(
            f'Trigger: CANCEL_SEGMENT segment={segment_index}')
        cd_result = self._command_recording(
            RecordingCommand.Request.CANCEL_SEGMENT,
            task_info=task_info,
            segment_index=segment_index,
        )
        if (cd_result.success
                and cd_result.response is not None
                and cd_result.response.success):
            return
        message = (
            cd_result.response.message
            if cd_result.response is not None else cd_result.message
        )
        self.get_logger().error(f'Trigger CANCEL_SEGMENT failed: {message}')

    def handle_joystick_trigger(self, joystick_mode: str):
        try:
            with self._command_scope(self._recording_command_lock, blocking=False):
                self._handle_recording_trigger(joystick_mode)
        except Exception as exc:
            self.get_logger().error(f'Trigger recording failed: {exc}')

    def _handle_recording_trigger(self, joystick_mode: str):
        """
        Handle leader tact triggers as backend-owned recording controls.

        ``right`` toggles start/save. ``left`` cancels the active recording.
        """
        self.get_logger().info(f'Joystick trigger: {joystick_mode}')

        if self.communicator is None:
            self.get_logger().warning(
                f'Joystick trigger ignored without communicator: {joystick_mode}')
            return

        if joystick_mode in ('right', 'left'):
            snapshot_on_recording, _ = self._snapshot_session_state()
            owned_task = getattr(self, '_recording_task_info', None)
            if (snapshot_on_recording
                    and getattr(self, '_recording_start_command', None) == RecordingCommand.Request.START):
                command = (RecordingCommand.Request.STOP if joystick_mode == 'right'
                           else RecordingCommand.Request.CANCEL)
                result = self._command_recording(command)
                if not result.success or result.response is None or not result.response.success:
                    message = result.response.message if result.response is not None else result.message
                    self.get_logger().error(f'Trigger recording failed: {message}')
                return

            if owned_task is None and getattr(self, '_prepared_record_task_info', None) is None:
                self.get_logger().warning(
                    'Record trigger ignored: prepare the Record session first')
                return
            if joystick_mode == 'right':
                if snapshot_on_recording:
                    self._stop_record_trigger_segment()
                elif (owned_task is not None and self._trigger_record_next_segment_index
                      >= self._record_trigger_total_segments()):
                    result = self._command_recording(RecordingCommand.Request.FINISH_EPISODE)
                    if not result.success or result.response is None or not result.response.success:
                        message = result.response.message if result.response is not None else result.message
                        self.get_logger().error(f'Trigger FINISH_EPISODE failed: {message}')
                else:
                    self._start_record_trigger_segment(
                        int(self._trigger_record_next_segment_index)
                    )
            elif snapshot_on_recording:
                self._cancel_record_trigger_segment()
            else:
                self.get_logger().debug(
                    'Record trigger cancel ignored: no active recording')

        elif joystick_mode == 'right_long_time':
            self.get_logger().info('Right long press - reserved for future use')

        elif joystick_mode == 'left_long_time':
            self.get_logger().info('Left long press - reserved for future use')

        else:
            self.get_logger().info(f'Unknown joystick trigger: {joystick_mode}')

    # Leader and UI recording use the prepared Record task and the same
    # command lifecycle; inference never allocates a recording destination.

    # HF API Worker lifecycle + /huggingface/status publisher moved to
    # cyclo_data.HubService (Step 3 Part C2c). The UI-facing
    # /huggingface/control forwarder was retired in Part C2c-ui — the
    # UI now calls /data/hub (HfOperation) directly. HFEndpointStore
    # stays here (set/get/list/select_hf_endpoint services mutate it);
    # cyclo_data reads the same on-disk store for its own token
    # resolution on direct /data/hub calls.

    # MP4 Conversion Worker and the 2 Hz status poll moved to
    # cyclo_data.ConversionService (Step 3 Part C2e). Conversion progress
    # reaches the UI as record_phase=CONVERTING on /data/recording/status
    # (cyclo_data → UI direct, D18).


def main(args=None):
    rclpy.init(args=args)

    node = OrchestratorNode()
    # Record and inference may each wait on one outbound RPC concurrently.
    # Reserve response/status capacity even on hosts with only two CPU cores.
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node._stop_inference_status_monitor()
        # Both HF (Part C2c) and MP4 conversion (Part C2e) workers live
        # in cyclo_data now — nothing orchestrator-side to tear down here.
        executor.shutdown()
        node.destroy_node()
        try:
            rclpy.try_shutdown()
        except RuntimeError as exc:
            # Jazzy's native signal handler can race try_shutdown's context check.
            if rclpy.ok() or 'rcl_shutdown already called' not in str(exc):
                raise


if __name__ == '__main__':
    main()
