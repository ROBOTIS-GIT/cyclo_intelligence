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
# Author: Dongyun Kim

"""
ContainerServiceClient - Unified ROS2 Service Client for container communication.

Generic client that manages a selected model worker while sending inference
lifecycle commands to the central Cyclo Policy Runtime.

Supports both inference and training services:
  - /policy/inference_command   (central Policy Runtime)
  - /{prefix}/train             (TrainModel)
  - /{prefix}/stop              (StopTraining — training only)
  - /{prefix}/status            (TrainingStatus)
"""

from dataclasses import dataclass
import logging
import math
import os
import threading
import time
import uuid
from typing import Any, Callable, Dict, Optional

from interfaces.msg import TrainingProgress
from interfaces.srv import (
    InferenceCommand,
    StopTraining,
    TrainingStatus,
    TrainModel,
)
from rclpy.callback_groups import CallbackGroup, ReentrantCallbackGroup
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy


def _env_float(name: str, default: float, logger) -> float:
    value = os.environ.get(name)
    if value is None or value.strip() == '':
        return default
    try:
        parsed = float(value)
    except ValueError:
        logger.warning(f"Invalid {name}={value!r}; using default {default:.1f}s")
        return default
    return parsed if parsed > 0 else default


def _uint16_or_zero(value: object) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError):
        return 0
    return parsed if 0 < parsed <= 65535 else 0


def _positive_float_or_zero(value: object) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    return parsed if math.isfinite(parsed) and parsed > 0.0 else 0.0


@dataclass
class ServiceResponse:
    success: bool
    message: str
    data: Dict[str, Any]
    request_id: str

    @classmethod
    def from_service_response(
        cls, response: Any, request_id: str = ''
    ) -> 'ServiceResponse':
        if response is None:
            return cls(
                success=False,
                message='No response from service (timeout or error)',
                data={},
                request_id=request_id
            )
        return cls(
            success=getattr(response, 'success', False),
            message=getattr(response, 'message', ''),
            data=cls._extract_data(response),
            request_id=request_id
        )

    @staticmethod
    def _extract_data(response: Any) -> Dict[str, Any]:
        data = {}
        for attr in [
            'job_id', 'state', 'step', 'total_steps', 'loss',
            'learning_rate', 'chunk_size', 'action_dim',
            'runtime_state', 'loaded_model_path', 'loaded_policy_id',
            'loaded_policy_parameters_json', 'publish_to_robot',
            'loaded_action_request_mode', 'loaded_acceleration_mode',
            'loaded_acceleration_engine_path', 'loaded_control_hz',
            'loaded_inference_hz', 'loaded_chunk_align_window_s',
            'loaded_action_steps',
            'observed_chunk_size',
            'loaded_initial_pose_sync', 'loaded_initial_pose_sync_duration_s',
            'runtime_error',
            'orchestrated_handoff', 'handoff_token', 'handoff_ready',
        ]:
            if hasattr(response, attr):
                data[attr] = getattr(response, attr)
        for attr in [
            'policies', 'checkpoints', 'models',
            'action_chunk', 'action_keys',
        ]:
            if hasattr(response, attr):
                data[attr] = list(getattr(response, attr))
        return data



class ContainerServiceClient:
    """Unified ROS2 service client for inference/training containers.

    Works with any container (GR00T, LeRobot, etc.) that implements
    the standard service interface, parameterized by service_prefix.
    """

    # InferenceCommand enum — mirrors interfaces/srv/InferenceCommand.srv.
    # The .srv file is canonical; these mirror constants are for ergonomic
    # call sites (orchestrator dispatchers).
    CMD_LOAD = 0
    CMD_START = 1
    CMD_PAUSE = 2
    CMD_RESUME = 3
    CMD_STOP = 4
    CMD_UNLOAD = 5
    CMD_UPDATE_INSTRUCTION = 6
    CMD_STATUS = 7
    _LIFECYCLE = {
        CMD_LOAD: 'LOAD', CMD_START: 'START', CMD_PAUSE: 'PAUSE',
        CMD_RESUME: 'RESUME', CMD_STOP: 'STOP', CMD_UNLOAD: 'UNLOAD',
    }

    def __init__(
        self,
        node: Node,
        service_prefix: str = "/groot",
        timeout_sec: float = 180.0,
        callback_group: Optional[CallbackGroup] = None,
        command_observer: Optional[Callable[[bool], None]] = None,
        inference_only: bool = False,
    ):
        self._node = node
        self._logger = node.get_logger() if node is not None else logging.getLogger(__name__)
        self._service_prefix = service_prefix
        self._command_observer = command_observer
        self._inference_only = inference_only
        self.timeout_sec = timeout_sec
        self.load_timeout_sec = _env_float(
            "INFERENCE_LOAD_TIMEOUT_SEC",
            7200.0,
            self._logger,
        )
        self.load_availability_timeout_sec = _env_float(
            "INFERENCE_LOAD_AVAILABILITY_TIMEOUT_SEC",
            180.0,
            self._logger,
        )
        self._connected = False
        self._cancelled = threading.Event()
        self._callback_group = callback_group

        # Service clients
        self._inference_command_client = None
        self._stop_client = None
        self._train_client = None
        self._status_client = None

        # Subscribers
        self._progress_sub = None

    # --- Service name properties ---

    @property
    def service_inference_command(self) -> str:
        return "/policy/inference_command"

    @property
    def service_prefix(self) -> str:
        return self._service_prefix

    @property
    def service_stop(self) -> str:
        return f"{self._service_prefix}/stop"

    @property
    def service_train(self) -> str:
        return f"{self._service_prefix}/train"

    @property
    def service_status(self) -> str:
        return f"{self._service_prefix}/status"

    @property
    def topic_progress(self) -> str:
        return f"{self._service_prefix}/progress"

    # --- Connection management ---

    def connect(self) -> bool:
        """Create ROS2 service clients for container communication."""
        if self._connected:
            return True

        if self._node is None:
            self._logger.error("No ROS2 node provided")
            return False

        try:
            if self._callback_group is None:
                self._callback_group = ReentrantCallbackGroup()

            self._inference_command_client = self._node.create_client(
                InferenceCommand,
                self.service_inference_command,
                callback_group=self._callback_group,
            )
            if self._inference_only:
                self._connected = True
                return True
            self._stop_client = self._node.create_client(
                StopTraining,
                self.service_stop,
                callback_group=self._callback_group,
            )
            self._train_client = self._node.create_client(
                TrainModel,
                self.service_train,
                callback_group=self._callback_group,
            )
            self._status_client = self._node.create_client(
                TrainingStatus,
                self.service_status,
                callback_group=self._callback_group,
            )

            self._connected = True
            self._logger.info(f"Created container service clients: prefix={self._service_prefix}")
            return True
        except Exception as e:
            self._logger.error(f"Failed to create container service clients: prefix={self._service_prefix}: {e}")
            return False

    def disconnect(self):
        """Destroy all service clients and subscribers."""
        if self._progress_sub is not None:
            try:
                self._node.destroy_subscription(self._progress_sub)
            except Exception:
                pass
            self._progress_sub = None

        clients = [
            ("_inference_command_client", self._inference_command_client),
            ("_stop_client", self._stop_client),
            ("_train_client", self._train_client),
            ("_status_client", self._status_client),
        ]
        for name, client in clients:
            if client is not None:
                try:
                    self._node.destroy_client(client)
                except Exception as e:
                    self._logger.debug(f"Error destroying client {name}: prefix={self._service_prefix}: {e}")

        self._inference_command_client = None
        self._stop_client = None
        self._train_client = None
        self._status_client = None
        self._connected = False

    # --- Core service call ---

    def _call_service(
        self,
        client,
        request,
        service_name: str,
        timeout_sec: float = None,
        availability_timeout_sec: float = 5.0,
    ) -> ServiceResponse:
        """Call a ROS2 service and return ServiceResponse."""
        if not self._connected:
            return ServiceResponse(
                success=False,
                message="Not connected to container services",
                data={},
                request_id="",
            )

        if client is None:
            return ServiceResponse(
                success=False,
                message=f"Service client not initialized: {service_name}",
                data={},
                request_id="",
            )

        timeout = timeout_sec or self.timeout_sec

        try:
            if not client.wait_for_service(timeout_sec=availability_timeout_sec):
                return ServiceResponse(
                    success=False,
                    message=(
                        f"Service not available after "
                        f"{availability_timeout_sec:.1f}s: {service_name}"
                    ),
                    data={},
                    request_id="",
                )

            self._logger.debug(f"Calling service {service_name}")
            future = client.call_async(request)

            # Wait for the executor to resolve the future.
            # MultiThreadedExecutor + dedicated client callback group ensures
            # the response is processed on a separate thread, so this never
            # deadlocks even when called from a service callback.
            done_event = threading.Event()
            future.add_done_callback(lambda _: done_event.set())

            # Wait in short intervals so we can also check _cancelled.
            deadline = time.perf_counter() + timeout
            while not done_event.is_set():
                if self._cancelled.is_set():
                    break
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    break
                done_event.wait(timeout=min(remaining, 1.0))

            if future.done():
                response = future.result()
                if response is not None:
                    return ServiceResponse.from_service_response(response)
                else:
                    return ServiceResponse(
                        success=False,
                        message=f"Service call returned None: {service_name}",
                        data={},
                        request_id="",
                    )
            else:
                future.cancel()
                reason = "cancelled" if self._cancelled.is_set() else "timed out"
                return ServiceResponse(
                    success=False,
                    message=f"Service call {reason}: {service_name}",
                    data={},
                    request_id="",
                )
        except Exception as e:
            self._logger.error(f"Service call to {service_name} failed: prefix={self._service_prefix}: {e}")
            return ServiceResponse(
                success=False,
                message=f"Service call failed: {str(e)}",
                data={},
                request_id="",
            )

    # --- Inference lifecycle (Step 4 §10.5) ---

    def inference_command(
        self,
        command: int,
        model_path: str = "",
        embodiment_tag: str = "",
        robot_type: str = "",
        task_instruction: str = "",
        publish_to_robot: bool = False,
        action_request_mode: str = "async",
        acceleration_mode: str = "",
        acceleration_engine_path: str = "",
        control_hz: int = 0,
        inference_hz: int = 0,
        chunk_align_window_s: float = 0.0,
        initial_pose_sync: bool = False,
        initial_pose_sync_duration_s: float = 5.0,
        policy_id: str = "",
        policy_parameters_json: str = "",
        timeout_sec: Optional[float] = None,
        action_steps: Optional[int] = None,
        orchestrated_handoff: bool = False,
        handoff_token: str = "",
    ) -> ServiceResponse:
        """Call /policy/inference_command (InferenceCommand.srv).

        Use the ``CMD_*`` class constants for ``command``. Only LOAD needs
        the model/embodiment/robot_type fields; pass empty strings for the
        other commands. ``task_instruction`` is used by LOAD (training-time
        conditioning) and RESUME (online re-conditioning). ``publish_to_robot``
        gates the policy container's robot command publishers; false is
        simulation / 3D preview only. ``action_request_mode`` controls whether
        the central Policy Runtime prefetches chunks ("async") or waits for the
        current buffer to drain ("sync"). ``acceleration_mode`` and
        ``acceleration_engine_path`` are LOAD-time runtime optimization knobs.
        ``control_hz``, ``inference_hz``, and ``chunk_align_window_s`` configure
        the Policy Runtime's action processing at LOAD time. Zero values keep
        the Cyclo container's environment/default settings.

        Timeout defaults to INFERENCE_LOAD_TIMEOUT_SEC for LOAD (CUDA init,
        weight load, and first-time gated backbone downloads) and 10 s for
        everything else; override via ``timeout_sec``.
        """
        request = InferenceCommand.Request()
        request.command = int(command)
        if orchestrated_handoff or handoff_token:
            if not hasattr(request, 'orchestrated_handoff'):
                raise RuntimeError('Rebuild interfaces and restart Cyclo before coordinated handoff')
            request.orchestrated_handoff = orchestrated_handoff
            request.handoff_token = handoff_token
        request.model_path = model_path
        request.embodiment_tag = embodiment_tag
        request.robot_type = robot_type
        request.task_instruction = task_instruction
        if hasattr(request, "publish_to_robot"):
            request.publish_to_robot = bool(publish_to_robot)
        if hasattr(request, "action_request_mode"):
            request.action_request_mode = str(action_request_mode or "async")
        if hasattr(request, "acceleration_mode"):
            request.acceleration_mode = str(acceleration_mode or "")
        if hasattr(request, "acceleration_engine_path"):
            request.acceleration_engine_path = str(acceleration_engine_path or "")
        if hasattr(request, "control_hz"):
            request.control_hz = _uint16_or_zero(control_hz)
        if hasattr(request, "inference_hz"):
            request.inference_hz = _uint16_or_zero(inference_hz)
        if hasattr(request, "chunk_align_window_s"):
            request.chunk_align_window_s = _positive_float_or_zero(
                chunk_align_window_s
            )
        if action_steps is not None and (type(action_steps) is not int or not 0 <= action_steps <= 2147483647):
            raise ValueError("action_steps must be a non-negative int32")
        if hasattr(request, "action_steps"):
            request.action_steps = -1 if action_steps is None else action_steps
        elif action_steps:
            raise RuntimeError("Rebuild interfaces before using Action Steps")
        if hasattr(request, "initial_pose_sync"):
            request.initial_pose_sync = bool(initial_pose_sync)
        if hasattr(request, "initial_pose_sync_duration_s"):
            request.initial_pose_sync_duration_s = float(
                initial_pose_sync_duration_s
            )
        if hasattr(request, "policy_id"):
            request.policy_id = str(policy_id or "")
        if hasattr(request, "policy_parameters_json"):
            request.policy_parameters_json = str(policy_parameters_json or "")

        if timeout_sec is None:
            timeout_sec = (
                self.load_timeout_sec if command == self.CMD_LOAD else 10.0
            )
        availability_timeout_sec = (
            self.load_availability_timeout_sec
            if command == self.CMD_LOAD
            else (timeout_sec if command == self.CMD_STATUS else 10.0)
        )

        # Keep polling and the instruction payload out of the incident log.
        action = self._LIFECYCLE.get(command)
        if action:
            call_id = uuid.uuid4().hex
            target = f' policy={policy_id} model={model_path}' if command == self.CMD_LOAD else ''
            self._logger.info(
                f'Inference {action} requested | worker={self._service_prefix}{target} call_id={call_id}')
            started = time.monotonic()
        observer = self._command_observer if command != self.CMD_STATUS else None
        if observer:
            observer(True)
        try:
            result = self._call_service(
                self._inference_command_client,
                request,
                self.service_inference_command,
                timeout_sec=timeout_sec,
                availability_timeout_sec=availability_timeout_sec,
            )
        finally:
            if observer:
                observer(False)
        if action:
            elapsed_ms = (time.monotonic() - started) * 1000
            state = (getattr(result, 'data', None) or {}).get('runtime_state')
            details = (f'worker={self._service_prefix} state={state or "unknown"} '
                       f'elapsed_ms={elapsed_ms:.0f} call_id={call_id}')
            if getattr(result, 'success', False):
                self._logger.info(f'Inference {action} acknowledged | {details}')
            elif state:
                self._logger.warning(f'Inference {action} rejected: {result.message} | {details}')
            else:
                reason = getattr(result, 'message', 'no response')
                self._logger.warning(f'Inference {action} not confirmed: {reason} | {details}')
        return result

    # --- Training services ---

    def start_training(
        self,
        policy_type: str,
        dataset_path: str,
        output_dir: str = '',
        num_epochs: int = 0,
        batch_size: int = 0,
        learning_rate: float = 0.0,
        eval_freq: int = 0,
        log_freq: int = 0,
        save_freq: int = 0,
        wandb_project: str = '',
    ) -> ServiceResponse:
        """Call /{prefix}/train to start training."""
        request = TrainModel.Request()
        request.policy_type = policy_type
        request.dataset_path = dataset_path
        request.output_dir = output_dir
        request.steps = num_epochs
        request.batch_size = batch_size
        request.learning_rate = learning_rate
        request.eval_freq = eval_freq
        request.log_freq = log_freq
        request.save_freq = save_freq
        request.wandb_project = wandb_project
        request.push_to_hub = False

        return self._call_service(
            self._train_client, request, self.service_train
        )

    def resume_training(self, checkpoint_path: str) -> ServiceResponse:
        """Call /{prefix}/train to resume training from checkpoint."""
        request = TrainModel.Request()
        request.policy_type = ''
        request.dataset_path = ''
        request.output_dir = checkpoint_path
        request.steps = 0
        request.batch_size = 0
        request.learning_rate = 0.0
        request.eval_freq = 0
        request.log_freq = 0
        request.save_freq = 0
        request.wandb_project = ''
        request.push_to_hub = False

        return self._call_service(
            self._train_client, request, self.service_train
        )

    def stop_training(self) -> ServiceResponse:
        """Call /{prefix}/stop to stop training."""
        request = StopTraining.Request()
        return self._call_service(
            self._stop_client, request, self.service_stop
        )

    def get_training_status(self) -> ServiceResponse:
        """Call /{prefix}/status to get training status."""
        request = TrainingStatus.Request()
        return self._call_service(
            self._status_client, request, self.service_status
        )

    # --- Subscriptions ---

    def subscribe_progress(self, callback: Callable[[Dict], None]) -> bool:
        """Subscribe to /{prefix}/progress topic for training updates."""
        try:
            qos = QoSProfile(
                depth=10,
                reliability=ReliabilityPolicy.RELIABLE
            )

            def on_progress(msg: TrainingProgress):
                data = {
                    'status': msg.state,
                    'step': msg.step,
                    'total_steps': msg.total_steps,
                    'epoch': msg.epoch,
                    'loss': msg.loss,
                    'learning_rate': msg.learning_rate,
                    'gradient_norm': msg.gradient_norm,
                    'samples_per_second': msg.samples_per_second,
                    'elapsed_seconds': msg.elapsed_seconds,
                    'eta_seconds': msg.eta_seconds,
                }
                callback(data)

            self._progress_sub = self._node.create_subscription(
                TrainingProgress,
                self.topic_progress,
                on_progress,
                qos
            )
            return True
        except Exception as e:
            self._logger.error(f'Failed to subscribe to {self.topic_progress}: {e}')
            return False
