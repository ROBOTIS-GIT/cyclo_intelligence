# Copyright 2025 ROBOTIS CO., LTD.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""/data/hub service — HfOperation handler.

Step 3 Part C2c migrated the real HF pipeline here from
orchestrator.OrchestratorNode (atomic swap — ownership of HfApiWorker
and the /huggingface/status publisher moves in a single commit so the
worker is never alive in two places simultaneously).

Request routing (Part C2c-ui):
  * UI calls /data/hub directly with HfOperation (enum payload). It
    does not carry tokens; HubService falls back to the file-backed
    HFEndpointStore to resolve endpoint + token.
  * Programmatic callers (e.g. future orchestrator plumbing) may
    inline endpoint + token in the request to skip the store lookup.
  * HFEndpointStore is mutated only by the orchestrator-side services
    (set / get / list / select_hf_endpoint). The store uses its own
    internal file lock, so cyclo_data's read-only resolve() is safe.

HfApiWorker lifecycle:
  * Eager start on service __init__.
  * 2 Hz status poll → HFOperationStatus publish on /huggingface/status
    (topic name preserved for UI backwards compat).
  * Auto-shutdown after 5 idle cycles; lazy restart on next request.
  * CANCEL stops the worker before publishing the job's "Idle / stop".
    Admissions and polls use the same dedicated callback group.
"""

import threading
from typing import Optional

from rclpy.callback_groups import MutuallyExclusiveCallbackGroup

from cyclo_data.hub.api_worker import HfApiWorker
from cyclo_data.hub.endpoint_store import HFEndpointStore

from interfaces.msg import DataOperationStatus, HFOperationStatus, HFTransferProgress
from interfaces.srv import HfOperation


_OPERATION_STR = {
    HfOperation.Request.UPLOAD: 'upload',
    HfOperation.Request.DOWNLOAD: 'download',
    HfOperation.Request.CANCEL: 'cancel',
}

_REPO_TYPE_STR = {
    HfOperation.Request.DATASET: 'dataset',
    HfOperation.Request.MODEL: 'model',
}


class HubService:
    SERVICE_NAME = '/data/hub'
    STATUS_TOPIC = '/huggingface/status'
    TRANSFER_PROGRESS_TOPIC = '/huggingface/transfer_progress'
    STATUS_PERIOD_SEC = 0.5
    IDLE_TICKS_BEFORE_SHUTDOWN = 5

    def __init__(self, node, status_publisher):
        self._node = node
        self._data_status_pub = status_publisher  # umbrella /data/status

        self._hf_status_pub = node.create_publisher(
            HFOperationStatus, self.STATUS_TOPIC, 10)
        self._transfer_progress_pub = node.create_publisher(
            HFTransferProgress, self.TRANSFER_PROGRESS_TOPIC, 10)

        # Read-only fallback resolver. When a caller (e.g. the UI) invokes
        # /data/hub without inlining endpoint + token we consult the
        # file-based store here. Orchestrator remains the sole writer
        # (set_hf_user / select_hf_endpoint / …), so concurrent reads are
        # safe under the store's internal lock.
        self._endpoint_store = HFEndpointStore()

        self._api_worker: Optional[HfApiWorker] = None
        self._status_timer = None
        self._idle_count = 0
        self._last_status = None
        # Serialize admission, polling and cancellation for this one worker
        # without sharing the recorder's callback group. Shutdown runs outside ROS.
        self._callback_group = MutuallyExclusiveCallbackGroup()
        self._state_lock = threading.Lock()

        self._server = node.create_service(
            HfOperation,
            self.SERVICE_NAME,
            self._callback,
            callback_group=self._callback_group,
        )
        node.get_logger().info(f'Service advertised: {self.SERVICE_NAME}')

        self._init_worker()

    # ------------------------------------------------------------------
    # Worker lifecycle
    # ------------------------------------------------------------------

    def _init_worker(self):
        # Spawn the worker outside the lock; process startup can block.
        try:
            worker = HfApiWorker(logger=self._node.get_logger())
            if not worker.start():
                return
        except Exception as exc:  # noqa: BLE001
            self._node.get_logger().error(f'Error initializing HF API Worker: {exc}')
            return

        timer = self._node.create_timer(
            self.STATUS_PERIOD_SEC,
            self._status_timer_callback,
            callback_group=self._callback_group,
        )
        with self._state_lock:
            self._api_worker = worker
            self._status_timer = timer
            self._idle_count = 0

    def shutdown(self):
        """Explicit cleanup hook invoked by cyclo_data_node on shutdown."""
        self._cleanup_worker()

    # ------------------------------------------------------------------
    # Service callback
    # ------------------------------------------------------------------

    def _callback(self, request, response):
        op_str = _OPERATION_STR.get(request.operation)
        repo_type_str = _REPO_TYPE_STR.get(request.repo_type)

        if op_str is None:
            response.success = False
            response.job_id = ''
            response.message = f'Unknown HF operation: {request.operation}'
            self._node.get_logger().warning(response.message)
            return response
        if repo_type_str is None:
            response.success = False
            response.job_id = ''
            response.message = f'Unknown repo_type: {request.repo_type}'
            self._node.get_logger().warning(f'HF {op_str} rejected: {response.message}')
            return response

        if request.operation == HfOperation.Request.CANCEL:
            return self._handle_cancel(response)

        return self._handle_transfer(request, response, op_str, repo_type_str)

    def _handle_cancel(self, response):
        with self._state_lock:
            worker = self._api_worker
        if worker is None or not worker.is_busy():
            response.success = False
            response.message = 'No active Hugging Face transfer to cancel.'
            self._node.get_logger().warning(f'HF cancel rejected: {response.message}')
            return response
        try:
            # A short transfer may already have finished since the last poll.
            status = worker.check_task_status()
            if not worker.is_busy() or not worker.is_alive():
                self._publish_hf_status(status)
                response.success = False
                response.message = 'The Hugging Face transfer already ended.'
                self._node.get_logger().warning(
                    f'HF cancel rejected: {response.message} | job_id={status["job_id"]}')
                return response
            response.job_id = worker.job_id
            job = f'operation={status["operation"]} repo={status["repo_id"]} job_id={worker.job_id}'
            self._node.get_logger().info(f'HF cancel requested | {job}')
            process = worker.process
            self._cleanup_worker()
            if process is not None and process.is_alive():
                self._node.get_logger().warning(f'HF cancellation unconfirmed | {job}')
            else:
                self._node.get_logger().info(f'HF cancellation finished locally | {job}')
            status.update(operation='stop', status='Idle', message='Transfer cancelled.', progress={})
            self._publish_hf_status(status)
            response.success = True
            response.message = 'Transfer cancelled.'
            self._publish_data_status(
                DataOperationStatus.CANCELLED, 'cancel', response.message, response.job_id)
        except Exception as exc:  # noqa: BLE001
            self._node.get_logger().error(f'HF cancellation failed: {type(exc).__name__} | job_id={worker.job_id}')
            response.success = False
            response.job_id = ''
            response.message = f'Cancel failed: {exc}'
        return response

    def _handle_transfer(self, request, response, op_str, repo_type_str):
        if not request.repo_id or not request.local_dir:
            response.success = False
            response.job_id = ''
            response.message = 'repo_id and local_dir are required for UPLOAD/DOWNLOAD.'
            self._node.get_logger().warning(f'HF {op_str} rejected: {response.message}')
            return response

        endpoint = request.endpoint
        token = request.token
        if not endpoint or not token:
            # UI (direct /data/hub caller) does not carry tokens in its
            # request; resolve via the endpoint store instead.
            entry = self._endpoint_store.resolve(endpoint or '')
            if entry is None:
                self._node.get_logger().warning(
                    f'HF {op_str} rejected: repo={request.repo_id} no registered endpoint')
                response.success = False
                response.job_id = ''
                response.message = (
                    'No HuggingFace endpoint registered '
                    f'(requested: {endpoint or "<active>"}). '
                    'Register a token from the UI first.'
                )
                return response
            endpoint = entry.endpoint
            token = entry.token

        with self._state_lock:
            worker = self._api_worker
        if worker is None or not worker.is_alive():
            if worker is not None:
                self._cleanup_worker()
            self._node.get_logger().info('HF API Worker not running, restarting...')
            self._init_worker()
            with self._state_lock:
                worker = self._api_worker

        if worker is None:
            response.success = False
            response.job_id = ''
            response.message = 'HF API Worker could not be started.'
            self._node.get_logger().error(f'HF {op_str} rejected: {response.message}')
            return response

        if worker.is_busy():
            self._node.get_logger().warning('HF API Worker is currently busy with another task')
            response.success = False
            response.job_id = ''
            response.message = 'HF API Worker is currently busy with another task'
            return response

        request_data = {
            'mode': op_str,
            'repo_id': request.repo_id,
            'local_dir': request.local_dir,
            'repo_type': repo_type_str,
            'author': request.author,
            'endpoint': endpoint,
            'token': token,
        }
        if worker.send_request(request_data):
            self._node.get_logger().info(
                f'HF {op_str} queued | repo={request.repo_id} path={request.local_dir} job_id={worker.job_id}')
            response.success = True
            response.job_id = worker.job_id
            response.message = (
                f'HF API request started: {op_str} for {request.repo_id} '
                f'via {endpoint}'
            )
            self._publish_data_status(
                DataOperationStatus.RUNNING,
                f'{op_str}_{repo_type_str}',
                response.message,
                response.job_id,
            )
        else:
            response.success = False
            response.job_id = ''
            response.message = 'Failed to send request to HF API Worker'
            self._node.get_logger().error(
                f'HF {op_str} rejected: {response.message} | repo={request.repo_id}')
        return response

    # ------------------------------------------------------------------
    # Status polling
    # ------------------------------------------------------------------

    def _status_timer_callback(self):
        with self._state_lock:
            worker = self._api_worker
        if worker is None:
            return
        try:
            status = worker.check_task_status()
            self._publish_hf_status(status)

            current = status.get('status', 'Unknown')
            if current == 'Failed' and not worker.is_alive():
                self._cleanup_worker()
                return
            with self._state_lock:
                last_status = self._last_status
                last = (
                    last_status.get('status', 'Unknown')
                    if last_status else 'Unknown'
                )
                changed = last_status is not None and last != current
                self._last_status = status
                if current == 'Idle':
                    self._idle_count += 1
                    idle_count = self._idle_count
                else:
                    self._idle_count = 0
                    idle_count = 0

            if changed:
                self._node.get_logger().info(
                    f'HF API Status changed: {last} -> {current}')

            if current == 'Idle' and idle_count >= self.IDLE_TICKS_BEFORE_SHUTDOWN:
                self._node.get_logger().info(
                    f'HF API Worker idle for {self.IDLE_TICKS_BEFORE_SHUTDOWN} '
                    'cycles, shutting down worker and timer.')
                self._cleanup_worker()
        except Exception as exc:  # noqa: BLE001
            self._node.get_logger().error(f'Error in HF status timer callback: {exc}')

    def _publish_hf_status(self, status):
        msg = HFOperationStatus()
        msg.operation = status.get('operation', 'Unknown')
        msg.status = status.get('status', 'Unknown')
        msg.repo_id = status.get('repo_id', '')
        msg.local_path = status.get('local_path', '')
        msg.message = status.get('message', '')
        progress = status.get('progress', {})
        msg.progress_current = min(65535, progress.get('current', 0))
        msg.progress_total = min(65535, progress.get('total', 0))
        msg.progress_percentage = progress.get('percentage', 0.0)
        if status.get('job_id'):
            detail = HFTransferProgress()
            detail.job_id = status['job_id']
            detail.state = msg
            detail.repo_type = status.get('repo_type', '')
            detail.transferred_bytes = progress.get('transferred_bytes', 0)
            detail.total_bytes = progress.get('total_bytes', 0)
            detail.bytes_per_second = progress.get('bytes_per_second', 0.0)
            detail.eta_seconds = progress.get('eta_seconds', -1)
            self._transfer_progress_pub.publish(detail)
        self._hf_status_pub.publish(msg)

    def _publish_data_status(self, status: int, stage: str, message: str, job_id: str) -> None:
        msg = DataOperationStatus()
        msg.operation_type = DataOperationStatus.OP_HF
        msg.status = status
        msg.job_id = job_id
        msg.progress_percentage = 0.0
        msg.stage = stage
        msg.message = message
        self._data_status_pub.publish(msg)

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def _cleanup_worker(self):
        with self._state_lock:
            timer = self._status_timer
            worker = self._api_worker
            self._status_timer = None
            self._api_worker = None
        try:
            if timer is not None:
                self._node.destroy_timer(timer)
        finally:
            if worker is not None:
                worker.stop()
