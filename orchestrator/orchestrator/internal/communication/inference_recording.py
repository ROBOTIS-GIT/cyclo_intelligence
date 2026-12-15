"""Inference-owned recording lifecycle, separate from manual Record controls."""

from copy import deepcopy
import threading

from interfaces.srv import RecordingCommand


class InferenceRecording:
    def __init__(self, data_client):
        self._data = data_client
        self._lock = threading.RLock()
        self.owner = None
        self.task = None
        self._request_args = {}
        self._pending = None
        self._archive_id = ''
        self._archive_failed = False
        self._error = ''

    @property
    def busy(self):
        with self._lock:
            return self.task is not None or bool(self._pending or self._archive_id)

    def poll(self):
        """Observe receipts without replaying commands or waiting for another caller."""
        if not self._lock.acquire(blocking=False):
            return self._error
        try:
            self._reconcile()
            self._error = ('Inference recording save failed; retry Inference Stop or Start'
                           if self._archive_failed else '')
        except Exception as exc:
            self._error = str(exc)
        finally:
            self._lock.release()
        return self._error

    def detach(self, owner):
        """Release the model client only after capture STOP has been acknowledged."""
        with self._lock:
            if self.owner is not owner:
                return
            if self._pending or not (self._archive_id or self._archive_failed):
                raise ValueError('Inference recording STOP is not confirmed')
            self.owner = None

    def _apply(self, command, result):
        if not result.success or result.response is None or not result.response.success:
            raise ValueError(f'Inference recording failed: {result.message}')
        if command in (RecordingCommand.Request.FINISH, RecordingCommand.Request.FINISH_EPISODE):
            self._archive_id = result.request_id
            self._archive_failed = False
            self._apply_archive(result.response)

    def _apply_archive(self, response):
        state = getattr(response, 'archive_state', '')
        if state == 'completed':
            self.owner = self.task = None
            self._archive_id = ''
            self._archive_failed = False
            self._request_args = {}
            self._error = ''
        elif state == 'failed':
            self._archive_id = ''
            self._archive_failed = True

    def _reconcile(self):
        if self._pending is not None:
            command, request_id = self._pending
            result = self._data.query_recording_result(request_id, inference=True)
            if result.outcome_unknown:
                raise ValueError(result.message)
            self._pending = None
            if not result.success and command == RecordingCommand.Request.START_SEGMENT:
                self.owner = self.task = None
            self._apply(command, result)
        if self._archive_id:
            result = self._data.query_recording_result(self._archive_id, inference=True)
            if result.outcome_unknown:
                raise ValueError(result.message)
            if not result.success or result.response is None or not result.response.success:
                raise ValueError(f'Inference recording receipt failed: {result.message}')
            self._apply_archive(result.response)

    def _command(self, command):
        result = self._data.send_recording_command(
            command, task_info=self.task, inference=True, **self._request_args)
        if result.outcome_unknown:
            self._pending = (command, result.request_id)
            raise ValueError(result.message)
        self._apply(command, result)

    def ready_for_start(self):
        with self._lock:
            self._reconcile()
            if self._archive_failed:
                raise ValueError('Inference recording save failed; retry Inference Stop')
            return not self._archive_id

    def start(self, owner, task, *, robot_type, topics, urdf_path):
        """Return whether this call started a new recording; never reuse another owner."""
        with self._lock:
            self._reconcile()
            # A cleared model has no client to press Stop on. Retry only the
            # failed archive, never START/STOP capture, before accepting a new run.
            if self.owner is None and self._archive_failed:
                self._command(RecordingCommand.Request.FINISH_EPISODE)
            if self._archive_id or self._archive_failed:
                raise ValueError('Inference recording save is pending; retry Inference Stop before Start')
            if self.owner is owner:
                return False
            if self.owner is not None:
                raise ValueError('Finish the previous inference recording before starting another model')
            self.owner = owner
            self.task = deepcopy(task)
            self.task.record_inference_mode = True
            self.task.subtask_instruction = []
            self._request_args = dict(robot_type=robot_type, topics=list(topics),
                                      urdf_path=urdf_path, segment_index=0)
            try:
                self._command(RecordingCommand.Request.START_SEGMENT)
            except Exception:
                # An unknown response may have opened writers. Retain its
                # ownership and receipt until a query proves what happened.
                if self._pending is None:
                    self.owner = self.task = None
                raise
            return True

    def save(self, owner):
        with self._lock:
            if self.owner is not owner and self.owner is not None:
                return
            self._reconcile()
            if self.task is None or self._archive_id:
                return
            command = (RecordingCommand.Request.FINISH_EPISODE if self._archive_failed
                       else RecordingCommand.Request.FINISH)
            self._command(command)
