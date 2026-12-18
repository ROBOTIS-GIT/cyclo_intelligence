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

import logging
import multiprocessing
import os
import queue
import subprocess
import time
from uuid import uuid4

from cyclo_data.recorder.session_manager import DataManager


def _failure_detail(exc):
    """Safe for ROS and UI: HTTP exception text may contain credentials or signed URLs."""
    status = getattr(getattr(exc, 'response', None), 'status_code', None)
    if isinstance(status, int):
        return f'{type(exc).__name__} (HTTP {status})'
    if isinstance(exc, subprocess.CalledProcessError):
        return f'hf CLI exited with code {exc.returncode}'
    if isinstance(exc, OSError) and exc.errno is not None:
        return f'{type(exc).__name__} ({os.strerror(exc.errno)})'
    return type(exc).__name__


class _TaskProgressQueue:
    """Tag updates so late messages cannot leak into a subsequent transfer."""

    def __init__(self, progress_queue, request_id):
        self._queue = progress_queue
        self._request_id = request_id

    def put_nowait(self, progress):
        self._queue.put_nowait((self._request_id, progress))


class HfApiWorker:

    # Cap the progress queue so a slow consumer cannot let the producer
    # grow it without bound during long HF uploads / downloads.
    _PROGRESS_QUEUE_MAX = 200
    # Cap on items drained per check_task_status() call so a flooded queue
    # never makes one status check O(N) over the entire backlog.
    _PROGRESS_DRAIN_BATCH = 50
    # Bound the request / result queues. By design at most one request is
    # in flight (the service rejects a second one), so 10 is generous
    # head-room; the cap mostly prevents a buggy producer / stuck
    # consumer from growing the queue without bound across a long-lived
    # worker.
    _INPUT_QUEUE_MAX = 10
    _OUTPUT_QUEUE_MAX = 10

    def __init__(self, *, logger=None):
        # Do not inherit ROS executor threads or logging locks from the parent.
        self._context = multiprocessing.get_context('spawn')
        self.input_queue = self._context.Queue(maxsize=self._INPUT_QUEUE_MAX)
        self.output_queue = self._context.Queue(maxsize=self._OUTPUT_QUEUE_MAX)
        self.progress_queue = self._context.Queue(
            maxsize=self._PROGRESS_QUEUE_MAX
        )
        self.process = None
        self.logger = logger if logger is not None else logging.getLogger('HfApiWorker')
        self._death_reported = False

        # Task state management
        self.is_processing = False
        self.current_task = None
        self.start_time = None

        self.job_id = ''
        self.current_progress = {}

    def start(self):
        if self.process and self.process.is_alive():
            self.logger.warning('HF API worker process is already running.')
            return False

        try:
            self.logger.info('Starting HF API worker process...')

            self.process = self._context.Process(
                target=self._worker_process_loop,
                args=(
                    self.input_queue,
                    self.output_queue,
                    self.progress_queue
                )
            )

            self.process.start()
            self._death_reported = False
            self.logger.info(f'HF API worker process started with PID: {self.process.pid}')
            return True

        except Exception as e:
            self.logger.error(f'Failed to start HF API worker: {str(e)}')
            return False

    def stop(self, timeout=3.0):
        if not self.is_alive():
            self.logger.info('HF API worker process is not running or already stopped.')
            return

        try:
            self.logger.info('Sending shutdown signal to HF API worker...')
            # Send graceful shutdown signal first
            try:
                self.input_queue.put_nowait(None)
            except Exception:
                # If queue is full/unavailable, proceed to force terminate
                pass

            # Give a very short grace period, then force terminate if still alive
            grace_timeout = min(max(timeout, 0.0), 1.0)
            if grace_timeout > 0:
                self.process.join(grace_timeout)

            if self.process.is_alive():
                self.logger.warning(
                    'HF API worker did not terminate gracefully. Forcing termination now.')
                self.process.kill()
                # Ensure the process is reaped promptly
                self.process.join(1.0)
        except Exception as e:
            self.logger.error(f'Error stopping HF API worker process: {e}')
        finally:
            self.process = None
            # Reset state
            self.is_processing = False
            self.current_task = None
            self.start_time = None

    def is_alive(self):
        return self.process and self.process.is_alive()

    def send_request(self, request_data):
        if not self.is_alive():
            self.logger.error('Cannot send request, HF API worker process is not running.')
            return False
        try:
            request_id = uuid4().hex
            self.input_queue.put_nowait(dict(request_data, request_id=request_id))
        except queue.Full:
            # By design only one request is in flight; reaching the cap
            # means a stuck consumer or a bug — refuse loudly rather
            # than block the service callback.
            self.logger.error(
                f'HF API input_queue is full (cap={self._INPUT_QUEUE_MAX}); request dropped.'
            )
            return False
        self.job_id = request_id
        self.current_progress = {}
        self.is_processing = True
        self.current_task = request_data
        self.start_time = time.time()
        return True

    def get_result(self, block=False, timeout=0.1):
        try:
            return self.output_queue.get(block=block, timeout=timeout)
        except queue.Empty:
            return None

    def check_task_status(self) -> dict:
        """Check the current task status and return appropriate message."""
        task = self.current_task or {}
        mode = task.get('mode')
        result = {
            'job_id': self.job_id if task else '',
            'operation': mode or '',
            'status': 'Idle',
            'repo_type': task.get('repo_type', ''),
            'repo_id': task.get('repo_id', ''),
            'local_path': task.get('local_dir', ''),
            'message': '',
            'progress': {
                'current': 0,
                'total': 0,
                'percentage': 0.0,
            }
        }

        if not self.is_alive():
            if not self._death_reported:
                self._death_reported = True
                exitcode = getattr(self.process, 'exitcode', None)
                self.logger.error(
                    f'HF API worker process died: exitcode={exitcode} '
                    f'operation={result["operation"]} repo={result["repo_id"]} '
                    f'job_id={result["job_id"]}')
            result['status'] = 'Failed'
            result['message'] = 'HF API worker process died'
            return result

        if not self.is_processing:
            result['status'] = 'Idle'
            return result

        try:
            # Check for transfer progress
            if mode == 'download' or mode == 'upload':
                # Check for progress updates from worker process
                self.current_progress = self.get_progress_from_progress_queue()
                result['progress'].update(self.current_progress)

            # Check for task result
            task_result = self.get_result(block=False, timeout=0.1)
            # Nonfatal setup and metadata warnings precede the terminal result.
            while task_result and task_result[0] == 'warning':
                self.logger.warning(
                    f'HF {mode} {task_result[1]} | repo={result["repo_id"]} job_id={self.job_id}')
                task_result = self.get_result(block=False, timeout=0.1)
            if task_result:
                status, message = task_result
                context = f'repo={result["repo_id"]} job_id={self.job_id}'
                if status == 'success':
                    log_message = f'✅ HF API task completed successfully:\n{message}'
                    self.logger.info(f'HF {mode} completed | {context}')
                    self.is_processing = False
                    self.current_task = None

                    if mode in ('download', 'upload') and 'total_bytes' in result['progress']:
                        result['progress'].update(
                            percentage=100.0, transferred_bytes=result['progress']['total_bytes'],
                            bytes_per_second=0.0, eta_seconds=0)
                    result['status'] = 'Success'
                    result['message'] = log_message
                    return result
                elif status == 'error':
                    log_message = f'❌ HF API task failed:\n{message}'
                    self.logger.error(f'HF {mode} failed: {message} | {context}')
                    self.is_processing = False
                    self.current_task = None

                    result['status'] = 'Failed'
                    result['message'] = log_message
                    return result

            # Still processing - return appropriate status message
            if mode:
                if mode == 'upload':
                    result['status'] = 'Uploading'
                    return result
                elif mode == 'download':
                    result['status'] = 'Downloading'
                    result['message'] = self.current_progress.get('message', '')
                    return result
                elif mode == 'delete':
                    result['status'] = 'Deleting'
                    return result
                elif mode in ['get_dataset_list', 'get_model_list']:
                    result['status'] = 'Fetching'
                    return result
                else:
                    result['operation'] = 'Unknown'
                    result['status'] = 'Processing'
                    return result

            result['status'] = 'Processing'
            return result

        except Exception as e:
            log_message = f'Error checking HF API task status: {str(e)}'
            self.logger.error(log_message)
            result['operation'] = mode if mode else 'Unknown'
            result['status'] = 'Failed'
            result['message'] = log_message
            return result

    def is_busy(self):
        """Check if the worker is currently processing a task."""
        return self.is_processing

    def get_progress_from_progress_queue(self):
        """Get the latest progress information from worker process and clear queue."""
        latest_progress = None
        try:
            for _ in range(self._PROGRESS_DRAIN_BATCH):
                try:
                    request_id, progress = self.progress_queue.get_nowait()
                    if request_id == self.job_id:
                        latest_progress = progress
                except queue.Empty:
                    break
        except Exception as e:
            self.logger.error(f'Error updating progress from worker: {e}')

        # Return the latest progress or current progress if no new data
        return latest_progress if latest_progress else self.current_progress

    @staticmethod
    def _worker_process_loop(input_queue, output_queue, progress_queue):
        def report_warning(stage, exc):
            output_queue.put(('warning', f'{stage} failed: {_failure_detail(exc)}'))

        # This is a dedicated child, never the ROS node. The SDK, native helpers
        # and CLI can print HTTP bodies or signed URLs to either inherited fd.
        # The parent reports typed failures and consumes the separate progress queue.
        with open(os.devnull, 'wb') as sink:
            os.dup2(sink.fileno(), 1)
            os.dup2(sink.fileno(), 2)
        try:
            while True:
                try:
                    # Check for new requests
                    try:
                        data = input_queue.get(timeout=1.0)

                        if data is None:  # Shutdown signal
                            break

                        DataManager.set_progress_queue(
                            _TaskProgressQueue(progress_queue, data['request_id']))
                        mode = data.get('mode')
                        repo_id = data.get('repo_id')
                        repo_type = data.get('repo_type')
                        local_dir = data.get('local_dir')
                        author = data.get('author')
                        endpoint = data.get('endpoint')
                        token = data.get('token')

                        # Process the request based on mode
                        if mode == 'upload':
                            result = DataManager.upload_huggingface_repo(
                                repo_id=repo_id,
                                repo_type=repo_type,
                                local_dir=local_dir,
                                endpoint=endpoint,
                                token=token,
                                raise_on_error=True,
                                on_warning=report_warning,
                            )
                            if result:
                                message = f'Uploaded Hugging Face repo: {repo_id}'
                                output_queue.put(('success', message))
                            else:
                                message = (f'Failed to upload Hugging Face repo'
                                           f'\n{repo_id}, '
                                           f'\nPlease check the repo ID and try again.')
                                output_queue.put(('error', message))

                        elif mode == 'download':
                            result = DataManager.download_huggingface_repo(
                                repo_id=repo_id,
                                repo_type=repo_type,
                                local_dir=local_dir,
                                endpoint=endpoint,
                                token=token,
                                raise_on_error=True,
                                on_warning=report_warning,
                            )
                            if result:
                                message = f'Downloaded Hugging Face repo: {repo_id}'
                                output_queue.put(('success', message))
                            else:
                                message = (f'Failed to download Hugging Face repo:'
                                           f'\n{repo_id}, '
                                           f'\nPlease check the repo ID and try again.')
                                output_queue.put(('error', message))

                        elif mode == 'delete':
                            DataManager.delete_huggingface_repo(
                                repo_id=repo_id,
                                repo_type=repo_type,
                                endpoint=endpoint,
                                token=token,
                                raise_on_error=True,
                            )
                            message = f'Deleted Hugging Face repo: {repo_id}'
                            output_queue.put(('success', message))

                        elif mode == 'get_dataset_list':
                            DataManager.get_huggingface_repo_list(
                                author=author,
                                data_type='dataset',
                                endpoint=endpoint,
                                token=token,
                            )
                            message = f'Got dataset list for author: {author}'
                            output_queue.put(('success', message))

                        elif mode == 'get_model_list':
                            DataManager.get_huggingface_repo_list(
                                author=author,
                                data_type='model',
                                endpoint=endpoint,
                                token=token,
                            )
                            message = f'Got model list for author: {author}'
                            output_queue.put(('success', message))

                        else:
                            error_msg = f'Unknown mode: {mode}'
                            output_queue.put(('error', error_msg))

                    except queue.Empty:
                        continue

                except Exception as e:
                    error_msg = f'HF API operation error: {_failure_detail(e)}'
                    output_queue.put(('error', error_msg))

        except Exception as e:
            error_msg = f'HF API worker initialization error: {_failure_detail(e)}'
            output_queue.put(('error', error_msg))
