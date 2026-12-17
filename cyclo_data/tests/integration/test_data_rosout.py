"""Opt-in ROS service/worker integration; only a loopback Hub is contacted."""

from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, HTTPServer
import os
import threading
import time

import pytest


@pytest.mark.skipif(os.getenv('CYCLO_DATA_ROSOUT_INTEGRATION') != '1',
                    reason='requires isolated ROS and the generated interfaces')
def test_conversion_and_upload_failures_reach_rosout(tmp_path):
    import rclpy
    from interfaces.msg import DataOperationStatus
    from interfaces.srv import GetConversionStatus, HfOperation, StartConversion
    from rcl_interfaces.msg import Log
    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.executors import SingleThreadedExecutor

    from cyclo_data.services.conversion_service import ConversionService
    from cyclo_data.services.hub_service import HubService

    assert os.environ.get('ROS_LOCALHOST_ONLY') == '1'
    token = 'hf_local_probe_only'
    body = 'private-test-response'
    auth_requested = threading.Event()

    class Deny(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == '/api/whoami-v2' and self.headers.get('Authorization') == f'Bearer {token}':
                auth_requested.set()
            self.send_response(401)
            self.end_headers()
            self.wfile.write(body.encode())

        def log_message(self, *_):
            pass

    with ExitStack() as cleanup:
        rclpy.init()
        cleanup.callback(rclpy.shutdown)
        node = rclpy.create_node('data_rosout_test')
        cleanup.callback(node.destroy_node)
        observer = rclpy.create_node('log_reader')
        cleanup.callback(observer.destroy_node)
        node.io_callback_group = ReentrantCallbackGroup()
        messages = []
        observer.create_subscription(Log, '/rosout', messages.append, 100)
        pub = node.create_publisher(DataOperationStatus, '/data/status', 10)
        conversion = ConversionService(node, pub)
        cleanup.callback(conversion.shutdown)
        hub = HubService(node, pub)
        cleanup.callback(hub.shutdown)
        executor = SingleThreadedExecutor()
        executor.add_node(node)
        executor.add_node(observer)
        cleanup.callback(executor.shutdown)

        def call(kind, name, **fields):
            client = observer.create_client(kind, name)
            try:
                assert client.wait_for_service(timeout_sec=5), name
                future = client.call_async(kind.Request(**fields))
                executor.spin_until_future_complete(future, timeout_sec=10)
                assert future.done(), name
                response = future.result()
                assert response.success, response.message
                return response
            finally:
                observer.destroy_client(client)

        server = cleanup.enter_context(HTTPServer(('127.0.0.1', 0), Deny))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        cleanup.callback(thread.join, 5)
        cleanup.callback(server.shutdown)
        episode = tmp_path / 'dataset' / '0'
        episode.mkdir(parents=True)
        (episode / '0_0.mcap').touch()  # Discovery needs metadata.yaml beside it.
        job = call(StartConversion, conversion.START_SERVICE_NAME,
                   dataset_path=str(episode.parent), robot_type='omy_f3m')
        transfer = call(HfOperation, hub.SERVICE_NAME, operation=HfOperation.Request.UPLOAD,
                        repo_id='audit/example', local_dir=str(tmp_path), repo_type=HfOperation.Request.DATASET,
                        token=token, endpoint=f'http://127.0.0.1:{server.server_port}')

        def errors():
            return [m.msg for m in messages if m.name == node.get_name() and m.level >= Log.ERROR]

        deadline = time.monotonic() + 15
        while len(errors()) < 2 and time.monotonic() < deadline:
            executor.spin_once(timeout_sec=.1)
        assert auth_requested.is_set()
        for _ in range(3):
            call(GetConversionStatus, conversion.STATUS_SERVICE_NAME, job_id=job.job_id)
        # Allow several real 2 Hz timer polls and delivery of any duplicate errors.
        end = time.monotonic() + 1.6
        while time.monotonic() < end:
            executor.spin_once(timeout_sec=.1)
        failures = errors()
        assert len(failures) == 2, failures
        assert any(job.job_id in msg and 'Stage 1/' in msg and str(episode / 'metadata.yaml') in msg
                   for msg in failures), failures
        assert transfer.job_id
        assert any('HF upload queued' in m.msg and transfer.job_id in m.msg for m in messages)
        assert any('HF upload failed:' in msg and 'HTTP 401' in msg and 'repo=audit/example' in msg
                   and transfer.job_id in msg for msg in failures), failures
        assert not any(token in m.msg or body in m.msg for m in messages)
