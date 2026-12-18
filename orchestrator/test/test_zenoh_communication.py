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
Unit tests for container service communication layer.

Tests the ROS2 service based communication with Docker containers.
"""

import os
import unittest
import sys
from unittest.mock import Mock, patch


class TestContainerServiceClient(unittest.TestCase):
    """Test ContainerServiceClient for container communication (inference + training)."""

    def test_lifecycle_log_pairs_calls_without_logging_polls_or_instruction(self):
        from orchestrator.internal.communication.container_service_client import (
            ContainerServiceClient, ServiceResponse,
        )

        node = Mock()
        client = ContainerServiceClient(node, service_prefix='/unit')
        logger = node.get_logger()
        client._call_service = Mock(return_value=ServiceResponse(
            True, 'ok', {'runtime_state': 'loaded'}, ''))
        client.inference_command(client.CMD_STATUS)
        logger.info.assert_not_called()
        client.inference_command(client.CMD_LOAD, model_path='/models/example',
                                 policy_id='test:policy', task_instruction='private instruction')
        request, reply = (call.args[0] for call in logger.info.call_args_list)
        self.assertIn('Inference LOAD requested | worker=/unit', request)
        self.assertIn('policy=test:policy model=/models/example', request)
        self.assertRegex(request, r' call_id=[0-9a-f]{32}$')
        self.assertEqual(request.split()[-1], reply.split()[-1])
        self.assertTrue(reply.startswith('Inference LOAD acknowledged | worker=/unit'))
        self.assertIn('state=loaded elapsed_ms=', reply)
        self.assertNotIn('private instruction', request + reply)
        client._call_service.return_value = ServiceResponse(False, 'timed out', {}, '')
        client.inference_command(client.CMD_START)
        self.assertIn('not confirmed: timed out', logger.warning.call_args.args[0])

    def test_node_logger_receives_config_warning_and_transport_error(self):
        from orchestrator.internal.communication.container_service_client import ContainerServiceClient

        node = Mock()
        with patch.dict(os.environ, {'INFERENCE_LOAD_TIMEOUT_SEC': 'invalid'}):
            client = ContainerServiceClient(node, service_prefix='/unit', inference_only=True)
        logger = node.get_logger()
        logger.warning.assert_called_once_with(
            "Invalid INFERENCE_LOAD_TIMEOUT_SEC='invalid'; using default 7200.0s")
        self.assertEqual(client.load_timeout_sec, 7200.0)
        self.assertTrue(client.connect())
        node.create_client.return_value.call_async.side_effect = RuntimeError('transport unavailable')
        result = client.inference_command(client.CMD_STATUS)
        self.assertFalse(result.success)
        self.assertEqual(result.message, 'Service call failed: transport unavailable')
        logger.error.assert_called_once_with(
            'Service call to /policy/inference_command failed: prefix=/unit: transport unavailable')

    def test_training_status_logs_transitions_but_delivers_every_update(self):
        from orchestrator.training.zenoh_training_manager import ZenohTrainingManager

        node = Mock()
        manager = ZenohTrainingManager(node, service_prefix='/unit')
        observer = Mock()
        manager.set_status_callback(observer)
        for status in ('training', 'error', 'error', 'training', 'idle', 'idle'):
            manager._on_status_update({'status': status, 'step': 10})
        self.assertEqual(observer.call_count, 6)
        logger = node.get_logger()
        logger.error.assert_called_once_with('Training failed: prefix=/unit step=10')
        logger.info.assert_called_once_with('Training completed: prefix=/unit step=10')

    def test_action_steps_wire_preserves_omission_and_zero(self):
        from orchestrator.internal.communication.container_service_client import ContainerServiceClient
        from interfaces.srv import InferenceCommand
        self.assertEqual(InferenceCommand.Request().action_steps, -1)
        client = ContainerServiceClient(node=None)
        client._call_service = Mock(return_value='ok')
        for steps in (None, 0, 10):
            client.inference_command(client.CMD_RESUME, action_steps=steps)
            request = client._call_service.call_args.args[1]
            self.assertEqual(request.action_steps, -1 if steps is None else steps)
        for invalid in (True, -1, 1.5, '2'):
            with self.assertRaises(ValueError):
                client.inference_command(client.CMD_START, action_steps=invalid)

    def test_status_reader_only_creates_one_client(self):
        from orchestrator.internal.communication.container_service_client import ContainerServiceClient
        node = Mock()
        client = ContainerServiceClient(node=node, inference_only=True)
        self.assertTrue(client.connect())
        self.assertTrue(client.connect())
        node.create_client.assert_called_once()
        self.assertEqual(node.create_client.call_args.args[1], '/policy/inference_command')
        client.disconnect()
        node.destroy_client.assert_called_once()

    def test_command_observer_excludes_status_and_balances_on_failure(self):
        from orchestrator.internal.communication.container_service_client import ContainerServiceClient
        observer = Mock()
        client = ContainerServiceClient(node=None, command_observer=observer)
        client._call_service = Mock(return_value='ok')
        client.inference_command(client.CMD_STATUS, timeout_sec=1.0)
        observer.assert_not_called()
        self.assertEqual(client._call_service.call_args.kwargs['availability_timeout_sec'], 1.0)
        client._call_service.side_effect = RuntimeError('failed')
        with self.assertRaises(RuntimeError):
            client.inference_command(client.CMD_PAUSE)
        self.assertEqual([call.args for call in observer.call_args_list], [(True,), (False,)])

    def test_01_import_ros2_interfaces(self):
        """Test that ROS2 interfaces can be imported."""
        try:
            from interfaces.msg import TrainingProgress
            from interfaces.srv import (
                InferenceCommand,
                TrainModel,
                StopTraining,
                TrainingStatus,
            )
            self.assertTrue(True)
            print("PASS: ROS2 interfaces imported successfully")
        except ImportError as e:
            self.fail(f"Failed to import ROS2 interfaces: {e}")

    def test_02_import_container_service_client(self):
        """Test that ContainerServiceClient can be imported."""
        try:
            from orchestrator.internal.communication.container_service_client import (
                ContainerServiceClient,
                ServiceResponse,
            )
            self.assertTrue(True)
            print("PASS: ContainerServiceClient imported successfully")
        except ImportError as e:
            self.fail(f"Failed to import ContainerServiceClient: {e}")

    def test_03_import_training_manager(self):
        """Test that ZenohTrainingManager can be imported."""
        try:
            from orchestrator.training.zenoh_training_manager import (
                ZenohTrainingManager,
            )
            self.assertTrue(True)
            print("PASS: ZenohTrainingManager imported successfully")
        except ImportError as e:
            self.fail(f"Failed to import ZenohTrainingManager: {e}")

    def test_04_inference_command_constants(self):
        """Test that ContainerServiceClient exposes InferenceCommand enum."""
        from orchestrator.internal.communication.container_service_client import (
            ContainerServiceClient,
        )
        # Values must match interfaces/srv/InferenceCommand.srv.
        self.assertEqual(ContainerServiceClient.CMD_LOAD, 0)
        self.assertEqual(ContainerServiceClient.CMD_START, 1)
        self.assertEqual(ContainerServiceClient.CMD_PAUSE, 2)
        self.assertEqual(ContainerServiceClient.CMD_RESUME, 3)
        self.assertEqual(ContainerServiceClient.CMD_STOP, 4)
        self.assertEqual(ContainerServiceClient.CMD_UNLOAD, 5)
        self.assertEqual(ContainerServiceClient.CMD_UPDATE_INSTRUCTION, 6)
        self.assertEqual(ContainerServiceClient.CMD_STATUS, 7)
        print("PASS: InferenceCommand constants match .srv")

    def test_05_create_client_default(self):
        """Test creating ContainerServiceClient with default parameters."""
        from orchestrator.internal.communication.container_service_client import (
            ContainerServiceClient,
        )

        client = ContainerServiceClient(node=None, service_prefix="/groot")
        self.assertIsNotNone(client)
        self.assertEqual(client.timeout_sec, 180.0)
        self.assertFalse(client._connected)
        print("PASS: ContainerServiceClient created with default parameters")

    def test_06_create_client_custom_params(self):
        """Test creating ContainerServiceClient with custom parameters."""
        from orchestrator.internal.communication.container_service_client import (
            ContainerServiceClient,
        )

        client = ContainerServiceClient(
            node=None,
            service_prefix="/lerobot",
            timeout_sec=10.0,
        )
        self.assertIsNotNone(client)
        self.assertEqual(client.timeout_sec, 10.0)
        print("PASS: ContainerServiceClient created with custom parameters")

    def test_07_connect_requires_node(self):
        """Test that connect() requires a ROS2 node."""
        from orchestrator.internal.communication.container_service_client import (
            ContainerServiceClient,
        )

        client = ContainerServiceClient(node=None, service_prefix="/groot")
        with self.assertLogs(ContainerServiceClient.__module__, level='ERROR') as captured:
            result = client.connect()
        self.assertEqual(captured.records[0].getMessage(), 'No ROS2 node provided')

        self.assertFalse(result)
        self.assertFalse(client._connected)
        print("PASS: connect() correctly requires ROS2 node")

    def test_08_service_names_with_prefix(self):
        """Test that service names use the configured prefix."""
        from orchestrator.internal.communication.container_service_client import (
            ContainerServiceClient,
        )

        groot_client = ContainerServiceClient(node=None, service_prefix="/groot")
        self.assertEqual(
            groot_client.service_inference_command, '/policy/inference_command'
        )
        self.assertEqual(groot_client.service_stop, '/groot/stop')
        self.assertEqual(groot_client.service_train, '/groot/train')
        self.assertEqual(groot_client.service_status, '/groot/status')

        lerobot_client = ContainerServiceClient(node=None, service_prefix="/lerobot")
        self.assertEqual(
            lerobot_client.service_inference_command, '/policy/inference_command'
        )
        self.assertEqual(lerobot_client.service_stop, '/lerobot/stop')
        self.assertEqual(lerobot_client.service_train, '/lerobot/train')
        self.assertEqual(lerobot_client.service_status, '/lerobot/status')

        print("PASS: Service names correctly use configured prefix")

    def test_09_topic_names_with_prefix(self):
        """Test that topic names use the configured prefix."""
        from orchestrator.internal.communication.container_service_client import (
            ContainerServiceClient,
        )

        client = ContainerServiceClient(node=None, service_prefix="/lerobot")
        self.assertEqual(client.topic_progress, '/lerobot/progress')

        client2 = ContainerServiceClient(node=None, service_prefix="/groot")
        self.assertEqual(client2.topic_progress, '/groot/progress')

        print("PASS: Topic names correctly use configured prefix")

    def test_10_inference_command_serializes_timing(self):
        """Test that LOAD-time action processing rates reach the ROS request."""
        from orchestrator.internal.communication.container_service_client import (
            ContainerServiceClient,
            ServiceResponse,
        )

        client = ContainerServiceClient(node=None, service_prefix="/lerobot")
        captured = {}
        expected = ServiceResponse(True, "ok", {}, "")

        def capture_call(_client, request, _name, **_kwargs):
            captured["request"] = request
            return expected

        client._call_service = capture_call
        result = client.inference_command(
            ContainerServiceClient.CMD_LOAD,
            model_path="/models/policy",
            robot_type="ffw",
            control_hz=80,
            inference_hz=20,
            chunk_align_window_s=0.25,
        )

        request = captured["request"]
        self.assertIs(result, expected)
        self.assertEqual(request.control_hz, 80)
        self.assertEqual(request.inference_hz, 20)
        self.assertEqual(request.chunk_align_window_s, 0.25)

    def test_11_inference_command_invalid_timing_uses_wire_defaults(self):
        """Test invalid client inputs become policy-side fallback sentinels."""
        from orchestrator.internal.communication.container_service_client import (
            ContainerServiceClient,
        )

        client = ContainerServiceClient(node=None, service_prefix="/lerobot")
        captured = {}

        def capture_call(_client, request, _name, **_kwargs):
            captured["request"] = request
            return None

        client._call_service = capture_call
        client.inference_command(
            ContainerServiceClient.CMD_LOAD,
            control_hz=-1,
            inference_hz=100000,
            chunk_align_window_s=float("nan"),
        )

        request = captured["request"]
        self.assertEqual(request.control_hz, 0)
        self.assertEqual(request.inference_hz, 0)
        self.assertEqual(request.chunk_align_window_s, 0.0)

    def test_12_initial_pose_sync_fields_are_sent_on_load(self):
        """Test LOAD forwards initial-pose synchronization settings."""
        from orchestrator.internal.communication.container_service_client import (
            ContainerServiceClient,
            ServiceResponse,
        )

        client = ContainerServiceClient(node=None, service_prefix="/lerobot")
        captured = {}

        def capture_call(_client, request, _service_name, **_kwargs):
            captured["request"] = request
            return ServiceResponse(True, "ok", {}, "")

        client._call_service = capture_call
        result = client.inference_command(
            ContainerServiceClient.CMD_LOAD,
            initial_pose_sync=True,
            initial_pose_sync_duration_s=7.5,
        )

        self.assertTrue(result.success)
        self.assertTrue(captured["request"].initial_pose_sync)
        self.assertEqual(
            captured["request"].initial_pose_sync_duration_s,
            7.5,
        )

    def test_13_start_and_resume_keep_ten_second_service_timeout(self):
        """Initial Pose Sync does not extend the external START timeout."""
        from orchestrator.internal.communication.container_service_client import (
            ContainerServiceClient,
            ServiceResponse,
        )

        client = ContainerServiceClient(node=None, service_prefix="/lerobot")
        captured_timeouts = []

        def capture_call(_client, _request, _service_name, **kwargs):
            captured_timeouts.append(kwargs["timeout_sec"])
            return ServiceResponse(True, "ok", {}, "")

        client._call_service = capture_call
        client.inference_command(ContainerServiceClient.CMD_START)
        client.inference_command(ContainerServiceClient.CMD_RESUME)

        self.assertEqual(captured_timeouts, [10.0, 10.0])

    def test_14_policy_selection_fields_reach_ros_request(self):
        from orchestrator.internal.communication.container_service_client import (
            ContainerServiceClient,
        )

        client = ContainerServiceClient(node=None, service_prefix="/lerobot")
        captured = {}

        def capture_call(_client, request, _service_name, **_kwargs):
            captured["request"] = request
            return None

        client._call_service = capture_call
        client.inference_command(
            ContainerServiceClient.CMD_LOAD,
            policy_id="lerobot:act",
            policy_parameters_json='{"gain":0.5}',
        )

        self.assertEqual(captured["request"].policy_id, "lerobot:act")
        self.assertEqual(
            captured["request"].policy_parameters_json,
            '{"gain":0.5}',
        )


class TestServiceResponse(unittest.TestCase):
    """Test ServiceResponse dataclass."""

    def test_create_response(self):
        """Test creating ServiceResponse."""
        from orchestrator.internal.communication.container_service_client import (
            ServiceResponse,
        )

        response = ServiceResponse(
            success=True,
            message="Test message",
            data={"key": "value"},
            request_id="test-123"
        )

        self.assertTrue(response.success)
        self.assertEqual(response.message, "Test message")
        self.assertEqual(response.data["key"], "value")
        self.assertEqual(response.request_id, "test-123")
        print("PASS: ServiceResponse created successfully")

    def test_from_service_response_none(self):
        """Test from_service_response with None."""
        from orchestrator.internal.communication.container_service_client import (
            ServiceResponse,
        )

        response = ServiceResponse.from_service_response(None, "test-id")

        self.assertFalse(response.success)
        self.assertIn("No response", response.message)
        self.assertEqual(response.request_id, "test-id")
        print("PASS: from_service_response handles None correctly")

    def test_extract_data_with_attributes(self):
        """Test _extract_data extracts various attributes."""
        from orchestrator.internal.communication.container_service_client import (
            ServiceResponse,
        )

        class MockResponse:
            success = True
            message = "OK"
            job_id = "job-123"
            state = "training"
            step = 100
            total_steps = 1000
            loss = 0.5
            learning_rate = 0.001
            policies = ["act", "diffusion"]
            checkpoints = ["ckpt1", "ckpt2"]
            models = ["model1"]
            runtime_state = "paused"
            loaded_model_path = "/models/act"
            loaded_policy_id = "lerobot:act"
            loaded_policy_parameters_json = '{"gain":0.5}'
            publish_to_robot = True
            loaded_action_request_mode = "sync"
            loaded_acceleration_mode = "pytorch"
            loaded_acceleration_engine_path = ""
            loaded_control_hz = 80
            observed_chunk_size = 15
            loaded_inference_hz = 20
            loaded_chunk_align_window_s = 0.25
            loaded_initial_pose_sync = True
            loaded_initial_pose_sync_duration_s = 7.0

        response = ServiceResponse.from_service_response(MockResponse())

        self.assertTrue(response.success)
        self.assertEqual(response.data['job_id'], "job-123")
        self.assertEqual(response.data['state'], "training")
        self.assertEqual(response.data['step'], 100)
        self.assertEqual(response.data['policies'], ["act", "diffusion"])
        self.assertEqual(response.data['runtime_state'], "paused")
        self.assertEqual(response.data['loaded_model_path'], "/models/act")
        self.assertEqual(response.data['loaded_policy_id'], "lerobot:act")
        self.assertTrue(response.data['publish_to_robot'])
        self.assertEqual(response.data['loaded_action_request_mode'], "sync")
        self.assertEqual(response.data['loaded_control_hz'], 80)
        self.assertEqual(response.data['observed_chunk_size'], 15)
        self.assertEqual(response.data['loaded_inference_hz'], 20)
        self.assertEqual(response.data['loaded_chunk_align_window_s'], 0.25)
        self.assertTrue(response.data['loaded_initial_pose_sync'])
        print("PASS: _extract_data extracts all attributes correctly")


def main():
    """Run tests."""
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Add tests in order
    suite.addTests(loader.loadTestsFromTestCase(TestServiceResponse))
    suite.addTests(loader.loadTestsFromTestCase(TestContainerServiceClient))

    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    # Return exit code
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    sys.exit(main())
