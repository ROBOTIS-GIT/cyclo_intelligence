#!/usr/bin/env python3

from __future__ import annotations

import sys
import threading
import time
import unittest
from pathlib import Path


RUNTIME_ROOT = Path(__file__).resolve().parents[1]
if str(RUNTIME_ROOT) not in sys.path:
    sys.path.insert(0, str(RUNTIME_ROOT))

from engine_process.protocol import EngineCommandResponse  # noqa: E402
from main_runtime.inference_requester import InferenceRequester  # noqa: E402


class FakeEngineClient:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def call(self, request, timeout_s: float):
        self.calls.append((request, timeout_s))
        response = self._responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response


class InferenceRequesterTests(unittest.TestCase):
    def test_only_describe_propagates_transport_timeout(self):
        requester = InferenceRequester(FakeEngineClient([TimeoutError()] * 3))
        with self.assertRaisesRegex(TimeoutError, "Worker DESCRIBE seq=1: no usable reply"):
            requester.describe()
        action = requester.get_action("task")
        self.assertFalse(action.success)
        self.assertIn("timed out", action.message)
        load = requester.load_policy(object())
        self.assertFalse(load.success)
        self.assertIn("Worker LOAD seq=3: no usable reply", load.message)

    def test_only_a_matching_negative_load_reply_is_a_worker_rejection(self):
        requester = InferenceRequester(FakeEngineClient([
            EngineCommandResponse(success=False, seq_id=1, message="missing weights"),
            EngineCommandResponse(success=False, seq_id=2),
            ConnectionError("connection closed"),
            EngineCommandResponse(success=False, seq_id=1, message="obsolete reason"),
        ]))
        for expected in ("Worker LOAD rejected: missing weights",
                         "Worker LOAD rejected: no reason provided",
                         "Worker LOAD transport error: connection closed",
                         "stale engine response discarded: expected seq=4, got seq=1"):
            response = requester.load_policy(object())
            self.assertFalse(response.success)
            self.assertEqual(response.message, expected)

    def test_get_action_default_timeout_is_five_seconds(self) -> None:
        client = FakeEngineClient(
            [EngineCommandResponse(success=True, seq_id=1)]
        )
        requester = InferenceRequester(client)

        requester.get_action("initial or regular inference")

        self.assertEqual(client.calls[0][1], 5.0)

    def test_load_policy_default_timeout_is_long_enough_for_model_load(self) -> None:
        client = FakeEngineClient(
            [EngineCommandResponse(success=True, seq_id=1)]
        )
        requester = InferenceRequester(client)

        requester.load_policy(type("Req", (), {
            "model_path": "/models/policy",
            "acceleration_mode": "tensorrt_dit",
            "acceleration_engine_path": "/models/policy/dit_model_bf16.trt",
            "policy_id": "sample:base",
            "policy_parameters_json": '{"gain":0.5}',
        })())

        self.assertEqual(client.calls[0][1], 7200.0)
        self.assertEqual(client.calls[0][0].acceleration_mode, "tensorrt_dit")
        self.assertEqual(
            client.calls[0][0].acceleration_engine_path,
            "/models/policy/dit_model_bf16.trt",
        )
        self.assertEqual(client.calls[0][0].policy_id, "sample:base")
        self.assertEqual(
            client.calls[0][0].policy_parameters_json,
            '{"gain":0.5}',
        )

    def test_get_action_uses_monotonic_seq_id(self) -> None:
        client = FakeEngineClient(
            [
                EngineCommandResponse(
                    success=True,
                    seq_id=1,
                    action_list=[1.0, 2.0, 3.0, 4.0],
                    chunk_size=2,
                    action_dim=2,
                )
            ]
        )
        requester = InferenceRequester(client, get_action_timeout_s=2.5)

        response = requester.get_action("open drawer")

        self.assertTrue(response.success)
        self.assertEqual(response.seq_id, 1)
        request, timeout_s = client.calls[0]
        self.assertEqual(request.seq_id, 1)
        self.assertEqual(request.task_instruction, "open drawer")
        self.assertEqual(timeout_s, 2.5)
        self.assertFalse(requester.has_pending_get_action())

    def test_timeout_clears_in_flight_and_next_request_advances_seq(self) -> None:
        client = FakeEngineClient(
            [
                TimeoutError("slow model"),
                EngineCommandResponse(success=True, seq_id=2),
            ]
        )
        requester = InferenceRequester(client, get_action_timeout_s=1.0)

        first = requester.get_action("pick")
        second = requester.get_action("place")

        self.assertFalse(first.success)
        self.assertIn("timed out", first.message)
        self.assertTrue(second.success)
        self.assertEqual([call[0].seq_id for call in client.calls], [1, 2])
        self.assertFalse(requester.has_pending_get_action())

    def test_stale_response_is_discarded_by_seq_id(self) -> None:
        client = FakeEngineClient(
            [
                EngineCommandResponse(
                    success=True,
                    seq_id=7,
                    action_list=[1.0],
                    chunk_size=1,
                    action_dim=1,
                )
            ]
        )
        requester = InferenceRequester(client, get_action_timeout_s=5.0)

        response = requester.get_action("current request")

        self.assertFalse(response.success)
        self.assertIn("stale", response.message)
        self.assertEqual(response.action_list, [])
        self.assertFalse(requester.has_pending_get_action())

    def test_unload_waits_for_in_flight_get_action_on_shared_client(self) -> None:
        entered = []
        action_started = threading.Event()
        release_action = threading.Event()

        class BlockingClient:
            def call(self, request, timeout_s):
                entered.append(request.command)
                if len(entered) == 1:
                    action_started.set()
                    release_action.wait(timeout=1.0)
                return EngineCommandResponse(success=True, seq_id=request.seq_id)

        requester = InferenceRequester(BlockingClient())
        action_thread = threading.Thread(target=requester.get_action, args=("pick",))
        unload_thread = threading.Thread(target=requester.unload_policy)

        action_thread.start()
        self.assertTrue(action_started.wait(timeout=0.5))
        unload_thread.start()
        time.sleep(0.02)
        self.assertEqual(len(entered), 1)

        release_action.set()
        action_thread.join(timeout=1.0)
        unload_thread.join(timeout=1.0)
        self.assertEqual(len(entered), 2)


if __name__ == "__main__":
    unittest.main()
