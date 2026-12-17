"""The real entrypoint must handle signals even inside a threading wait."""

import ast
import faulthandler
import importlib.util
from pathlib import Path
import os
import signal
import subprocess
import sys
import threading
from types import ModuleType, SimpleNamespace

import pytest


def _signal_during_wait(signum, inject_errors=False):
    calls = []
    logged = []
    repeated_failure = threading.Event()
    spin_errors = []
    delivered = False
    main_thread = threading.current_thread()
    original_handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}

    class InterruptedEvent(threading.Event):
        def wait(self, timeout=None):
            nonlocal delivered
            if threading.current_thread() is main_thread and not delivered:
                delivered = True
                # Event.wait holds this non-reentrant lock before releasing it
                # in Condition.wait. Deliver an actual signal at that boundary.
                with self._cond:
                    os.kill(os.getpid(), signum)
            return super().wait(timeout)

    class ExternalShutdownException(Exception):
        pass

    def stop_recording():
        assert 'context' not in calls and 'executor' not in calls
        calls.append('recording')
        if inject_errors:
            assert repeated_failure.wait(1)
            raise RuntimeError('manual STOP failed')

    def spin_once(timeout_sec):
        if inject_errors:
            error = ValueError('spin failed')
            spin_errors.append(error)
            if len(spin_errors) > 1:
                repeated_failure.set()
            raise error
        threading.Event().wait(0.01)

    def stop_transcoder(**kwargs):
        calls.append('transcoder')
        if inject_errors:
            raise RuntimeError('transcoder unavailable')

    node = SimpleNamespace(
        _recording=SimpleNamespace(shutdown=stop_recording),
        _inference_recording=SimpleNamespace(shutdown=lambda: calls.append('inference_recording')),
        _transcoder=SimpleNamespace(shutdown=stop_transcoder),
        get_logger=lambda: SimpleNamespace(error=logged.append),
        _hub=SimpleNamespace(shutdown=lambda: calls.append('hub')),
        _conversion=SimpleNamespace(shutdown=lambda: calls.append('conversion')),
        destroy_node=lambda: calls.append('node'),
    )
    executor = SimpleNamespace(
        add_node=lambda node: None,
        spin_once=spin_once,
        shutdown=lambda: calls.append('executor'),
    )
    executors = ModuleType('rclpy.executors')
    executors.MultiThreadedExecutor = lambda **kwargs: executor
    executors.ExternalShutdownException = ExternalShutdownException
    sys.modules['rclpy.executors'] = executors
    path = Path(__file__).resolve().parents[2] / 'cyclo_data/cyclo_data_node.py'
    if not path.is_file():
        spec = importlib.util.find_spec('cyclo_data.cyclo_data_node')
        assert spec is not None and spec.origin is not None, 'cyclo_data node source not found'
        path = Path(spec.origin)
    tree = ast.parse(path.read_text())
    body = [item for item in tree.body if (
        isinstance(item, ast.FunctionDef) and item.name == 'main'
    ) or (
        isinstance(item, ast.ImportFrom) and item.module == 'rclpy.executors'
    )]
    namespace = {
        'rclpy': SimpleNamespace(init=lambda **kwargs: None, ok=lambda: 'context' not in calls,
                                 try_shutdown=lambda: calls.append('context')),
        'CycloDataNode': lambda: node,
        'signal': signal,
        'threading': SimpleNamespace(Event=InterruptedEvent, Thread=threading.Thread),
        'SignalHandlerOptions': SimpleNamespace(NO=0),
    }
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), 'exec'), namespace)
    if inject_errors:
        with pytest.raises(ValueError) as exc:
            namespace['main']()
        assert exc.value is spin_errors[0]
        assert logged == [
            "Executor callback or spin failed: ValueError('spin failed')",
            "Shutdown failed for manual recording: RuntimeError('manual STOP failed')",
            "Shutdown failed for transcoder: RuntimeError('transcoder unavailable')",
        ]
    else:
        namespace['main']()
        assert not logged
    assert delivered
    assert calls == ['recording', 'inference_recording', 'hub', 'conversion',
                     'transcoder', 'executor', 'node', 'context']
    assert {sig: signal.getsignal(sig) for sig in original_handlers} == original_handlers


@pytest.mark.parametrize('signum', [signal.SIGINT, signal.SIGTERM])
@pytest.mark.parametrize('inject_errors', [False, True])
def test_signal_during_wait_does_not_deadlock_teardown(signum, inject_errors):
    try:
        result = subprocess.run(
            [sys.executable, __file__, str(signum), str(int(inject_errors))],
            capture_output=True, text=True, timeout=3)
    except subprocess.TimeoutExpired as exc:
        pytest.fail(f'Signal handler blocked teardown:\n{exc.stderr}')
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize('launch_file', [
    'cyclo_data/launch/main.launch.py',
    'orchestrator/launch/cyclo_intelligence_bringup.launch.py',
])
def test_data_launch_allows_both_recorder_stop_waits(launch_file):
    root = Path(__file__).resolve().parents[3]
    tree = ast.parse((root / launch_file).read_text())
    nodes = [item for item in ast.walk(tree) if isinstance(item, ast.Call)
             and isinstance(item.func, ast.Name) and item.func.id == 'Node']
    data_nodes = [item for item in nodes if any(
        kw.arg == 'package' and isinstance(kw.value, ast.Constant) and kw.value.value == 'cyclo_data'
        for kw in item.keywords)]
    assert len(data_nodes) == 1
    grace = next(kw.value.value for kw in data_nodes[0].keywords if kw.arg == 'sigterm_timeout')
    assert float(grace) >= 2 * 3 + 2


if __name__ == '__main__':
    faulthandler.dump_traceback_later(1)
    _signal_during_wait(int(sys.argv[1]), bool(int(sys.argv[2])))
    faulthandler.cancel_dump_traceback_later()
