"""Recording endpoints must agree across Python, ROS remappings and the UI."""

import ast
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from shared.recording_contract import MANUAL_RECORDING, INFERENCE_RECORDING

ROOT = Path(__file__).resolve().parents[2]


def test_recording_endpoints_are_disjoint():
    manual = set(vars(MANUAL_RECORDING).values())
    inferred = set(vars(INFERENCE_RECORDING).values())
    assert len(manual) == len(inferred) == 6
    assert manual.isdisjoint(inferred)


def test_ui_recording_topic_contract():
    node = shutil.which('node')
    if node is None:
        pytest.skip('Node is required to load the UI ES module')
    path = ROOT / 'orchestrator/ui/src/constants/recordingTopics.js'
    script = '''
import { readFileSync } from 'node:fs';
const code = readFileSync(process.argv[1], 'utf8');
const mod = await import('data:text/javascript,' + encodeURIComponent(code));
process.stdout.write(JSON.stringify(mod.RECORDING_TOPICS));
'''
    topics = json.loads(subprocess.check_output(
        [node, '--input-type=module', '-e', script, str(path)], text=True))
    assert topics == dict(manualStatus=MANUAL_RECORDING.status,
                          inferenceStatus=INFERENCE_RECORDING.status,
                          manualOperations=MANUAL_RECORDING.operations,
                          manualActionEvent=MANUAL_RECORDING.action_event)


def test_launch_remaps_both_bag_endpoints_using_contract():
    tree = ast.parse((ROOT / 'orchestrator/launch/orchestrator_bringup.launch.py').read_text())
    node = next(item.value for item in ast.walk(tree) if isinstance(item, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == 'inference_rosbag_recorder_node'
                        for target in item.targets))
    mappings = next(kw.value for kw in node.keywords if kw.arg == 'remappings')
    assert [[ast.unparse(value) for value in entry.elts] for entry in mappings.elts] == [
        ['MANUAL_RECORDING.bag_service', 'INFERENCE_RECORDING.bag_service'],
        ['MANUAL_RECORDING.bag_monitor', 'INFERENCE_RECORDING.bag_monitor'],
    ]
