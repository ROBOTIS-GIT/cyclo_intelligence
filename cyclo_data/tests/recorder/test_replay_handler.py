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

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import sys

import pytest


_REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO_ROOT / "cyclo_data"))


class _Dummy:
    def __init__(self, *args, **kwargs):
        pass


with pytest.MonkeyPatch.context() as _imports:
    _imports.setitem(sys.modules, "geometry_msgs.msg", SimpleNamespace(Twist=_Dummy))
    _imports.setitem(sys.modules, "nav_msgs.msg", SimpleNamespace(Odometry=_Dummy))
    _imports.setitem(sys.modules, "sensor_msgs.msg", SimpleNamespace(JointState=_Dummy))
    _imports.setitem(sys.modules, "trajectory_msgs.msg", SimpleNamespace(JointTrajectory=_Dummy))
    _imports.setitem(sys.modules, "rclpy.serialization", SimpleNamespace(
        deserialize_message=lambda *args, **kwargs: None))
    _imports.setitem(sys.modules, "rosbag2_py", SimpleNamespace(
        SequentialReader=_Dummy, StorageOptions=_Dummy, ConverterOptions=_Dummy, StorageFilter=_Dummy))
    from cyclo_data.recorder.replay_handler import ReplayDataHandler  # noqa: E402


def test_missing_bag_replay_response_keeps_3d_viewer_fields(tmp_path):
    result = ReplayDataHandler().get_replay_data(str(tmp_path / "missing"))

    assert result["success"] is False
    assert result["urdf_path"] == ""
    assert result["end_effector_links"] == []


def test_robot_semantic_layout_resolves_replay_urdf_path(tmp_path, monkeypatch):
    config_dir = tmp_path / "robot_configs"
    urdf_dir = config_dir / "urdf"
    urdf_dir.mkdir(parents=True)
    (urdf_dir / "test_bot.urdf").write_text("<robot name='test_bot' />\n")
    (config_dir / "test_bot_config.yaml").write_text(
        """
orchestrator:
  ros__parameters:
    test_bot:
      urdf_path: urdf/test_bot.urdf
      visualization:
        end_effector_links:
          - tool0
      observation:
        state:
          arm:
            topic: /state
            joint_names: [joint_1, joint_2]
      action:
        arm:
          topic: /action
          joint_names: [joint_1, joint_2]
""".lstrip(),
        encoding="utf-8",
    )

    monkeypatch.setenv("ORCHESTRATOR_CONFIG_PATH", str(tmp_path / "unused"))
    monkeypatch.setenv("ROBOT_CLIENT_CONFIG_DIR", str(config_dir))

    layout = ReplayDataHandler()._load_robot_semantic_layout("test_bot")

    assert layout["urdf_path"] == str((urdf_dir / "test_bot.urdf").resolve())
    assert layout["end_effector_links"] == ["tool0"]
    assert layout["state"]["arm"]["topic"] == "/state"
    assert layout["action"]["arm"]["topic"] == "/action"
