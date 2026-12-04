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

# cyclo_intelligence custom message/service definitions
# Separated from zenoh_ros2_sdk to keep it a generic ROS2 library
#
# These definitions are embedded as strings for use with zenoh_ros2_sdk's
# request_definition/response_definition/msg_definition parameters.

# robotis_interfaces/msg/ControlModeStatus (AIWorker controller wire schema).
CONTROL_MODE_STATUS_DEF = """
uint8 STATE_HOLDING=1
uint8 STATE_LOADING=2
uint8 STATE_ACTIVATING=3
uint8 STATE_ACTIVE=4
uint8 STATE_ERROR=5
uint8 PRESET_UNUSED=0
uint8 PRESET_WAITING=1
uint8 PRESET_MOVING=2
uint8 PRESET_HOLDING=3
uint8 PRESET_ERROR=4
uint8 INITIAL_POSE_UNUSED=0
uint8 INITIAL_POSE_WAITING=1
uint8 INITIAL_POSE_MOVING=2
uint8 INITIAL_POSE_HOLDING=3
uint8 INITIAL_POSE_ERROR=4
string ARMS_NONE=none
string ARMS_LEFT=left
string ARMS_RIGHT=right
string ARMS_BOTH=both
uint64 transition_id
uint16 requested_control_mode
uint16 active_control_mode
string requested_arms
string active_arms
uint16 left_preset_id
uint16 right_preset_id
uint8 left_preset_state
uint8 right_preset_state
string initial_pose_available_arms
uint8 left_initial_pose_state
uint8 right_initial_pose_state
uint8 state
string message
"""
# This avoids dependency on interfaces ROS2 package.
#
# IMPORTANT: These MUST match the .srv/.msg files in interfaces/
# exactly (field names, types, order) for CDR serialization and type hash
# compatibility with orchestrator (which uses native ROS2 + rmw_zenoh).

# ============================================================
# Service Definitions (srv)
# ============================================================

# --- TrainModel (interfaces/srv/TrainModel.srv) ---
TRAIN_MODEL_REQUEST_DEF = """\
string policy_type
string dataset_path
string output_dir
int32 steps
int32 batch_size
float32 learning_rate
int32 eval_freq
int32 log_freq
int32 save_freq
string wandb_project
bool push_to_hub
"""

TRAIN_MODEL_RESPONSE_DEF = """\
bool success
string message
string job_id
"""

# --- InferenceCommand (interfaces/srv/InferenceCommand.srv) ---
# Unified policy-session service hosted by the central Policy Runtime. Command enum
# values must match interfaces/srv/InferenceCommand.srv.
INFERENCE_COMMAND_REQUEST_DEF = """\
uint8 command
string model_path
string embodiment_tag
string robot_type
string task_instruction
bool publish_to_robot
string action_request_mode
string acceleration_mode
string acceleration_engine_path
uint16 control_hz
uint16 inference_hz
float64 chunk_align_window_s
int32 action_steps -1
bool initial_pose_sync
float64 initial_pose_sync_duration_s
string policy_id
string policy_parameters_json
bool orchestrated_handoff
string handoff_token
"""

INFERENCE_COMMAND_RESPONSE_DEF = """\
bool success
string message
string[] action_keys
string runtime_state
string loaded_model_path
string loaded_policy_id
string loaded_policy_parameters_json
bool publish_to_robot
string loaded_action_request_mode
string loaded_acceleration_mode
string loaded_acceleration_engine_path
uint16 loaded_control_hz
uint16 loaded_inference_hz
float64 loaded_chunk_align_window_s
int32 loaded_action_steps
int32 observed_chunk_size
bool loaded_initial_pose_sync
float64 loaded_initial_pose_sync_duration_s
string runtime_error
bool orchestrated_handoff
string handoff_token
bool handoff_ready
"""

# --- RobotPoseCommand (interfaces/srv/RobotPoseCommand.srv) ---
ROBOT_POSE_COMMAND_REQUEST_DEF = """\
uint8 command
string robot_type
float64 duration_s
"""

ROBOT_POSE_COMMAND_RESPONSE_DEF = """\
bool success
string message
string robot_type
string device_id
bool connected
bool saved
bool returning
float64 duration_s
string error
string[] joint_names
float64[] positions
string[] units
"""

# --- StopTraining (interfaces/srv/StopTraining.srv) ---
# Request has no fields (empty request). Comment-only string keeps
# register_message_type from trying auto-load (interfaces
# is not in the message registry).
STOP_TRAINING_REQUEST_DEF = "# empty"

STOP_TRAINING_RESPONSE_DEF = """\
bool success
string message
"""

# --- TrainingStatus (interfaces/srv/TrainingStatus.srv) ---
# Request has no fields (empty request)
TRAINING_STATUS_REQUEST_DEF = "# empty"

TRAINING_STATUS_RESPONSE_DEF = """\
string state
int32 step
int32 total_steps
float32 loss
float32 learning_rate
float32 gradient_norm
float32 elapsed_seconds
float32 eta_seconds
string job_id
string message
"""

# ============================================================
# Message Definitions (msg)
# ============================================================

# --- TrainingProgress (interfaces/msg/TrainingProgress.msg) ---
TRAINING_PROGRESS_DEF = """\
int32 step
int32 total_steps
float64 epoch
float64 loss
float64 learning_rate
float64 gradient_norm
float64 samples_per_second
float64 elapsed_seconds
float64 eta_seconds
string state
"""

ACTION_OUTPUT_DEF = """\
float64[] joint_positions
float64 gripper
float64 timestamp
"""

# --- ActionChunk (interfaces/msg/ActionChunk.msg) ---
# Legacy/optional chunk-shaped payload. The current Main <-> Engine path uses
# interfaces/srv/EngineCommand.action_list.
ACTION_CHUNK_DEF = """\
uint64 seq_id
int32 chunk_size
int32 action_dim
float64[] data
"""
