# Cyclo Intelligence Interfaces - FEATURES

## Overview
ROS2 message and service definition package. Communication interface between orchestrator and UI.

---

## Messages (.msg)

### TaskInfo
**File**: `msg/TaskInfo.msg`

Recording task configuration information.

| Field | Type | Description |
|-------|------|-------------|
| `user_id` | string | HuggingFace user ID |
| `task_name` | string | Task name |
| `task_instruction` | string[] | Task instruction list |
| `subtask_instruction` | string[] | Subtask instruction list |
| `num_episodes` | uint16 | Total episode count |
| `warmup_time_s` | uint16 | Warmup time (seconds) |
| `episode_time_s` | uint16 | Episode time (seconds) |
| `reset_time_s` | uint16 | Reset time (seconds) |
| `fps` | uint8 | Recording FPS |
| `push_to_hub` | bool | Upload to HuggingFace |
| `private_mode` | bool | Private mode |
| `tags` | string[] | Dataset tags |
| `record_rosbag2` | bool | ROSbag2 recording |
| `use_optimized_save_mode` | bool | Optimized save mode |
| `initial_pose_sync` | bool | Slowly align a real robot to the first predicted pose before inference |
| `initial_pose_sync_duration_s` | float64 | Initial pose alignment duration in seconds |

---

### RecordingStatus
**File**: `msg/RecordingStatus.msg`

Record-side status (cyclo_data → UI direct on `/data/recording/status`).

| Constant | Value | Description |
|----------|-------|-------------|
| `READY` | 0 | Idle |
| `RECORDING` | 1 | Recording |
| `SAVING` | 2 | Saving (post-record encode) |
| `PAUSED` | 3 | Paused |

| Field | Type | Description |
|-------|------|-------------|
| `task_info` | TaskInfo | Task configuration |
| `robot_type` | string | Robot type |
| `record_phase` | uint8 | Current record-side phase |
| `proceed_time` | uint16 | Elapsed time (seconds) |
| `current_episode_number` | uint16 | Current episode number |
| `current_scenario_number` | uint16 | Current scenario number |
| `current_task_instruction` | string | Current task instruction |
| `current_subtask_index` | uint16 | Current subtask index |
| `subtask_count` | uint16 | Subtask count |
| `current_subtask_instruction` | string | Current subtask instruction |
| `subtask_instructions` | string[] | Subtask instruction list |
| `saved_subtask_indices` | uint16[] | Saved subtask indices in the current full episode |
| `recording_warnings` | string[] | Live record-side warnings such as camera timestamp skew |
| `camera_monitor_names` | string[] | Camera stream names monitored by the video recorder |
| `camera_monitor_topics` | string[] | Camera image topics monitored by the video recorder |
| `camera_monitor_rates_hz` | float32[] | Current camera image rate estimates |
| `camera_monitor_baseline_hz` | float32[] | Healthy camera image rate baseline estimates |
| `camera_monitor_seconds_since_last` | float32[] | Seconds since each camera topic was last received |
| `camera_monitor_status` | uint8[] | Combined camera monitor status: 0 OK, 1 slow, 2 stalled/error |
| `camera_monitor_timestamp_skew_s` | float32[] | Latest header timestamp minus receive time for each camera |
| `camera_monitor_timestamp_status` | uint8[] | Timestamp-only camera status: 0 OK, 2 skew error |
| `encoding_progress` | float32 | Encoding/conversion progress (%) |
| `used_storage_size` | float32 | Used storage (GB) |
| `total_storage_size` | float32 | Total storage (GB) |
| `used_cpu` | float32 | CPU usage (%) |
| `used_ram_size` | float32 | Used RAM (GB) |
| `total_ram_size` | float32 | Total RAM (GB) |

---

### InferenceStatus
**File**: `msg/InferenceStatus.msg`

Inference-side status (orchestrator → UI direct on `/task/inference_status`).

One Orchestrator monitor queries the global Policy Runtime regardless of browser
count. It republishes the complete snapshot every 2 seconds (0.1 seconds during
Initial Pose Sync, plus request latency) and immediately on lifecycle progress.
UI subscribers do not poll the Runtime; legacy GET status requests read this
cache. Unknown status preserves the last phase but cannot authorize a new start
or complete a BT stage. The UI expires a silent publisher after 8 seconds.
Docker readiness polling and Runtime safety watchdogs are independent.

| Constant | Value | Description |
|----------|-------|-------------|
| `READY` | 0 | Idle |
| `LOADING` | 1 | Model loading |
| `INFERENCING` | 2 | Inferencing |
| `PAUSED` | 3 | Paused |
| `SYNCING` | 4 | Synchronizing the initial real-robot pose |

| Field | Type | Description |
|-------|------|-------------|
| `robot_type` | string | Robot type |
| `inference_phase` | uint8 | Current inference-side phase |
| `error` | string | Error message |
| `status_known` | bool | Whether the snapshot is currently authoritative |
| `runtime_state` | string | Runtime state, loading command progress, or unknown |
| `model_path` | string | Active checkpoint path |
| `policy_id` | string | Active namespaced policy ID |
| `publish_to_robot` | bool | Active robot publishing mode |
| `source_id` | string | Orchestrator process instance identifier |
| `sequence` | uint64 | Increasing snapshot sequence within that process |
| `has_task_info` | bool | Whether editable inference settings have been saved |
| `task_info_revision` | uint64 | Settings revision within `source_id`, independent of status sequence |
| `task_info` | TaskInfo | Saved editable settings, not necessarily the active policy settings |

Inference `SET_TASK_INFO` saves a separate Orchestrator-owned copy without
reconfiguring the recording session. Snapshots restore it after a browser
refresh or on another PC. Clients ignore older revisions and protect unsent
local edits. Settings live for the Orchestrator process lifetime; disk persistence
across backend restarts is not provided. Rebuild Cyclo interfaces and UI together;
the EngineCommand and InferenceCommand contracts are unchanged.

---

### TrainingInfo
**File**: `msg/TrainingInfo.msg`

Training configuration information.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `dataset` | string | - | Dataset repo_id |
| `policy_type` | string | - | Policy type |
| `output_folder_name` | string | - | Output folder name |
| `policy_device` | string | cuda | Device |
| `seed` | uint32 | 1000 | Random seed |
| `num_workers` | uint8 | 4 | Worker count |
| `batch_size` | uint16 | 8 | Batch size |
| `steps` | uint32 | 100000 | Total steps |
| `eval_freq` | uint32 | 20000 | Evaluation frequency |
| `log_freq` | uint32 | 200 | Logging frequency |
| `save_freq` | uint32 | 1000 | Save frequency |

---

### TrainingStatus
**File**: `msg/TrainingStatus.msg`

Training progress status.

| Field | Type | Description |
|-------|------|-------------|
| `training_info` | TrainingInfo | Training configuration |
| `current_step` | uint32 | Current step |
| `current_loss` | float32 | Current loss |

---

### DatasetInfo
**File**: `msg/DatasetInfo.msg`

Dataset metadata.

| Field | Type | Description |
|-------|------|-------------|
| `repo_id` | string | Repository ID |
| `num_episodes` | uint32 | Episode count |
| `num_frames` | uint32 | Frame count |
| `fps` | uint8 | FPS |
| `robot_type` | string | Robot type |

---

### HFOperationStatus
**File**: `msg/HFOperationStatus.msg`

Hugging Face operation status, also published on the legacy `/huggingface/status` topic.

| Field | Type | Description |
|-------|------|-------------|
| `operation` | string | Operation type (upload/download/stop) |
| `status` | string | Status (Idle/Uploading/Downloading/Success/Failed) |
| `repo_id` | string | Repository ID |
| `local_path` | string | Local path |
| `message` | string | Message |
| `progress_current` | uint16 | Current file count (capped at 65535) |
| `progress_total` | uint16 | Total file count (capped at 65535) |
| `progress_percentage` | float32 | Progress (%) |

---

### HFTransferProgress
**File**: `msg/HFTransferProgress.msg`

`/huggingface/transfer_progress` carries one complete snapshot per update.
Match `job_id` to the accepted `/data/hub` response, not just to a repository
name: a retry has a new ID. `repo_type` is `model` or `dataset`. The nested
`state` is an `HFOperationStatus` with the repository ID and local directory.
Use `state.status` for completion (`Success` or `Failed`), or `Idle` with
`state.operation=stop` for cancellation. Do not join snapshots to another
topic by arrival time.

`transferred_bytes` and `total_bytes` include cached files for downloads.
Upload totals use the local folder size and may exceed the bytes sent after
compression or deduplication. A zero total means the size is being checked
or unavailable; use `state.message` instead of displaying a byte percentage.
`state.progress_percentage`, `bytes_per_second` and `eta_seconds` are estimates.
An ETA of -1 means no estimate is available.

---

### BrowserItem
**File**: `msg/BrowserItem.msg`

File browser item.

| Field | Type | Description |
|-------|------|-------------|
| `name` | string | File/folder name |
| `full_path` | string | Full path |
| `is_directory` | bool | Is directory |
| `size` | int64 | Size (bytes, -1 for directories) |
| `modified_time` | string | Modified time |
| `has_target_file` | bool | Has target file |

---

## Services (.srv)

### SendCommand
**File**: `srv/SendCommand.srv`

Recording/inference control commands.

| Constant | Value | Description |
|----------|-------|-------------|
| `IDLE` | 0 | Idle |
| `START_RECORD` | 1 | Start recording |
| `START_INFERENCE` | 2 | Start inference |
| `STOP` | 3 | Stop |
| `MOVE_TO_NEXT` | 4 | Next episode |
| `RERECORD` | 5 | Re-record |
| `FINISH` | 6 | Finish |
| `SKIP_TASK` | 7 | Skip task |
| `START_SEGMENT` | 18 | Start planned subtask segment |
| `STOP_SEGMENT` | 19 | Stop/save current subtask segment |
| `DISCARD_SEGMENT` | 20 | Discard a saved subtask segment |
| `FINISH_EPISODE` | 21 | Finish current full episode after subtasks |
| `DISCARD_EPISODE` | 22 | Discard saved subtasks for current full episode |
| `SET_TASK_INFO` | 23 | Cache/update task information |
| `CANCEL_SEGMENT` | 24 | Cancel active subtask recording |

**Request**
| Field | Type | Description |
|-------|------|-------------|
| `command` | uint8 | Command code |
| `task_info` | TaskInfo | Task configuration |
| `segment_index` | uint16 | Planned subtask/segment index |

**Response**
| Field | Type | Description |
|-------|------|-------------|
| `success` | bool | Success |
| `message` | string | Message |

---

### SendTrainingCommand
**File**: `srv/SendTrainingCommand.srv`

Training control commands.

**Request**
| Field | Type | Description |
|-------|------|-------------|
| `command` | string | Command (start/stop/resume) |
| `training_info` | TrainingInfo | Training configuration |
| `resume_model_path` | string | Model path for resume |

**Response**
| Field | Type | Description |
|-------|------|-------------|
| `success` | bool | Success |
| `message` | string | Message |

---

### BrowseFile
**File**: `srv/BrowseFile.srv`

File browser service.

**Request**
| Field | Type | Description |
|-------|------|-------------|
| `action` | string | Action (browse/go_parent/get_path) |
| `current_path` | string | Current path |
| `target_name` | string | Target name |
| `target_files` | string[] | Target file list |
| `target_folders` | string[] | Target folder list |

**Response**
| Field | Type | Description |
|-------|------|-------------|
| `success` | bool | Success |
| `message` | string | Message |
| `current_path` | string | Current path |
| `parent_path` | string | Parent path |
| `selected_path` | string | Selected path |
| `items` | BrowserItem[] | Item list |

---

### EditDataset
**File**: `srv/EditDataset.srv`

Dataset editing service.

**Request**
| Field | Type | Description |
|-------|------|-------------|
| `action` | string | Action (merge/delete) |
| `dataset_paths` | string[] | Dataset path list |
| `output_path` | string | Output path |
| `episode_indices` | int32[] | Episode index list |

**Response**
| Field | Type | Description |
|-------|------|-------------|
| `success` | bool | Success |
| `message` | string | Message |

---

### ControlHfServer
**File**: `srv/ControlHfServer.srv`

HuggingFace server control.

**Request**
| Field | Type | Description |
|-------|------|-------------|
| `mode` | string | Mode (upload/download/delete/get_list) |
| `repo_id` | string | Repository ID |
| `repo_type` | string | Type (dataset/model) |
| `local_dir` | string | Local directory |
| `author` | string | Author |

**Response**
| Field | Type | Description |
|-------|------|-------------|
| `success` | bool | Success |
| `message` | string | Message |
| `repo_list` | string[] | Repository list |

---

### Other Services

| Service | Description |
|---------|-------------|
| `GetDatasetInfo` | Get dataset info |
| `GetDatasetList` | Get local dataset list |
| `GetImageTopicList` | Get camera topic list |
| `GetPolicyList` | Get available policy list |
| `GetSavedPolicyList` | Get saved policy list |
| `GetModelWeightList` | Get model weight list |
| `GetTrainingInfo` | Get current training info |
| `GetRobotTypeList` | Get robot type list |
| `GetUserList` | Get HuggingFace user list |
| `GetHFUser` | Get current HF user |
| `SetHFUser` | Set HF user |
| `SetRobotType` | Set robot type |

---

## Notes
- All messages/services built from `interfaces` package
- Python: `from interfaces.msg import RecordingStatus, InferenceStatus`
- C++: `#include "interfaces/msg/task_status.hpp"`
