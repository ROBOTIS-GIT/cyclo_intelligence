# Recording Alongside Inference

Recording and inference share the Record & Inference workspace but have independent
lifecycles. Record and Inference tabs select settings, not execution modes.

## Workflow

- Configure the task number, task name, instruction, and optional subtasks in
  Record. Prepare the session before using leader recording buttons.
- Record starts the same recorder whether inference is unloaded, running,
  paused (including teleop intervention), or cleared.
- Save/Discard and the leader right/left recording buttons operate only the manual session.
  Existing next-subtask behavior is preserved.
- **Record** is unchecked by default. When checked in Real Robot Deploy, Start or Resume uses
  the prepared Record task number, name, and main instruction, without its
  subtask plan. On a fresh load it starts the recorder after
  loading and before starting the policy. Uncheck Record to run inference alone.
  The checkbox is hidden in 3D Sim Deploy, which never starts automatic recording.
- Missing Record settings reject Start before model loading. A rejected or
  unconfirmed recorder start does not issue policy START/RESUME. If a policy
  start reply is lost, the recorder is saved only after a confirmed Pause;
  otherwise recording is retained until Inference Stop can be confirmed.
- Stop (or Clear) saves only a recording started this way, as one complete
  episode. Each subsequent Start or Resume begins a new episode. Manual subtask
  slots, including unfinished instructions, do not affect automatic recording.
  Mini-leader model-to-teleop handoff also saves this linked recording. On return
  to model control, Runtime waits for Orchestrator to confirm recording readiness
  before resuming with fresh observations. A manually started recording
  is never taken over, and recording commands never start or stop inference.
- Automatic resume uses the synchronized Inference Record checkbox. With Record
  unchecked, it resumes without starting a recorder. Missing Record settings or
  a failed recording command leave inference paused for explicit recovery.
  A pending archive must finish before the next automatic recording starts.
- Conditional resume tokens expire on source changes and explicit Pause, Stop,
  Clear or model replacement. Repeated status messages do not start duplicate
  recordings. This requires rebuilding `interfaces` and restarting Runtime and
  Orchestrator together; older service definitions are not compatible.
- Automatic recording uses a copy of the Record settings marked with
  `record_inference_mode`. The Record draft remains manual. Starting inference
  during a manual recording neither relabels it nor makes Stop save it.
- Common camera, robot, and topic views stay mounted across tab switches.
  Shortcuts apply only to the active tab; typing into a field does not run them.

## Ownership and Storage

The Record configuration owns storage. Each destination numbers its episodes
independently:

```text
/workspace/rosbag2/Task_<task_num>_<task_name>_MCAP/
  0/
/workspace/rosbag2/Task_<task_num>_<task_name>_inference_MCAP/
  0/
  1/
```

The first folder contains manually started episodes. The second contains
episodes started by the Inference Record option. Inference, manual recording,
then inference again produces two episodes in the second folder and one in the
first. The two destinations can also record simultaneously.

Both modes use the existing segment capture and full-episode archival pipeline.
An inference episode contains one physical segment labeled with the main task
instruction, preserving the raw format and converter contract without a user
subtask plan. The inference policy path is not used to choose the recording directory;
new `YYMMDD_HHMM_model` directories are no longer allocated by the workspace.
Existing data is not renamed or deleted.

Each origin retains its own pending episode. The manual session also retains
its next subtask. For example, after
saving manual subtask 1 of 2, checked inference can start in the inference folder.
Stopping that inference saves its complete single episode without touching the
manual session; the next manual Record continues subtask 2 without changing
subtask 1. Starting inference during active manual capture starts a second writer.
Saving or discarding the manual episode leaves inference capture running.

An active manual recording is never switched or saved by inference. UI/leader
recording starts use the manual session; the UI's Save-and-next-subtask sequence
explicitly retains the session it saved. A session cannot be retargeted to another
task while it contains saved subtasks. Background archives and unconfirmed
commands must finish or be reconciled within their own recording session. Failed
manual archives use Record Save/Discard recovery; failed inference archives use
Inference Stop to retry saving. Clear releases the model client only after capture
STOP is acknowledged; a pending archive retains its task and receipt independently
of that client. Status polling reconciles archive completion even after Clear.
If that detached archive fails, Inference Stop or a new explicit Start retries
archival only. New capture waits for archival completion; unknown receipts are
queried rather than replayed. Robot changes and dataset deletion check both
sessions. No files are moved between sessions.
No model identity or control-source timeline is added by this folder split.

Inference status does not replace the manual subtask draft or cursor in the UI.
Record always shows manual subtask controls. Save/Discard target the manual
server task, not a different or unsynchronized local draft. The Inference tab
shows its own recording indicator. Camera borders indicate capture when either
writer is recording.

The two services use the same RecordingCommand contract at `/data/recording` and
`/data/inference_recording`, with separate status topics. Each has its own
DataManager, bag recorder, video writers, action-event topic and command receipts.
Inference archive events use `/data/inference_recording/operations`, not the
manual `/data/status` stream. The background transcoding pool is shared and
dataset edits lock both services. Aliasing manual and inference folder names is
rejected. Camera reception is shared: one subscription per topic makes at most one
immutable JPEG copy per received frame for both writers. Each session retains its
own admission gate, queues, files, and STOP drain. Frames received before a new
episode's START are not admitted to that episode. Removing one consumer does not
unsubscribe the other. Concurrent capture still duplicates storage and bag topic
handling during the overlap; it does not downsample, resize, or recompress images.
Only manual status samples system CPU/RAM/storage metrics; inference status carries
its own recording state without duplicating these queries. Unchanged inference
status messages preserve UI state identity instead of rerendering the panel.

Python endpoints are defined in `shared.recording_contract`. UI topics are defined
in `constants/recordingTopics.js` and checked against that contract in tests.

Existing inference folders with subtask recordings are not converted or rewritten.
Finish or discard a pending legacy episode explicitly. Use a new task number or
name for single-episode inference when the previous folder contains a different
subtask count; the recorder rejects mixing layouts in one folder.

The backend captures the Record task when recording starts and retains it while
segments are pending. Save/Discard use that captured identity, even after a model
change or another UI edits its draft. Robot/topic changes are rejected while
recording; selecting the same robot does not rebuild the active pipeline.
A failed command does not acknowledge completion or clear the captured task.
Indexed discard requests for a different task are rejected.
UI Save/Discard commands carry `recording_origin:manual` in TaskInfo tags,
independently of the Inference checkbox. Each backend endpoint rejects the other
origin. Legacy commands without the tag still target the manual session.
Archival acknowledgement is not completion: the task stays owned until the
recorder reports completion, or remains available for retry after an error.
Concurrent commands for the same subsystem receive a busy error instead of
occupying ROS executor threads. A pending recording command does not block
unlinked inference commands or conversion submissions. Linked Start waits for
recorder acknowledgement; linked Stop pauses inference before requesting Save.

Recording commands carry a UUID receipt ID. An acknowledgement timeout triggers
`RecordingCommand.GET_RESULT`, never a repeat of the original Save/Discard.
If the result is still unknown, the caller returns an error after bounded waits
and retains pending ownership. The next Record-side request queries that receipt
again, applies a confirmed result once, and asks the operator to review the status
before issuing a new command. Inference remains independent while this happens.
Archive completion is separately queryable, including when its status event is
lost; terminal events carry the originating receipt ID to reject stale events.

The recorder keeps 256 recent receipts in memory, retaining pending commands and
active archives. This is not a durable exactly-once protocol. After a recorder
restart or receipt eviction, an unknown result remains blocked: inspect the
recorded data and recover the session explicitly, rather than retrying a destructive
operation under a new ID. A failed acknowledgement is not proof that no I/O occurred.

Legacy inference recording command IDs remain usable with a prepared Record
task. They do not create a second recording destination. The old
`SET_INFERENCE_RECORD_FOLDER` command returns an error directing clients to Record
settings. Existing command numbers are preserved. `RecordingCommand` adds
`GET_RESULT`, `request_id`, `command_state`, and `archive_state` for receipt recovery.
Pending session cursors are process-local. This does not add automatic recovery
after a recorder or Orchestrator restart; complete pending episodes before restarting.

## Applying and Verifying

Rebuild `interfaces`, `shared`, `cyclo_data`, and `orchestrator` together, then restart their
processes in a maintenance window. The updated recording service interface is
not wire-compatible with old generated interfaces. Rebuild the UI as well.
Model weights do not change; Runtime/RobotClient improvements must be deployed
with their corresponding processes separately from the recording UI update.
The new bringup starts a second bag recorder. Both data-node launch paths allow
15 seconds before SIGTERM escalation to accommodate both bounded STOP waits and
local cleanup. This is not a guarantee that arbitrarily long I/O will finish in
15 seconds; finish both recordings before planned process or container shutdown.

Automated tests cover UI/leader routing, Record folder and metadata ownership,
independent inference Clear/Stop, rejected duplicate starts, failed save/discard
retry, and active robot/topic protection. Native-message integration tests use
temporary files, real DataManager/RecordingService code, and fake recorder I/O.
An opt-in ROS test uses two real bag recorder processes, generated camera and
joint messages, and the real archive/transcode pipeline. It checks MCAP message
identity, MP4/Parquet frame counts, shared receive timestamps, calibration, and
single-copy camera fanout for overlapping capture and either stop order.
Recovery tests cover Clear followed by archive completion/failure and explicit
save retry without restarting capture. Browser tests use mocked ROS/API endpoints to check
tab persistence, independent controls, and Record task payloads.
They do not prove live-camera load capacity, model inference, or physical robot safety;
those require a separate operator-controlled validation.
