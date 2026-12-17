^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Changelog for package interfaces
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

1.6.2 (2026-12-16)
------------------
* None

1.6.1 (2026-12-16)
------------------
* Added ``HFTransferProgress`` on ``/huggingface/transfer_progress`` with the job ID returned by ``/data/hub``, transfer status, 64-bit byte counts, speed and estimated time remaining.
* Kept the existing ``/huggingface/status`` topic and ``HfOperation`` service fields unchanged.
* Contributors: Seungwoo Lim, Taehyeong Kim

1.6.0 (2026-12-15)
------------------
* Added request IDs, result lookup and archive state to RecordingCommand.
* Added handoff readiness and a conditional resume token to InferenceCommand so a stale request cannot resume a cancelled handoff.
* Added revision-checked single-episode deletion to EditDataset for Review Episodes.
* Added an optional conversion output name to SendCommand and StartConversion. Rebuild clients and servers together.
* Contributors: Taehyeong Kim

1.5.1 (2026-11-16)
------------------
* None

1.5.0 (2026-11-16)
------------------
* Added Worker Engine description, status, execution-context, and context-update fields for the central Runtime protocol.
* Added policy identity, action-step selection and observed chunk size to inference command/status contracts.
* Added RobotPoseCommand and explicit inference recording folder selection.
* Rebuild interfaces and update all communicating Runtime, Worker, SDK, and UI consumers together; wire definitions differ from 1.4.x.

1.4.5 (2026-11-09)
------------------
* None

1.4.4 (2026-11-02)
------------------
* None

1.4.3 (2026-10-29)
------------------
* None

1.4.2 (2026-10-28)
------------------
* None

1.4.1 (2026-10-27)
------------------
* None

1.4.0 (2026-08-31)
------------------
* None

1.3.1 (2026-08-26)
------------------
* Added ``control_hz``, ``inference_hz``, and ``chunk_align_window_s`` to the inference command LOAD request.
* Added Initial Pose Sync settings to ``TaskInfo`` and the ``SYNCING`` inference phase.
* ``TaskInfo`` changes also update the type hashes of ``SendCommand``, ``RecordingCommand``, and ``RecordingStatus``; all Cyclo 1.3.1 services must be upgraded together.
* Contributors: Taehyeong Kim

1.3.0 (2026-08-14)
------------------
* None

1.2.2 (2026-08-10)
------------------
* None

1.2.1 (2026-08-05)
------------------
* None

1.2.0 (2026-07-10)
------------------
* None

1.1.5 (2026-07-07)
------------------
* Updated Cyclo release metadata to 1.1.5.
* Contributors: Taehyeong Kim

1.1.4 (2026-07-07)
------------------
* Updated Cyclo release metadata to 1.1.4.
* Contributors: Taehyeong Kim

1.1.3 (2026-07-07)
------------------
* Updated Cyclo release metadata to 1.1.3.
* Contributors: Taehyeong Kim

1.1.2 (2026-07-06)
------------------
* Updated Cyclo release metadata to 1.1.2.
* Contributors: Taehyeong Kim

1.1.1 (2026-07-03)
------------------
* Updated Cyclo release metadata to 1.1.1.
* Contributors: Taehyeong Kim

1.1.0 (2026-07-01)
------------------
* Updated Cyclo release metadata to 1.1.0.
* Contributors: Taehyeong Kim

1.0.0 (2026-06-29)
------------------
* Updated Cyclo release metadata to 1.0.0.
* Contributors: Taehyeong Kim

0.2.2 (2026-06-26)
------------------
* Updated Cyclo release metadata to 0.2.2.
* Contributors: Taehyeong Kim

0.2.1 (2026-06-26)
------------------
* None

0.2.0 (2026-06-25)
------------------
* None

0.1.16 (2026-06-23)
-------------------
* None

0.1.15 (2026-06-22)
-------------------
* Added action request scheduling and acceleration metadata to TaskInfo, InferenceCommand, and EngineCommand for policy runtime selection.
* Contributors: Taehyeong Kim

0.1.14 (2026-06-17)
-------------------
* Added RecordingStatus fields for saved subtask indices, recording warnings, and camera monitor diagnostics.
* Documented targeted full-episode discard encoding on recording command segment_index.
* Contributors: Taehyeong Kim

0.1.13 (2026-06-11)
-------------------
* Added inference mode task metadata and command fields for 3D simulation versus real robot deployment.
* Contributors: Dongyun Kim

0.1.12 (2026-06-05)
-------------------
* None

0.1.11 (2026-06-05)
-------------------
* None

0.1.10 (2026-06-04)
-------------------
* None

0.1.9 (2026-06-02)
------------------
* None

0.1.8 (2026-06-01)
------------------
* None

0.1.7 (2026-05-27)
------------------
* None

0.1.6 (2026-05-27)
------------------
* Added behavior tree node catalog and tree list service definitions.
* Contributors: Taehyeong Kim, Seongwoo Kim

0.1.5 (2026-05-26)
------------------
* None

0.1.4 (2026-05-22)
------------------
* None

0.1.3 (2026-05-22)
------------------
* None

0.1.2 (2026-05-20)
------------------
* None

0.1.1 (2026-05-15)
------------------
* None

0.1.0 (2026-05-15)
------------------
* Initial open-source release of Cyclo Intelligence ROS 2 messages and services.
* Added interfaces for task commands, recording, conversion, dataset editing, training, inference, Hugging Face operations, and status reporting.
* Contributors: ROBOTIS
