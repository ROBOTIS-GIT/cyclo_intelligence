^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Changelog for package cyclo_intelligence
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

1.6.2 (2026-12-16)
------------------
* Added a daily incident log for the standard Cyclo launch at ``docker/logs/YYYY-MM-DD.log`` on the host. Restarts append a separator, and the first message after local midnight opens the next file.
* Kept 14 calendar days of logs by default. Recreate the core container to enable the log mount; no model Worker rebuild is required for this change.
* Contributors: Taehyeong Kim

1.6.1 (2026-12-16)
------------------
* Added a progress bar, transfer size, speed and estimated time remaining for Hugging Face model and dataset uploads and downloads.
* Updated the core image to support Hub file locking on AMD64 and ARM64. Rebuild the core with its ROS interfaces and UI together.
* Contributors: Seungwoo Lim, Taehyeong Kim

1.6.0 (2026-12-15)
------------------
* Unified recording and inference in the Record & Inference workspace. Manual recording remains independent of inference, including during teleoperation.
* Added opt-in recording for Real Robot Deploy: each run saves a separate episode in the task's inference folder without taking over a manual recording.
* Added inference handoff on configured robots and removed the separate Try Results evaluation workflow.
* Added episode deletion with renumbering in Review Episodes and custom output names for LeRobot conversion.
* Moved the Zenoh ROS 2 SDK from a host submodule to a pinned wheel in the core and inference Worker images. Rebuild matching images and generated interfaces together.
* Contributors: Taehyeong Kim

1.5.1 (2026-11-16)
------------------
* Renamed F1 and F2 to W1 and W2 in robot configuration keys, filenames, display names, and bundled URDF identifiers.
* Robot selection now discovers ``w1`` and ``w2``. Legacy ``f1`` and ``f2`` aliases are not provided; existing launch arguments and external configuration paths must use the new names.
* Preserved camera and command topics, joint ordering, robot geometry, and dataset format versions. Existing user datasets and model artifacts are not rewritten.
* Updated Cyclo package versions, UI, and the default core image reference to 1.5.1; model Worker image versions are unchanged.
* Contributors: Taehyeong Kim

1.5.0 (2026-11-16)
------------------
* Added a central Policy Runtime with manifest-discovered Workers and ABot-M0, LingBot-VLA, and RLDX integrations.
* Added explicit action-step selection, saved initial poses, inference recording folder reuse, and per-model evaluation manifests.
* Switched all model Workers, including LeRobot and GR00T, to local source builds through CLI and UI; only the Cyclo core image is published by the release workflows.
* Integrated main's Autonomy Studio and navigation workflows with Runtime lifecycle and Worker maintenance guards.
* Preserved interrupted recording data and waited for recorder STOP acknowledgement before closing ROS during graceful shutdown, with a bounded wait and warnings on failure.
* Updated Cyclo packages, UI, and the default core image tag to 1.5.0. Rebuild generated interfaces and compatible Worker images together; older service-interface images are not a supported mixed deployment.
* Initialize only the common SDK during installation; selected Worker builds require their pinned sources but not optional simulation benchmarks. See docker/README.md for setup and upgrade instructions.
* Integrated main's 1.4.5 fixes and Discord release notifications while preserving the published changelog history.
* Protected episode deletion against background video conversion and prevented unrelated deletion from delaying recording STOP.
* Avoided signal-handler reentry into a threading lock during recording shutdown and verified child-process exit status in shutdown regression tests.
* Resolved the core images' inherited HTTP dependency conflict and added a final dependency consistency check for AMD64 and ARM64 builds.
* Contributors: Seungwoo Lim, Taehyeong Kim

1.4.5 (2026-11-09)
------------------
* Fixed stale recording episode numbers after dataset deletion by rescanning the selected task and immediately publishing the updated recording status.
* Serialized episode deletion with recording commands and blocked deletion of the selected task while recording, saving, or archiving.
* Kept ROS response callbacks available during concurrent requests and protected saved segments awaiting episode finish or discard.
* Added regression coverage for compaction, deletion without renumbering, empty tasks, partial failures, and concurrent recording requests.
* Updated Cyclo release metadata and the default image tag to ``robotis/cyclo-intelligence:1.4.5``; dataset format versions and LeRobot/GR00T image versions are unchanged.
* Contributors: Seungwoo Lim, Taehyeong Kim

1.4.4 (2026-11-02)
------------------
* Added the leader joystick trigger topic to the F1 and F2 robot configurations.

1.4.3 (2026-10-29)
------------------
* Fixed ARM64 LeRobot CUDA initialization failing with error 801 when the inherited compatibility driver shadows the host driver after a JetPack update.
* Updated Cyclo release metadata and default image tags to ``robotis/cyclo-intelligence:1.4.3`` and ``robotis/lerobot-zenoh:1.4.2``.
* Contributors: Taehyeong Kim

1.4.2 (2026-10-28)
------------------
* Fixed LeRobot conversion so a stopped action topic no longer freezes other command groups.
* Extended converter CI coverage and invalidated affected caches; existing exported datasets require reconversion to receive corrected actions.
* Updated Cyclo release metadata and the default Cyclo image tag to ``robotis/cyclo-intelligence:1.4.2``.
* Kept LeRobot dataset format versions and LeRobot/GR00T policy image versions unchanged.
* Contributors: DanielFH1, Taehyeong Kim

1.4.1 (2026-10-27)
------------------
* Fixed LeRobot v2.1 frame indices and v3.0 task instruction metadata in dataset conversion.
* Added CI regression coverage for exported metadata, episode frame indices, and cache invalidation/reuse.
* Aligned CI PyArrow with the Cyclo image's 24.0.0 pin and installed NumPy 1.x-compatible OpenCV for converter tests.
* Updated Cyclo release metadata and the default Cyclo image tag to ``robotis/cyclo-intelligence:1.4.1``.
* Kept the LeRobot and GR00T policy image versions unchanged.
* Contributors: DanielFH1, Taehyeong Kim

1.4.0 (2026-08-31)
------------------
* Added Autonomy Studio: Mission Canvas and Action Canvas replace the Navigation and BT Manager pages.
* Added map-based missions: waypoint routes, per-waypoint behavior trees, named missions with manifests and revisions.
* Added a Navigation stage, AMCL localization through the supervisor API, map editing, and saved-map deletion.
* Added ArmStateGate, per-joint JointControl, and SendCommand inference lifecycle control.
* Improved navigation map streaming and rendering performance.
* Separated the BT engine from the orchestrator control plane: ``bt_node`` owns ``/bt/*``, saved trees live under ``CYCLO_BT_TREES_DIR`` via ``/api/bt/trees``, and the supported robot list is defined once in ``shared.robot_configs.schema``.
* Updated image support to ``robotis/cyclo-intelligence:1.4.0``.
* Contributors: Seongwoo Kim

1.3.1 (2026-08-26)
------------------
* Forwarded UI ``Dataset FPS`` (service ``inference_hz``), ``Control Hz``, and ``Chunk Align Window`` settings from UI and behavior trees to the LeRobot and GR00T action-processing runtimes.
* Added timing-aware policy reloads so changed action-processing settings cannot reuse stale runtime configuration.
* Added optional Initial Pose Sync with a dedicated ``SYNCING`` phase, fresh-joint validation, and retryable current-pose hold before pause or teardown.
* Renamed the UI timing label to ``Dataset FPS`` and added non-blocking warnings for unusual dataset or control rates.
* Removed the fixed policy backend warm-up delay and made backend ON idempotent while keeping Restart explicit.
* Updated image support to ``robotis/cyclo-intelligence:1.3.1``, ``robotis/lerobot-zenoh:1.4.1``, and ``robotis/groot-zenoh:1.3.5``. These images form one service-interface release set and cannot be mixed with older versions.
* Contributors: Taehyeong Kim

1.3.0 (2026-08-14)
------------------
* Updated the LeRobot integration to 0.6.1 with MolmoAct2, VLA-JEPA, and FastWAM inference support.
* Added policy routing, UI selection, camera aliases, and LeRobot 0.6.1 training compatibility.
* Added FastWAM memory optimization and prompt refresh support for instruction changes.
* Updated image support to ``robotis/cyclo-intelligence:1.3.0`` and ``robotis/lerobot-zenoh:1.4.0``; GR00T remains at ``robotis/groot-zenoh:1.3.4``.
* Validated imports, synthetic policy paths, existing ACT checkpoint inference, and AMD64/ARM64 container startup; full production checkpoints for the new policies were not part of this release validation.
* Contributors: Dawit Chun, Taehyeong Kim

1.2.2 (2026-08-10)
------------------
* Added F1 robot configuration, URDF, and mesh assets for Cyclo robot workflows.
* Updated image support to ``robotis/cyclo-intelligence:1.2.2``.
* Contributors: Taehyeong Kim

1.2.1 (2026-08-05)
------------------
* Fixed arm64 replay sidecar Parquet loading by avoiding PyArrow's dataset-backed reader and pinning Docker PyArrow to 24.0.0.
* Updated the F2 head camera compressed image topic to ``/camera_head/camera_head/color/image_raw/compressed``.
* Updated image support to ``robotis/cyclo-intelligence:1.2.1``.
* Contributors: Taehyeong Kim

1.2.0 (2026-07-10)
------------------
* Added the Cyclo Intelligence ROS 2 metapackage.
* Added the Navigation page with map viewing, map editing, status, toolbar, log, and ROS topic integration.
* Added browser-side navigation API support for supervisor map and grid-cache endpoints.
* Contributors: Howon Kim, Seongwoo Kim

1.1.5 (2026-07-07)
------------------
* Switched robot installs to an SSD-backed bind mount at ``~/cyclo_intelligence`` with installer-managed ``/etc/fstab`` entries.
* Moved Cyclo UI, rosbridge, replay data, web video, and supervisor API defaults to ``7080``, ``7090``, ``7082``, ``7085``, and ``7100``.
* Updated image support to ``robotis/cyclo-intelligence:1.1.5``.
* Moved Cyclo rosbridge, replay data, and web video server defaults to the 7xxx port range to avoid physical_ai_tools conflicts.
* Added environment-backed runtime port defaults for rosbridge and web video launch paths.
* Added runtime UI port configuration generated by nginx for browser-side rosbridge, replay data, and camera stream endpoints.
* Changed Cyclo UI defaults to use ``7080`` for the web app, ``7090`` for rosbridge, ``7082`` for replay data, and ``7085`` for live camera streams.
* Contributors: Taehyeong Kim

1.1.4 (2026-07-07)
------------------
* Added installer-managed SSD checkout layout for ROBOTIS robot PCs and simplified container storage to repo-local workspace mounts.
* Standardized container ``/root/.bashrc`` ROS/Zenoh defaults for Cyclo, LeRobot, and GR00T images.
* Updated image support to ``robotis/cyclo-intelligence:1.1.4``, ``robotis/lerobot-zenoh:1.3.2``, and ``robotis/groot-zenoh:1.3.4``.
* Contributors: Taehyeong Kim

1.1.3 (2026-07-07)
------------------
* Preserved LeRobot state/action feature names when observation state and action dimensions differ.
* Contributors: Taehyeong Kim

1.1.2 (2026-07-06)
------------------
* Moved policy container ROS/Zenoh runtime configuration to ``/root/.bashrc`` and removed redundant Compose environment overrides.
* Contributors: Taehyeong Kim

1.1.1 (2026-07-03)
------------------
* Applied robot-configured camera rotations in the live camera grid.
* Preserved rotated camera aspect ratios and added rotation helper regression coverage.
* Documented live camera grid placement order and supported ``rotation_deg`` values in robot configs.
* Updated F2, SG2, BG2, and SH5 camera configuration metadata for live camera display.
* Contributors: Taehyeong Kim

1.1.0 (2026-07-01)
------------------
* Added shared ROS/Zenoh runtime environment sourcing for policy containers.
* Updated policy image support to ``robotis/lerobot-zenoh:1.3.1`` and ``robotis/groot-zenoh:1.3.3``.
* Updated LeRobot conversion support for the current shared robot configuration layouts.
* Added support for the current robot type configurations across orchestrator runtime flows.
* Fixed policy load lifecycle handling so stale loaded-policy state is cleared correctly.
* Added UI support for the current robot type configurations and 3D viewer assets.
* Added F2 robot configuration, URDF, and mesh assets for RealSense-head robot workflows.
* Added current robot type configuration assets, including OMY, OMX, and SH5 layouts.
* Contributors: Taehyeong Kim

1.0.0 (2026-06-29)
------------------
* Promoted Cyclo Intelligence release metadata to 1.0.0 across workspace packages.
* Contributors: Taehyeong Kim

0.2.2 (2026-06-26)
------------------
* Optimized recording startup by caching existing episode metadata scans while initializing and refreshing recording sessions.
* Preserved segmented recording subtask cache updates across save, rerecord, and discard flows.
* Contributors: Taehyeong Kim

0.2.1 (2026-06-26)
------------------
* Updated the Isaac-GR00T submodule to include Cyclo GR00T modality configuration examples.
* Scoped GR00T Blackwell flash-attn source builds to sm_120 with single-job defaults for safer amd64 image validation.
* Replaced the Training placeholder with a Training Guide for LeRobot and GR00T CLI training handoff.
* Documented that training should use the pinned policy submodules that match Cyclo Inference.
* Contributors: Taehyeong Kim

0.2.0 (2026-06-25)
------------------
* Added segment-aware Replay data extraction with video segment metadata, configured robot state/action topic layouts, and Twist/Odometry motion values.
* Normalized replay recording dates to UTC ISO timestamps.
* Added Replay regression coverage for segmented video metadata and robot-configured joint/action layouts.
* Merged Replay into Data Tools as the Review Episodes workflow.
* Reworked Replay playback with segment-aware camera panels, timeline controls, joint charts, and 3D viewer layout updates.
* Added cache-control rules so rebuilt UI assets and SPA entrypoints refresh predictably.
* Contributors: Taehyeong Kim

0.1.16 (2026-06-23)
-------------------
* Documented the externally managed Zenoh router flow for policy-runtime integration.
* Removed the Cyclo-managed ``zenoh_router`` service from supervisor user controls so Cyclo uses the externally managed router on port 7447.
* Moved the inference ``Action Request`` controls into the runtime timing section so request scheduling sits with the related rate controls.
* Contributors: Taehyeong Kim

0.1.15 (2026-06-22)
-------------------
* Added async/sync action request modes with updated buffer refill behavior for the shared policy runtime.
* Added GR00T TensorRT DiT acceleration selection, synthetic observation-based engine preparation, and model-local engine reuse.
* Updated GR00T policy image support to ``robotis/groot-zenoh:1.3.2``.
* Normalized inference recording folder metadata with unique timestamp IDs.
* Preserved active recording sessions across robot type refreshes and kept status robot type synchronized.
* Allowed recording to start with currently available topics while unavailable topics remain visible through monitor warnings.
* Added action request scheduling and acceleration metadata to TaskInfo, InferenceCommand, and EngineCommand for policy runtime selection.
* Propagated action request mode and TensorRT acceleration options through inference task info, behavior tree SendCommand, and backend load requests.
* Hardened inference recording task sync so trigger and UI recording flows keep inference metadata.
* Added supervisor endpoints for GR00T TensorRT engine status and build requests.
* Added inference action request mode and acceleration controls, including GR00T TensorRT engine build and status UI.
* Refined inference task and page sync so robot type, policy path, deployment mode, and recording state stay consistent across pages.
* Contributors: Taehyeong Kim

0.1.14 (2026-06-17)
-------------------
* Added saved-subtask tracking and full-episode validation for segmented recording finish/discard flows.
* Added camera stream monitoring, recording warnings, and raw MJPEG spool remux handling for recorder video output.
* Hardened recording start/stop cleanup paths and added regression coverage for segmented recording and transcoding behavior.
* Added RecordingStatus fields for saved subtask indices, recording warnings, and camera monitor diagnostics.
* Documented targeted full-episode discard encoding on recording command segment_index.
* Serialized recording command forwarding to avoid overlapping UI and trigger commands.
* Avoided forwarding stale idle cancel/rerecord commands that could race with a new recording start.
* Added camera recording monitor rows, warning toasts, and speech notifications from RecordingStatus diagnostics.
* Synced saved subtask indices from the server and hardened segmented episode finish/discard reset handling.
* Normalized record task info synchronization for policy and inference metadata.
* Contributors: Taehyeong Kim

0.1.13 (2026-06-11)
-------------------
* Restored the shared policy runtime architecture around ``main-runtime`` and ``engine-process`` services for LeRobot and GR00T.
* Added simulation-safe action handling so empty action buffers stop publishing stale robot commands.
* Standardized LeRobot and GR00T camera/model IO mapping around dataset keys, including legacy camera aliases.
* Switched policy submodules to ROBOTIS forks, updated LeRobot and GR00T image support to ``robotis/lerobot-zenoh:1.3.0`` and ``robotis/groot-zenoh:1.3.0``, and removed parent-side GR00T training wrappers.
* Fixed amd64 LeRobot and GR00T policy image builds for Blackwell-capable training smoke validation.
* Added inference mode task metadata and command fields for 3D simulation versus real robot deployment.
* Added simulation-first inference mode handling so policy actions can be previewed without publishing robot commands.
* Added Real Robot Deploy command gating and inference-mode propagation through task information.
* Improved policy backend lifecycle handling for Docker Compose recreation and backend process status checks.
* Added explicit ``3D Sim Deploy`` and ``Real Robot Deploy`` controls with a confirmation dialog before robot publishing.
* Added policy backend image pull controls with streaming progress feedback and explicit stale-container update handling.
* Hid unavailable backend start/restart controls when the required Docker image is missing.
* Contributors: Dongyun Kim

0.1.12 (2026-06-05)
-------------------
* Flushed pending policy action chunks on inference stop in LeRobot and GR00T control publishers.
* Restored Hugging Face dataset and model download defaults to workspace rosbag and LeRobot model paths.
* Added BT Manager lifecycle control for starting and stopping the ``bt_node`` runtime through supervisor-managed s6 services.
* Disabled behavior tree execution controls while the ``bt_node`` process is stopped and documented the on-demand lifecycle flow.
* Fixed workspace mount path handling in dataset and Hugging Face tools.
* Restored Hugging Face dataset paths and model backend-specific download targets.
* Added BT Manager controls for the ``bt_node`` lifecycle.
* Refined the BT Manager node-list refresh UI with BT node status gating and clearer update labeling.
* Contributors: Seongwoo Kim

0.1.11 (2026-06-05)
-------------------
* Preserved LeRobot camera frame reuse metadata across multi-subtask stitching so target frame indexes are reported in final episode coordinates.
* Added legacy prepared episode cache handling for LeRobot conversions that restore cached episode objects without frame reuse report fields.
* Added LeRobot converter regression coverage for multi-subtask frame reuse offsets, legacy prepared episode caches, and frame reuse metadata writing.
* Contributors: Taehyeong Kim

0.1.10 (2026-06-04)
-------------------
* Switched LeRobot camera and observation state synchronization to publisher ``header.stamp`` timestamps while keeping action data on receive/log time.
* Added ``meta/frame_reuse.parquet`` metadata for LeRobot conversions to record target video frames that reused a previous camera frame.
* Reworked camera recording to append JPEG payloads to raw MJPEG spools during capture and remux them to MP4 on STOP.
* Split video and metadata recorder workers, preserved raw spools on remux or frame-count validation failures, and added recorder diagnostics/stat summaries.
* Added a video diagnostics analysis CLI for callback delay, queue wait, raw write, metadata wait, and flush timing reports.
* Extended recording service timeouts for STOP, FINISH, cancel, rerecord, and segmented recording operations so post-record remux work can complete.
* Preserved empty planned subtask slots when syncing Record page task information so ``Number of SubTasks`` no longer resets after SET_TASK_INFO echo.
* Renamed the subtask input placeholder to ``Sub Task Instruction``.
* Contributors: Taehyeong Kim

0.1.9 (2026-06-02)
------------------
* Improved LeRobot dataset conversion and merge handling for mixed subtask counts, segmented videos, and v3.0 video aggregation.
* Simplified the LeRobot video sync path around the CPU H.264 backend and removed unused hardware encoder code.
* Updated task information sync so SET_TASK_INFO refreshes recording metadata, save paths, and recording status immediately.
* Synced prepared recording task information from SET_TASK_INFO so robot-button recordings use the latest folder name and metadata.
* Cached UI task information for trigger-started recording sessions and refreshed recording status after task info updates.
* Added debounced Record page Task Information sync with the backend.
* Reflected synced server task information across multiple Record pages with conflict handling and manual server/draft resolution actions.
* Contributors: Taehyeong Kim

0.1.8 (2026-06-01)
------------------
* Optimized LeRobot conversion by syncing H.264 videos directly instead of materializing decoded PNG frames on disk.
* Added source video cache reuse, fast metadata validation, and tuned worker scheduling for v2.1 and v3.0 exports.
* Kept the default video backend on CPU ``libx264`` after Jetson and desktop benchmark comparisons.
* Contributors: Taehyeong Kim

0.1.7 (2026-05-27)
------------------
* Moved leader trigger recording control into the orchestrator backend using right and left tact trigger events.
* Added prepared Record and Inference recording contexts so trigger input can start, save, and cancel recordings without UI command bridging.
* Kept inference recording state tied to actual recording start and stop responses.
* Removed the UI foot-switch command bridge and synced Record subtask progress from backend recording status.
* Added Inference record session preparation for trigger-driven recordings.
* Reflected backend-triggered inference recording state in the control panel.
* Contributors: Taehyeong Kim

0.1.6 (2026-05-27)
------------------
* Updated LeRobot and GR00T policy container runtimes for behavior tree inference workflows.
* Added backend-specific s6 service status reporting for inference and control publisher processes.
* Improved GR00T TensorRT engine build safety and behavior tree inference lifecycle handling.
* Updated action chunk processing and policy runtime wiring for synchronized SendCommand execution.
* Added behavior tree XML save support to the data file server API.
* Extended JSON error responses with structured details for tree-save conflicts.
* Added behavior tree node catalog and tree list service definitions.
* Added dynamic behavior tree node discovery, catalog services, and XML tree listing.
* Added behavior tree node templates and XML serialization support for generated action and control nodes.
* Refactored behavior tree actions around joint control, SendCommand model routing, inference lifecycle handling, and monotonic timing.
* Added tree editing support for save-as workflows, execution completion state, and persistent runtime flow.
* Reworked BT Manager with drag-and-drop node palette, dynamic node catalog loading, and parameter editing.
* Added behavior tree XML serialization, save-as handling, tree list modal, undo/redo history, and parser tests.
* Added persistent BT runtime flow and improved node drop positioning.
* Optimized RobotViewer3D ROS subscriptions by sharing rosbridge connections, lowering queue depth, and gating action preview subscriptions.
* Contributors: Taehyeong Kim, Seongwoo Kim

0.1.5 (2026-05-26)
------------------
* Updated LeRobot and GR00T policy IO mapping to use canonical ``cam_<side>_<part>`` camera names.
* Canonicalized camera names to ``cam_<side>_<part>`` throughout recording, MP4 conversion, and LeRobot export.
* Persisted record-time camera metadata next to camera calibration files and used it to avoid double-applying rotations during conversion.
* Added frame-index subtask annotations and validation that prevents mixing different subtask counts in one dataset.
* Aligned LeRobot v2.1 and v3.0 camera feature paths and conversion audit metadata with robot configuration keys.
* Fixed episode discard handling so active and partially saved segmented episodes are removed cleanly.
* Decoupled segmented episode archive from H.264 transcoding so long recordings can finish without blocking the service response.
* Added single-task episode recording and save support when no subtask count is configured.
* Preserved numeric task IDs when dispatching recording commands from the UI.
* Enabled episode discard during active single-task and segmented recording flows.
* Renamed robot configuration camera keys to canonical ``cam_<side>_<part>`` names.
* Contributors: Taehyeong Kim

0.1.4 (2026-05-22)
------------------
* Added the shared two-process policy runtime with ``main-runtime`` and ``engine-process`` services.
* Refactored LeRobot and GR00T backends onto the shared runtime, replacing the backend-local inference server and control publisher split.
* Added schema-driven ``RobotClient`` runtime configuration for cameras, joint groups, sensor-backed state, and command publishers.
* Added action chunk buffering and command publishing through ``ActionChunkProcessor`` and ``RobotClient.publish_action``.
* Added LeRobot backend loading, IO mapping, preprocessing, prediction, and optimization modules for policy-container inference.
* Added GR00T N1.7 deployment support, camera mapping, smoke checks, and runtime tests.
* Added policy container Docker wiring, s6 service layout, SDK/runtime bind mounts, and checkpoint dropbox conventions.
* Added runtime architecture documentation, policy runtime contracts, fake robot publisher, and inference verification scripts.
* Fixed GR00T ``odometry`` action key routing to the configured ``mobile`` / ``/cmd_vel`` command topic.
* Changed the default Hugging Face model download path to the LeRobot policy checkpoint dropbox.
* Fixed URDF loading fallbacks for the 3D robot viewer.
* Added LeRobot and GR00T target backend selection for Hugging Face model downloads.
* Routed model download folder browsing to the selected policy checkpoint dropbox.
* Contributors: Dongyun Kim

0.1.3 (2026-05-22)
------------------
* Fixed VideoRecorder MJPEG pipe finalization so the last real camera frame is preserved without muxing a fake gray trailer frame.
* Removed ffmpeg ``+nobuffer`` from the recording pipe because it could drop the final MJPEG packet and leave MP4 frame counts one behind timestamp sidecars.
* Added regression coverage for recorder trailer handling and raw video/sidecar frame-count parity.
* Contributors: Taehyeong Kim

0.1.2 (2026-05-20)
------------------
* Optimized LeRobot video conversion by streaming selected MP4 frames directly into ffmpeg instead of writing temporary JPEG sequences.
* Reused synced-video cache entries with stronger frame-index, source-file, fps, resize, and rotation validation.
* Cached video statistics during streaming sync to avoid later random MP4 sampling when possible.
* Shared parsed episode data when converting LeRobot v2.1 and v3.0 together to avoid duplicate rosbag parsing.
* Added a fast path for single-episode LeRobot v3.0 video aggregation.
* Added timestamp-based replay segments in episode_info.json and restored them in replay data responses.
* Stopped creating robot_config.yaml when saving replay-only segment annotations unless an existing robot config is being updated.
* Simplified new recording episode_info.json metadata by removing unused recorder/transcoding bookkeeping fields.
* Added regression tests for streaming video sync frame counts, duplicate frames, resize/rotation, fallback behavior, and cache invalidation.
* Added regression tests for timestamp-based replay segment loading, legacy frame conversion, malformed segment skipping, and save behavior.
* Added Cyclo Manager shortcuts and navigation.
* Added light/dark theme controls and supporting UI styles.
* Fixed dataset conversion folder selection so nested paths such as Temp/<dataset> are preserved.
* Set Hugging Face upload/download folder browser defaults to /workspace.
* Added replay segment restore/save support backed by timestamp-based episode_info.json segments.
* Contributors: Taehyeong Kim

0.1.1 (2026-05-15)
------------------
* Stabilized VideoRecorder shutdown and resource lifecycle for repeated START/STOP recording.
* Hardened background transcode worker shutdown.
* Fixed LeRobot v3.0 aggregated video timing and frame-count validation.
* Fixed video_sync H.264 frame extraction by regenerating monotonic PTS.
* Added output-adjacent temporary disk controls for video sync.
* Corrected global statistics calculation and standard-deviation flooring for LeRobot normalization.
* Added regression tests for recorder resources, video sync, and v3.0 aggregation.
* Contributors: Taehyeong Kim

0.1.0 (2026-05-15)
------------------
* Initial open-source release of the Cyclo Intelligence policy backend workspace.
* Added policy backend, SDK, and runtime source layout for Cyclo Brain development.
* Initial open-source release of the Cyclo Intelligence data package.
* Added ROS 2 services and CLI tools for recording, conversion, dataset editing, visualization, and Hugging Face operations.
* Initial open-source release of the Cyclo Intelligence rosbag recorder service.
* Added ROS 2 services for preparing, starting, stopping, deleting, and finishing rosbag2 recordings.
* Initial open-source release of Cyclo Intelligence ROS 2 messages and services.
* Added interfaces for task commands, recording, conversion, dataset editing, training, inference, Hugging Face operations, and status reporting.
* Initial open-source release of the Cyclo Intelligence orchestrator package.
* Added ROS 2 orchestration for recording, inference, training, task commands, file browsing, and behavior tree workflows.
* Added service forwarding boundaries for cyclo_data-owned recording, conversion, editing, and Hugging Face operations.
* Initial open-source release of the Cyclo Intelligence web UI.
* Added pages and controls for recording, inference, training, dataset tools, and robot status monitoring.
* Added ROS bridge integration for orchestrator and cyclo_data services.
* Initial open-source release of shared Cyclo Intelligence utilities.
* Added robot configuration assets, schema helpers, URDF assets, and common IO helpers shared by runtime packages.
* Contributors: Dongyun Kim, Taehyeong Kim
