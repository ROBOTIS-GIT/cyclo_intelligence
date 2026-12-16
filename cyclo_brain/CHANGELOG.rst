^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Changelog for package cyclo_brain
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

1.6.2 (2026-12-16)
------------------
* Distinguished Worker description and policy loading failures, including missing replies, transport errors and rejected requests.
* Logged why inference paused and whether automatic resume was pending, accepted or cancelled.
* Contributors: Taehyeong Kim

1.6.1 (2026-12-16)
------------------
* None

1.6.0 (2026-12-15)
------------------
* Pause model execution on teleop handoff and resume eligible sessions using fresh observations instead of queued actions.
* Install the pinned Zenoh ROS 2 SDK in inference images without requiring a host SDK checkout.
* Pin the LeRobot Worker source to the merged revision of lerobot-cyclo on main.
* Contributors: Taehyeong Kim

1.5.1 (2026-11-16)
------------------
* Updated saved-pose regression coverage to use W1 and W2 robot configurations.
* Contributors: Taehyeong Kim

1.5.0 (2026-11-16)
------------------
* Separated robot command execution into the central Policy Runtime and model computation into manifest-discovered Worker Engines.
* Added ABot-M0, LingBot-VLA, and RLDX inference adapters and native training entrypoints with channel selection and checkpoint metadata.
* Added execution-context contracts, named observation mapping, action-step limits, model chunk reporting, and fail-closed action publication handling.
* Added saved joint poses and configurable return duration, independent of model unload, alongside Slow Start and retryable hold handling.
* Centralized LeRobot dependency profiles outside the upstream submodule and retained the Jetson-specific installation path.
* Replaced Worker image pulls with source builds and guarded maintenance in CLI/UI. Existing image names remain local build tags, not a promise of published Worker artifacts.
* Removed multi-task DiT from Cyclo's supported policy catalog.

1.4.5 (2026-11-09)
------------------
* None

1.4.4 (2026-11-02)
------------------
* None

1.4.3 (2026-10-29)
------------------
* Removed the inherited CUDA compatibility-library directory from the ARM64 LeRobot image library search path so the NVIDIA runtime can supply the host driver.
* Updated LeRobot image support to ``robotis/lerobot-zenoh:1.4.2``; GR00T remains at ``robotis/groot-zenoh:1.3.5``.
* Contributors: Taehyeong Kim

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
* Applied LOAD-time ``control_hz``, ``inference_hz``, and ``chunk_align_window_s`` values to the shared LeRobot and GR00T ``ActionChunkProcessor`` runtime.
* Preserved policy-container environment and ``100 / 15 / 0.3`` defaults for missing or invalid timing values, with effective settings reported in runtime logs.
* Kept the Robot Client SDK inference service definition synchronized with the ROS interface and added schema parity coverage.
* Added Initial Pose Sync using the same 5-second action request timeout as normal inference.
* Required complete joint positions newer than one second before sync or interruption hold commands, with ``INITIAL_POSE_SYNC_STATE_MAX_AGE_S`` available as a runtime override.
* Made sync interruption hold failures retryable and blocked pause, stop, unload, and client teardown until a hold succeeds.
* Pinned the GR00T AMD64 ONNX stack to NumPy 1.26.4-compatible dependencies for reproducible OpenCV imports.
* Updated policy image support to ``robotis/lerobot-zenoh:1.4.1`` and ``robotis/groot-zenoh:1.3.5``.
* Contributors: Taehyeong Kim

1.3.0 (2026-08-14)
------------------
* Updated the LeRobot fork to 0.6.1 and added MolmoAct2, VLA-JEPA, and FastWAM inference dependencies on AMD64 and ARM64.
* Added AI Worker scene and wrist camera aliases for LeRobot policy input mapping.
* Added the default continuous MolmoAct2 inference action mode.
* Added FastWAM CPU-first loading, selective GPU offload, proprioception adaptation, and instruction-aware prompt-context refresh.
* Updated LeRobot training integration for ``env_eval_freq`` and ``gaussian_actor``.
* Included VLA-JEPA mixed-camera-size preprocessing and ``qwen_lr`` configuration support from the LeRobot fork.
* Updated LeRobot image support to ``robotis/lerobot-zenoh:1.4.0``; GR00T remains at ``robotis/groot-zenoh:1.3.4``.
* Contributors: Dawit Chun, Taehyeong Kim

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
* Switched robot installs to an SSD-backed bind mount at ``~/cyclo_intelligence`` with installer-managed ``/etc/fstab`` entries.
* Moved Cyclo UI, rosbridge, replay data, web video, and supervisor API defaults to ``7080``, ``7090``, ``7082``, ``7085``, and ``7100``.
* Updated image support to ``robotis/cyclo-intelligence:1.1.5``.
* Contributors: Taehyeong Kim

1.1.4 (2026-07-07)
------------------
* Added installer-managed SSD checkout layout for ROBOTIS robot PCs and simplified container storage to repo-local workspace mounts.
* Standardized container ``/root/.bashrc`` ROS/Zenoh defaults for Cyclo, LeRobot, and GR00T images.
* Updated image support to ``robotis/cyclo-intelligence:1.1.4``, ``robotis/lerobot-zenoh:1.3.2``, and ``robotis/groot-zenoh:1.3.4``.
* Contributors: Taehyeong Kim

1.1.3 (2026-07-07)
------------------
* Updated Cyclo release metadata to 1.1.3.
* Contributors: Taehyeong Kim

1.1.2 (2026-07-06)
------------------
* Moved policy container ROS/Zenoh runtime configuration to ``/root/.bashrc`` and removed redundant Compose environment overrides.
* Contributors: Taehyeong Kim

1.1.1 (2026-07-03)
------------------
* Updated Cyclo release metadata to 1.1.1.
* Contributors: Taehyeong Kim

1.1.0 (2026-07-01)
------------------
* Added shared ROS/Zenoh runtime environment sourcing for policy containers.
* Updated policy image support to ``robotis/lerobot-zenoh:1.3.1`` and ``robotis/groot-zenoh:1.3.3``.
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
* Updated the Isaac-GR00T submodule to include Cyclo GR00T modality configuration examples.
* Scoped GR00T Blackwell flash-attn source builds to sm_120 with single-job defaults for safer amd64 image validation.
* Contributors: Taehyeong Kim

0.2.0 (2026-06-25)
------------------
* None

0.1.16 (2026-06-23)
-------------------
* Documented the externally managed Zenoh router flow for policy-runtime integration.
* Contributors: Taehyeong Kim

0.1.15 (2026-06-22)
-------------------
* Added async/sync action request modes with updated buffer refill behavior for the shared policy runtime.
* Added GR00T TensorRT DiT acceleration selection, synthetic observation-based engine preparation, and model-local engine reuse.
* Updated GR00T policy image support to ``robotis/groot-zenoh:1.3.2``.
* Contributors: Taehyeong Kim

0.1.14 (2026-06-17)
-------------------
* None

0.1.13 (2026-06-11)
-------------------
* Restored the shared policy runtime architecture around ``main-runtime`` and ``engine-process`` services for LeRobot and GR00T.
* Added simulation-safe action handling so empty action buffers stop publishing stale robot commands.
* Standardized LeRobot and GR00T camera/model IO mapping around dataset keys, including legacy camera aliases.
* Switched policy submodules to ROBOTIS forks, updated LeRobot and GR00T image support to ``robotis/lerobot-zenoh:1.3.0`` and ``robotis/groot-zenoh:1.3.0``, and removed parent-side GR00T training wrappers.
* Fixed amd64 LeRobot and GR00T policy image builds for Blackwell-capable training smoke validation.
* Contributors: Dongyun Kim

0.1.12 (2026-06-05)
-------------------
* Flushed pending policy action chunks on inference stop in LeRobot and GR00T control publishers.
* Contributors: Seongwoo Kim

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
* Updated LeRobot and GR00T policy container runtimes for behavior tree inference workflows.
* Added backend-specific s6 service status reporting for inference and control publisher processes.
* Improved GR00T TensorRT engine build safety and behavior tree inference lifecycle handling.
* Updated action chunk processing and policy runtime wiring for synchronized SendCommand execution.
* Contributors: Taehyeong Kim, Seongwoo Kim

0.1.5 (2026-05-26)
------------------
* Updated LeRobot and GR00T policy IO mapping to use canonical ``cam_<side>_<part>`` camera names.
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
* Contributors: Dongyun Kim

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
* Initial open-source release of the Cyclo Intelligence policy backend workspace.
* Added policy backend, SDK, and runtime source layout for Cyclo Brain development.
* Contributors: Dongyun Kim
