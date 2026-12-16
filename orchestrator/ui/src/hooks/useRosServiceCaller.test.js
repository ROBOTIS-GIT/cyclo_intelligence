import React from 'react';
import { EventEmitter } from 'events';
import { act, renderHook, waitFor } from '@testing-library/react';
import { configureStore } from '@reduxjs/toolkit';
import { Provider } from 'react-redux';
import taskReducer, { setInferenceTaskInfo, setRecordTaskInfo, setRecordStatus } from '../features/tasks/taskSlice';
import rosConnectionManager from '../utils/rosConnectionManager';
import editDatasetReducer, { receiveHFTransfer } from '../features/editDataset/editDatasetSlice';
import {
  buildInitialPoseSyncTaskInfo,
  buildPolicySelectionTaskInfo,
  getRecordCommandServiceTimeoutMs,
  transformReplayDataResult,
  useRosServiceCaller,
} from './useRosServiceCaller';

describe('pose command connection lifetime', () => {
  let ros;
  let current;
  let store;

  beforeEach(() => {
    ros = Object.assign(new EventEmitter(), {
      isConnected: true, idCounter: 0, callOnConnection: jest.fn(),
    });
    current = ros;
    jest.spyOn(rosConnectionManager, 'getConnection').mockResolvedValue(ros);
    jest.spyOn(rosConnectionManager, 'getCurrentConnection').mockImplementation(() => current);
  });
  afterEach(() => jest.restoreAllMocks());

  function setup(taskContext) {
    store = configureStore({ reducer: {
      tasks: taskReducer,
      training: () => ({}), editDataset: editDatasetReducer, ui: () => ({}),
      ros: () => ({ rosbridgeUrl: 'ws://test' }),
    } });
    const wrapper = ({ children }) => <Provider store={store}>{children}</Provider>;
    return renderHook(() => useRosServiceCaller(taskContext), { wrapper }).result;
  }

  test.each(['download', 'upload', 'cancel'])('Hub %s rejects an unsuccessful service response', async (mode) => {
    const hook = setup();
    const request = hook.current.controlHfServer(mode, 'owner/name', 'model', '/models');
    await waitFor(() => expect(ros.callOnConnection).toHaveBeenCalled());
    const { id } = ros.callOnConnection.mock.calls[0][0];
    ros.emit(id, { result: true, values: { success: false, message: 'Worker busy' } });
    await expect(request).rejects.toThrow('Worker busy');
    expect(store.getState().editDataset.hfTransfer.status).toBe('Idle');
  });

  test.each(['download', 'upload'])('Hub %s is busy between acceptance and the first topic update', async (mode) => {
    const hook = setup();
    const request = hook.current.controlHfServer(mode, 'owner/name', 'model', '/models');
    await waitFor(() => expect(ros.callOnConnection).toHaveBeenCalled());
    const { id } = ros.callOnConnection.mock.calls[0][0];
    ros.emit(id, { result: true, values: { success: true, job_id: 'accepted' } });
    await request;
    expect(store.getState().editDataset.hfTransfer).toMatchObject({
      job_id: 'accepted', operation: mode, status: mode === 'download' ? 'Downloading' : 'Uploading',
      repo_type: 'model', repo_id: 'owner/name', local_path: '/models',
    });
  });

  test.each(['active', 'previous'])('Hub cancel response only clears the matching job: %s', async (jobId) => {
    const hook = setup();
    store.dispatch(receiveHFTransfer({ status: 'Downloading', job_id: 'active' }));
    const request = hook.current.controlHfServer('cancel', 'owner/name', 'model');
    await waitFor(() => expect(ros.callOnConnection).toHaveBeenCalled());
    const { id } = ros.callOnConnection.mock.calls[0][0];
    ros.emit(id, { result: true, values: { success: true, job_id: jobId } });
    await request;
    const transfer = store.getState().editDataset.hfTransfer;
    expect(transfer.job_id).toBe('active');
    expect(transfer.status).toBe(jobId === 'active' ? 'Idle' : 'Downloading');
  });

  test.each(['Success', 'Failed'])('Hub delayed acceptance cannot reopen a job after %s', async (status) => {
    const hook = setup();
    const request = hook.current.controlHfServer('download', 'owner/name', 'model', '/models');
    await waitFor(() => expect(ros.callOnConnection).toHaveBeenCalled());
    const { id } = ros.callOnConnection.mock.calls[0][0];
    store.dispatch(receiveHFTransfer({ status, job_id: 'fast' }));
    ros.emit(id, { result: true, values: { success: true, job_id: 'fast' } });
    await request;
    expect(store.getState().editDataset.hfTransfer.status).toBe(status);
  });

  test.each(['record', 'inference'])('explicit %s context binds autosync, but Prepare always uses Record', async (taskContext) => {
    const hook = setup(taskContext);
    for (const command of ['set_task_info', 'prepare_session']) {
      ros.callOnConnection.mockClear();
      const request = hook.current.sendRecordCommand(command);
      await waitFor(() => expect(ros.callOnConnection).toHaveBeenCalled());
      const payload = ros.callOnConnection.mock.calls[0][0];
      expect(payload.args.task_info.task_type).toBe(command === 'prepare_session' ? 'record' : taskContext);
      ros.emit(payload.id, { values: { success: true } });
      await expect(request).resolves.toEqual(expect.objectContaining({ success: true }));
    }
  });

  test.each(['start_inference', 'resume_inference'])('%s records only for the effective robot deploy mode', async (command) => {
    const hook = setup('inference');
    act(() => store.dispatch(setInferenceTaskInfo({ inferenceMode: 'robot', recordInferenceMode: true })));
    for (const mode of ['simulation', 'robot']) {
      ros.callOnConnection.mockClear();
      const request = hook.current.sendRecordCommand(command, { inferenceMode: mode });
      await waitFor(() => expect(ros.callOnConnection).toHaveBeenCalled());
      const payload = ros.callOnConnection.mock.calls[0][0];
      expect(payload.args.task_info.record_inference_mode).toBe(mode === 'robot');
      ros.emit(payload.id, { values: { success: true } });
      await request;
    }
    expect(store.getState().tasks.inferenceTaskInfo.recordInferenceMode).toBe(true);
  });

  test('Prepare uses current Record fields even when called from inference', async () => {
    const hook = setup('inference');
    act(() => {
      store.dispatch(setRecordTaskInfo({ taskNum: 'other-record', taskName: 'other' }));
      store.dispatch(setInferenceTaskInfo({
        taskInstruction: ['current instruction'],
        policyPath: '/models/current', inferenceHz: 23, controlHz: 60,
      }));
    });
    const request = hook.current.sendRecordCommand('prepare_session');
    await waitFor(() => expect(ros.callOnConnection).toHaveBeenCalled());
    const payload = ros.callOnConnection.mock.calls[0][0];
    expect(payload.args.task_info).toMatchObject({
      task_type: 'record', task_num: 'other-record', task_name: 'other', policy_path: '',
    });
    expect(ros.callOnConnection).toHaveBeenCalledTimes(1);
    ros.emit(payload.id, { values: { success: true } });
    await expect(request).resolves.toEqual(expect.objectContaining({ success: true }));
  });

  test.each(['finish', 'finish_episode'])('%s sends the exact episode, including zero', async (command) => {
    const hook = setup('record');
    const request = hook.current.sendRecordCommand(command, { fullEpisodeIndex: 0, segmentIndex: 2 });
    await waitFor(() => expect(ros.callOnConnection).toHaveBeenCalled());
    const payload = ros.callOnConnection.mock.calls[0][0];
    expect(payload.args.segment_index).toBe(2);
    expect(payload.args.task_info.task_type).toBe('record');
    expect(payload.args.task_info.tags).toContain('recording_full_episode_index:0');
    ros.emit(payload.id, { values: { success: true } });
    await request;
  });

  test.each(['stop_segment', 'finish', 'discard_episode', 'discard_segment'])(
    '%s always targets manual recording regardless of the inference checkbox', async (command) => {
      const hook = setup('record');
      for (const origin of ['manual', 'inference', 'manual']) {
        act(() => {
          store.dispatch(setInferenceTaskInfo({ recordInferenceMode: origin !== 'inference' }));
          store.dispatch(setRecordStatus({ recordingOrigin: origin }));
        });
        ros.callOnConnection.mockClear();
        const request = hook.current.sendRecordCommand(command, { fullEpisodeIndex: 0 });
        await waitFor(() => expect(ros.callOnConnection).toHaveBeenCalled());
        const payload = ros.callOnConnection.mock.calls[0][0];
        expect(payload.args.task_info.tags).toContain('recording_origin:manual');
        expect(payload.args.task_info.record_inference_mode).toBe(false);
        expect(payload.args.task_info.tags).toContain('recording_full_episode_index:0');
        ros.emit(payload.id, { values: { success: true } });
        await request;
      }
    },
  );

  test('accepts a response from the original live connection', async () => {
    const hook = setup();
    const request = hook.current.sendRobotPoseCommand(1, 'test_robot');
    await waitFor(() => expect(ros.callOnConnection).toHaveBeenCalled());
    const { id } = ros.callOnConnection.mock.calls[0][0];
    ros.emit(id, { values: { success: true } });
    await expect(request).resolves.toEqual(expect.objectContaining({ success: true }));
    expect(ros.listenerCount('close')).toBe(0);
  });

  test.each(['finish', 'finish_episode', 'discard_episode', 'cancel_segment'])(
    '%s ignores a stale inference session snapshot and targets manual settings', async (command) => {
      const hook = setup('record');
      act(() => {
        store.dispatch(setRecordTaskInfo({ taskNum: '42', taskName: 'manual', subtaskInstruction: ['pick', 'place'] }));
        store.dispatch(setRecordStatus({ recordingOrigin: 'inference', taskInfo: {
          taskNum: '43', taskName: 'inference-task', taskInstruction: ['main instruction'],
          subtaskInstruction: [], recordInferenceMode: true,
        } }));
      });
      const request = hook.current.sendRecordCommand(command, { fullEpisodeIndex: 7 });
      await waitFor(() => expect(ros.callOnConnection).toHaveBeenCalled());
      const payload = ros.callOnConnection.mock.calls[0][0];
      expect(payload.args.task_info).toMatchObject({
        task_num: '42', task_name: 'manual',
        subtask_instruction: ['pick', 'place'], record_inference_mode: false,
      });
      expect(payload.args.task_info.tags).toContain('recording_origin:manual');
      ros.emit(payload.id, { values: { success: true } });
      await request;
      expect(store.getState().tasks.recordTaskInfo.taskName).toBe('manual');
    },
  );

  test('review sends an identity-checked delete instead of the bulk delete mode', async () => {
    const hook = setup();
    const request = hook.current.sendEditDatasetCommand('delete_reviewed', {
      deleteTaskDir: '/task', deleteEpisodeNums: [1], expectedEpisodeRevision: 'reviewed-revision',
    });
    await waitFor(() => expect(ros.callOnConnection).toHaveBeenCalled());
    const payload = ros.callOnConnection.mock.calls[0][0];
    expect(payload.args).toMatchObject({
      mode: 2, delete_task_dir: '/task', delete_episode_num: [1],
      expected_episode_revision: 'reviewed-revision', delete_compact: true,
    });
    ros.emit(payload.id, { values: { success: true } });
    await request;
  });

  test.each(['set_task_info', 'prepare_session', 'start_record', 'start_segment'])(
    '%s disables the removed license option even with legacy settings', async (command) => {
      const hook = setup('record');
      act(() => store.dispatch(setRecordTaskInfo({ includeRobotisLicense: true })));
      const request = hook.current.sendRecordCommand(command);
      await waitFor(() => expect(ros.callOnConnection).toHaveBeenCalled());
      const payload = ros.callOnConnection.mock.calls[0][0];
      expect(payload.args.task_info.include_robotis_license).toBe(false);
      ros.emit(payload.id, { values: { success: true } });
      await request;
    },
  );

  test.each(['start_record', 'start_segment', 'stop_segment', 'cancel_segment', 'finish_episode', 'discard_episode'])(
    '%s always sends Record configuration from an inference controller', async (command) => {
      const hook = setup('inference');
      act(() => {
        store.dispatch(setRecordTaskInfo({ taskNum: '42', taskName: 'record-task' }));
        store.dispatch(setInferenceTaskInfo({ policyPath: '/models/other' }));
      });
      const request = hook.current.sendRecordCommand(command);
      await waitFor(() => expect(ros.callOnConnection).toHaveBeenCalled());
      const payload = ros.callOnConnection.mock.calls[0][0];
      expect(payload.args.task_info).toMatchObject({ task_type: 'record', task_num: '42', task_name: 'record-task', policy_path: '' });
      ros.emit(payload.id, { values: { success: true } });
      await request;
    },
  );

  test('obsolete inference folder selection is not a UI command', async () => {
    const hook = setup();
    await expect(hook.current.sendRecordCommand('set_inference_record_folder'))
      .rejects.toThrow('Unknown command');
    expect(ros.callOnConnection).not.toHaveBeenCalled();
  });

  test.each([2, 4])('sends duration for pose command %i', async (command) => {
    const hook = setup();
    const request = hook.current.sendRobotPoseCommand(command, 'test_robot', 8.5);
    await waitFor(() => expect(ros.callOnConnection).toHaveBeenCalled());
    const payload = ros.callOnConnection.mock.calls[0][0];
    expect(payload.args).toEqual({ command, robot_type: 'test_robot', duration_s: 8.5 });
    ros.emit(payload.id, { values: { success: true } });
    await expect(request).resolves.toEqual(expect.objectContaining({ success: true }));
  });

  test('cancels immediately on close and ignores a delayed response', async () => {
    const hook = setup();
    const request = hook.current.sendRobotPoseCommand(3, 'test_robot');
    await waitFor(() => expect(ros.callOnConnection).toHaveBeenCalled());
    const { id } = ros.callOnConnection.mock.calls[0][0];
    current = null;
    ros.emit('close');
    await expect(request).resolves.toBeNull();
    current = { isConnected: true };
    ros.emit(id, { values: { success: true } });
    expect(ros.listenerCount(id)).toBe(0);
    expect(ros.listenerCount('close')).toBe(0);
  });

  test.each([true, false])('ignores a replaced connection response, success=%s', async (success) => {
    const hook = setup();
    const request = hook.current.sendRobotPoseCommand(3, 'test_robot');
    await waitFor(() => expect(ros.callOnConnection).toHaveBeenCalled());
    const { id } = ros.callOnConnection.mock.calls[0][0];
    current = { isConnected: true };
    ros.emit(id, { result: success, values: { success, message: 'old result' } });
    await expect(request).resolves.toBeNull();
  });
});

describe('buildPolicySelectionTaskInfo', () => {
  test('serializes policy id and stable parameter JSON for TaskInfo', () => {
    expect(buildPolicySelectionTaskInfo({
      policyId: 'sample:base',
      policyParameters: { z: true, gain: 0.5 },
    })).toEqual({
      policy_id: 'sample:base',
      policy_parameters_json: '{"gain":0.5,"z":true}',
    });
  });

  test('uses legacy-compatible empty defaults', () => {
    expect(buildPolicySelectionTaskInfo()).toEqual({
      policy_id: '',
      policy_parameters_json: '{}',
    });
  });
});

describe('buildInitialPoseSyncTaskInfo', () => {
  test('converts UI settings to ROS task info fields', () => {
    expect(buildInitialPoseSyncTaskInfo({
      initialPoseSync: true,
      initialPoseSyncDurationS: 7.5,
    })).toEqual({
      initial_pose_sync: true,
      initial_pose_sync_duration_s: 7.5,
    });
  });

  test('uses safe defaults for legacy UI state', () => {
    expect(buildInitialPoseSyncTaskInfo()).toEqual({
      initial_pose_sync: false,
      initial_pose_sync_duration_s: 5.0,
    });
  });
});

describe('getRecordCommandServiceTimeoutMs', () => {
  test('does not time out recording save commands', () => {
    expect(getRecordCommandServiceTimeoutMs('stop_segment')).toBe(0);
    expect(getRecordCommandServiceTimeoutMs('finish_episode')).toBe(0);
  });

  test('keeps shorter defaults for non-save commands', () => {
    expect(getRecordCommandServiceTimeoutMs('refresh_topics')).toBe(10000);
    expect(getRecordCommandServiceTimeoutMs('start_inference')).toBe(30000);
  });

  test('allows callers to override the service timeout', () => {
    expect(getRecordCommandServiceTimeoutMs('stop_segment', {
      serviceTimeoutMs: 45000,
    })).toBe(45000);
  });
});

describe('transformReplayDataResult', () => {
  test('preserves replay robot metadata for the 3D viewer', () => {
    const result = transformReplayDataResult(
      {
        success: true,
        robot_type: 'ffw_sh5_rev1',
        episode_revision: 'abc-123',
        urdf_path: '/workspace/robot_configs/urdf/ffw_sh5_follower.urdf',
        end_effector_links: ['tool0'],
      },
      '/workspace/rosbag2/sh5/0'
    );

    expect(result.robot_type).toBe('ffw_sh5_rev1');
    expect(result.episode_revision).toBe('abc-123');
    expect(result.urdf_path).toBe(
      '/workspace/robot_configs/urdf/ffw_sh5_follower.urdf'
    );
    expect(result.end_effector_links).toEqual(['tool0']);
    expect(result.bag_path).toBe('/workspace/rosbag2/sh5/0');
  });
});
