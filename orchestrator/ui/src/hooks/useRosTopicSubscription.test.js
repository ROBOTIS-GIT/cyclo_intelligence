import React from 'react';
import { act, renderHook } from '@testing-library/react';
import { Provider } from 'react-redux';
import { configureStore } from '@reduxjs/toolkit';
import ROSLIB from 'roslib';
import rosConnectionManager from '../utils/rosConnectionManager';
import taskReducer from '../features/tasks/taskSlice';
import editDatasetReducer, { acceptHFTransfer } from '../features/editDataset/editDatasetSlice';
import { InferencePhase, RecordPhase } from '../constants/taskPhases';
import { useRosTopicSubscription } from './useRosTopicSubscription';
import appStore from '../store/store';
import toast from 'react-hot-toast';
import PageType from '../constants/pageType';

jest.mock('roslib', () => ({ __esModule: true, default: { Topic: jest.fn() } }));
jest.mock('../utils/rosConnectionManager', () => ({
  __esModule: true, default: { getConnection: jest.fn().mockResolvedValue({}) },
}));
jest.mock('./useRosServiceCaller', () => ({
  useRosServiceCaller: () => ({ getRobotInfo: jest.fn() }),
}));
jest.mock('../store/store', () => ({
  __esModule: true, default: { getState: jest.fn(() => ({ tasks: { inferenceStatus: {} }, ui: {} })) },
}));
jest.mock('react-hot-toast', () => ({
  __esModule: true, default: { error: jest.fn(), success: jest.fn() },
}));

describe('Hub transfer subscriptions', () => {
  const active = {
    operation: 'download', status: 'Downloading', repo_id: 'org/model', local_path: '/models',
  };

  async function subscribe() {
    jest.clearAllMocks();
    rosConnectionManager.getConnection.mockResolvedValue({});
    const store = configureStore({
      reducer: { tasks: taskReducer, editDataset: editDatasetReducer, ros: () => ({ rosbridgeUrl: '' }) },
    });
    appStore.getState.mockImplementation(store.getState);
    const handlers = {};
    ROSLIB.Topic.mockImplementation(({ name }) => ({
      subscribe: (handler) => { handlers[name] = handler; }, unsubscribe: jest.fn(),
    }));
    const wrapper = ({ children }) => <Provider store={store}>{children}</Provider>;
    const { result } = renderHook(() => useRosTopicSubscription(), { wrapper });
    await act(async () => { await result.current.subscribeHFStatus(); });
    return {
      store, result, handlers,
      status: handlers['/huggingface/status'],
      progress: handlers['/huggingface/transfer_progress'],
      snapshot: () => store.getState().editDataset.hfTransfer,
    };
  }

  test.each(['Success', 'Failed'])('a legacy %s arriving first produces one notice', async (status) => {
    const hub = await subscribe();
    const terminal = { ...active, status, message: 'finished' };
    act(() => {
      hub.status(terminal);
      hub.progress({ job_id: 'one', state: terminal, repo_type: 'model' });
      hub.status(terminal);
      hub.progress({ job_id: 'one', state: terminal, repo_type: 'model' });
      hub.status({ status: 'Idle' });
    });
    expect(hub.snapshot()).toMatchObject({ job_id: 'one', status });
    expect(status === 'Success' ? toast.success : toast.error).toHaveBeenCalledTimes(1);
  });

  test('retry ignores stale, legacy and unscoped progress, including late failures', async () => {
    const hub = await subscribe();
    act(() => {
      hub.progress({ job_id: 'a', state: active, repo_type: 'model', total_bytes: 100 });
      hub.progress({ job_id: 'a', state: { status: 'Idle', operation: 'stop' } });
      hub.store.dispatch(acceptHFTransfer({ ...active, job_id: 'b' }));
      hub.status({ ...active, status: 'Success' });
      hub.progress({ job_id: 'a', state: { ...active, status: 'Failed' } });
      hub.progress({ state: active, transferred_bytes: 30 });
    });
    expect(hub.snapshot()).toMatchObject({ status: 'Downloading', job_id: 'b' });
    expect(hub.snapshot().transferred_bytes).toBeUndefined();
    expect(toast.error).not.toHaveBeenCalled();
    expect(toast.success).not.toHaveBeenCalled();
    act(() => hub.progress({ job_id: 'b', state: active, transferred_bytes: 42 }));
    expect(hub.snapshot().transferred_bytes).toBe(42);
    act(() => {
      hub.progress({ job_id: 'b', state: { ...active, status: 'Success' } });
      hub.progress({ job_id: 'a', state: active, transferred_bytes: 90 });
      hub.store.dispatch(acceptHFTransfer({ ...active, job_id: 'a' }));
    });
    expect(hub.snapshot()).toMatchObject({ job_id: 'b', status: 'Success' });
    expect(toast.success).toHaveBeenCalledTimes(1);
  });

  test('cleanup drops late callbacks and reconnect can restore a different transfer', async () => {
    const hub = await subscribe();
    act(() => {
      hub.status({ operation: 'upload', status: 'Uploading', progress_total: 7 });
    });
    expect(hub.snapshot().progress_total).toBe(7);
    act(() => hub.progress({ job_id: 'a', state: active }));
    act(() => hub.result.current.cleanup());
    act(() => hub.progress({ job_id: 'a', state: active }));
    expect(hub.snapshot()).toEqual({ status: 'Idle' });
    await act(async () => { await hub.result.current.subscribeHFStatus(); });
    act(() => hub.handlers['/huggingface/transfer_progress']({ job_id: 'b', state: active }));
    expect(hub.snapshot().job_id).toBe('b');
  });
});

describe('central inference status subscription', () => {
  let callback;
  let unsubscribe;
  beforeEach(() => {
    jest.useFakeTimers();
    jest.clearAllMocks();
    appStore.getState.mockReturnValue({ tasks: { inferenceStatus: {} }, ui: {} });
    rosConnectionManager.getConnection.mockResolvedValue({});
    unsubscribe = jest.fn();
    ROSLIB.Topic.mockImplementation(() => ({
      subscribe: (handler) => { callback = handler; }, unsubscribe,
    }));
  });
  afterEach(() => {
    jest.useRealTimers();
  });

  async function subscribe() {
    const store = configureStore({
      reducer: { tasks: taskReducer, ros: () => ({ rosbridgeUrl: '' }) },
    });
    const wrapper = ({ children }) => <Provider store={store}>{children}</Provider>;
    const hook = renderHook(() => useRosTopicSubscription(), { wrapper });
    await act(async () => { await hook.result.current.subscribeToInferenceStatus(); });
    return { store, ...hook };
  }

  test('receives full model state, expires silence, and recovers from a new snapshot', async () => {
    const { store, result } = await subscribe();
    const message = {
      inference_phase: InferencePhase.INFERENCING, status_known: true,
      runtime_state: 'running', model_path: '/models/act', policy_id: 'lerobot:act',
      publish_to_robot: true, source_id: 'backend', sequence: 1,
      observed_chunk_size: 15,
    };
    act(() => callback(message));
    expect(store.getState().tasks.inferenceStatus).toMatchObject({
      inferencePhase: InferencePhase.INFERENCING, topicReceived: true,
      runtimeState: 'running', loadedModelPath: '/models/act',
      loadedPolicyId: 'lerobot:act', publishToRobot: true,
      observedChunkSize: 15,
    });
    act(() => jest.advanceTimersByTime(8000));
    expect(store.getState().tasks.inferenceStatus).toMatchObject({
      topicReceived: false, runtimeState: 'unknown',
      inferencePhase: InferencePhase.INFERENCING, loadedModelPath: '/models/act',
    });
    act(() => callback({ ...message, sequence: 2 }));
    expect(store.getState().tasks.inferenceStatus.topicReceived).toBe(true);
    act(() => result.current.cleanup());
    expect(unsubscribe).toHaveBeenCalledTimes(1);
    expect(store.getState().tasks.inferenceStatus.topicReceived).toBe(false);
    expect(jest.getTimerCount()).toBe(0);
  });

  test('an unknown or old-format status cannot authorize inference', async () => {
    const { store } = await subscribe();
    act(() => callback({ inference_phase: InferencePhase.READY }));
    expect(store.getState().tasks.inferenceStatus.topicReceived).toBe(false);
    act(() => callback({
      inference_phase: InferencePhase.SYNCING, status_known: false,
      runtime_state: 'unknown', error: 'offline', source_id: 'backend', sequence: 1,
    }));
    expect(store.getState().tasks.inferenceStatus).toMatchObject({
      topicReceived: false, inferencePhase: InferencePhase.SYNCING, error: 'offline',
    });
  });

  test.each([
    'Waiting for model control: teleop',
    'Waiting for model control: controller_transition',
    'Waiting for the previous prediction to finish.',
    'Control unavailable: source_stale; START required.',
  ])('keeps paused guidance without an error toast: %s', async (error) => {
    const { store } = await subscribe();
    const message = {
      inference_phase: InferencePhase.PAUSED, status_known: true,
      runtime_state: 'paused', error,
    };
    act(() => callback(message));
    act(() => callback(message));
    expect(toast.error).not.toHaveBeenCalled();
    expect(store.getState().tasks.inferenceStatus).toMatchObject({
      inferencePhase: InferencePhase.PAUSED, runtimeState: 'paused',
      topicReceived: true, error,
    });
    // Guidance must not consume the dedup slot for a subsequent actual error.
    act(() => callback({ ...message, runtime_state: 'error' }));
    act(() => callback({ ...message, runtime_state: 'error' }));
    expect(toast.error).toHaveBeenCalledTimes(1);
    expect(toast.error).toHaveBeenLastCalledWith(error);
  });

  test.each([
    { runtime_state: 'error', error: 'Worker heartbeat lost' },
    { runtime_state: 'paused', error: 'Current-pose hold failed' },
    { runtime_state: 'paused', error: 'Automatic resume failed: stale observations; START required.' },
    { runtime_state: 'paused', status_known: false, error: 'Waiting for model control: teleop' },
    { runtime_state: 'paused', inference_phase: InferencePhase.SYNCING, error: 'Waiting for model control: teleop' },
    { runtime_state: undefined, error: 'Legacy inference failure' },
  ])('preserves and deduplicates failure toasts: %j', async (overrides) => {
    const { store } = await subscribe();
    const message = {
      inference_phase: InferencePhase.PAUSED, status_known: true, ...overrides,
    };
    act(() => callback(message));
    act(() => callback(message));
    expect(toast.error).toHaveBeenCalledTimes(1);
    expect(toast.error).toHaveBeenLastCalledWith(message.error);
    expect(store.getState().tasks.inferenceStatus.error).toBe(message.error);
    act(() => callback({ ...message, runtime_state: 'running', error: '' }));
    expect(store.getState().tasks.inferenceStatus.error).toBe('');
    act(() => callback(message));
    expect(toast.error).toHaveBeenCalledTimes(2);
  });

  test('recording status identifies its owner and disconnect invalidates it without clearing recording', async () => {
    const { store, result } = await subscribe();
    await act(async () => { await result.current.subscribeToRecordingStatus(); });
    act(() => callback({
      record_phase: RecordPhase.RECORDING, proceed_time: 10,
      task_info: { task_type: 'inference', task_name: 'inference' },
    }));
    expect(store.getState().tasks.recordStatus).toMatchObject({
      taskType: 'inference', recordPhase: RecordPhase.RECORDING,
      running: true, topicReceived: true,
    });
    act(() => result.current.cleanup());
    expect(store.getState().tasks.recordStatus).toMatchObject({
      taskType: 'inference', running: true, topicReceived: false,
    });
  });

  test.each([PageType.RECORD, PageType.INFERENCE])(
    'Record server settings hydrate while %s is selected', async (page) => {
      const { store, result } = await subscribe();
      appStore.getState.mockReturnValue({ tasks: { inferenceStatus: {} }, ui: { currentPage: page } });
      await act(async () => { await result.current.subscribeToRecordingStatus(); });
      act(() => callback({ record_phase: RecordPhase.READY, task_info: {
        task_type: 'record', task_num: '42', task_name: 'demo', task_instruction: ['record instruction'],
        subtask_instruction: ['pick', 'place'],
      } }));
      expect(store.getState().tasks.recordTaskInfo).toMatchObject({ taskNum: '42', taskName: 'demo' });
      expect(store.getState().tasks.plannedSubTasks).toEqual(['pick', 'place']);
    },
  );

  test('manual status ignores legacy inference messages', async () => {
    const { store, result } = await subscribe();
    await act(async () => { await result.current.subscribeToRecordingStatus(); });
    for (const inferred of [false, true, false]) {
      act(() => callback({ record_phase: RecordPhase.READY, task_info: {
        task_type: 'record', task_num: '42', task_name: 'demo', record_inference_mode: inferred,
      } }));
      expect(store.getState().tasks.recordStatus.recordingOrigin).toBe('manual');
    }
  });

  test('single-episode inference status does not replace the manual subtask draft', async () => {
    const { store, result } = await subscribe();
    appStore.getState.mockReturnValue({ tasks: { inferenceStatus: {} }, ui: { currentPage: PageType.RECORD } });
    await act(async () => { await result.current.subscribeToRecordingStatus(); });
    const manual = {
      task_type: 'record', task_num: '42', task_name: 'demo',
      task_instruction: ['manual instruction'], subtask_instruction: ['pick', 'place'],
    };
    act(() => callback({ record_phase: RecordPhase.READY, task_info: manual }));
    const draft = store.getState().tasks.recordTaskInfo;
    expect(store.getState().tasks.plannedSubTasks).toEqual(['pick', 'place']);
    act(() => callback({ record_phase: RecordPhase.RECORDING, task_info: {
      ...manual, task_num: '43', record_inference_mode: true, subtask_instruction: [],
    } }));
    expect(store.getState().tasks.recordTaskInfo).toEqual(draft);
    expect(store.getState().tasks.plannedSubTasks).toEqual(['pick', 'place']);
    expect(store.getState().tasks.recordStatus.taskInfo).toMatchObject({
      taskNum: '42', subtaskInstruction: ['pick', 'place'], recordInferenceMode: false,
    });
    act(() => callback({ record_phase: RecordPhase.READY, task_info: manual }));
    expect(store.getState().tasks.recordTaskInfo).toEqual(draft);
  });

  test.each([PageType.RECORD, PageType.INFERENCE])(
    'camera warnings resume on %s after Autonomy Studio without losing recording state', async (page) => {
      const { store, result } = await subscribe();
      await act(async () => { await result.current.subscribeToRecordingStatus(); });
      const message = {
        record_phase: RecordPhase.RECORDING, proceed_time: 10,
        task_info: { task_type: 'inference', task_name: 'inference' },
        camera_monitor_topics: ['/camera/image'], camera_monitor_status: [2],
      };
      appStore.getState.mockReturnValue({
        tasks: { inferenceStatus: {} }, ui: { currentPage: page },
      });
      act(() => callback(message));
      expect(toast.error).toHaveBeenCalledTimes(1);
      appStore.getState.mockReturnValue({
        tasks: { inferenceStatus: {} }, ui: { currentPage: PageType.AUTONOMY_STUDIO },
      });
      act(() => callback(message));
      expect(toast.error).toHaveBeenCalledTimes(1);
      expect(store.getState().tasks.recordStatus).toMatchObject({
        taskType: 'inference', running: true, topicReceived: true,
      });
      appStore.getState.mockReturnValue({
        tasks: { inferenceStatus: {} }, ui: { currentPage: page },
      });
      act(() => callback(message));
      expect(toast.error).toHaveBeenCalledTimes(2);
      expect(toast.error).toHaveBeenLastCalledWith(
        expect.stringContaining('/camera/image: Stalled'), { duration: 9000 },
      );
    },
  );

  test('pose status expires without clearing a pending return and recovers after restart', async () => {
    const { store, result } = await subscribe();
    await act(async () => { await result.current.subscribeToPoseStatus(); });
    act(() => callback({ data: JSON.stringify({
      robot_type: 'test', device_id: 'first', returning: true, connected: true, saved: true,
    }) }));
    expect(store.getState().tasks.robotPoseStatus.available).toBe(true);
    act(() => jest.advanceTimersByTime(2100));
    expect(store.getState().tasks.robotPoseStatus).toMatchObject({
      available: false, connected: false, returning: true,
    });
    act(() => callback({ data: JSON.stringify({
      robot_type: '', device_id: 'second', returning: false, connected: false, saved: false,
    }) }));
    expect(store.getState().tasks.robotPoseStatus).toMatchObject({
      available: true, device_id: 'second', saved: false, returning: false,
    });
    act(() => result.current.cleanup());
    expect(jest.getTimerCount()).toBe(0);
  });

  test('restores editable settings independently of the loaded model and page', async () => {
    const { store } = await subscribe();
    act(() => callback({
      inference_phase: InferencePhase.INFERENCING, status_known: true,
      runtime_state: 'running', model_path: '/models/running', policy_id: 'lerobot:act',
      source_id: 'backend', sequence: 1, has_task_info: true, task_info_revision: 2,
      task_info: {
        task_type: 'inference', policy_path: '/models/next', policy_id: 'lerobot:groot',
        inference_hz: 25, control_hz: 80, task_instruction: ['Pick the ball'],
      },
    }));
    expect(store.getState().tasks.inferenceTaskInfo).toMatchObject({
      policyPath: '/models/next', policyId: 'lerobot:groot', inferenceHz: 25, controlHz: 80,
    });
    expect(store.getState().tasks.inferenceStatus.loadedModelPath).toBe('/models/running');
    expect(store.getState().tasks.inferenceTaskInfoSync.dirty).toBe(false);
  });

  test('inference status does not retain obsolete recording-folder ownership', async () => {
    const { store } = await subscribe();
    expect(store.getState().tasks.inferenceStatus).not.toHaveProperty('recordingSessionId');
    const recording = store.getState().tasks.recordStatus;
    act(() => callback({
      inference_phase: InferencePhase.PAUSED, status_known: true, runtime_state: 'paused',
      source_id: 'backend', sequence: 1, task_info: { task_type: 'inference', task_num: 'old-folder' },
    }));
    expect(store.getState().tasks.inferenceStatus).not.toHaveProperty('recordingSessionId');
    expect(store.getState().tasks.recordStatus).toEqual(recording);
  });

  test('ignores stale inference snapshots and accepts a restarted source', async () => {
    const { store } = await subscribe();
    const status = { inference_phase: InferencePhase.PAUSED, status_known: true,
      runtime_state: 'paused', source_id: 'backend' };
    act(() => callback({ ...status, sequence: 2, model_path: '/current' }));
    expect(store.getState().tasks.inferenceStatus.loadedModelPath).toBe('/current');
    act(() => callback({ ...status, sequence: 1, model_path: '/stale' }));
    expect(store.getState().tasks.inferenceStatus.loadedModelPath).toBe('/current');
    act(() => callback({ ...status, source_id: 'restarted', sequence: 1, model_path: '' }));
    expect(store.getState().tasks.inferenceStatus.loadedModelPath).toBe('');
  });
});
