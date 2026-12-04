import reducer, {
  applyServerTaskInfo,
  markInferenceTaskInfoSyncSubmitted,
  markInferenceTaskInfoSyncSuccess,
  markLocalTaskInfoEdited,
  markTaskInfoSyncSuccess,
  persistRobotType,
  receiveServerRecordTaskInfo,
  receiveServerInferenceTaskInfo,
  resolveInitialRobotType,
  ROBOT_TYPE_STORAGE_KEY,
  ROBOT_TYPE_STATUS_GUARD_MS,
  selectInferenceTaskInfo,
  selectRecordTaskInfo,
  selectRobotType,
  setCameraRecordingMonitor,
  setInferenceMode,
  setInferenceStatus,
  setInferenceRecordingStatus,
  setInferenceTaskInfo,
  setRecordTaskInfo,
  setRecordingMonitor,
} from './taskSlice';
import {
  getInferenceTaskInfoKey,
  getRecordTaskInfoKey,
} from '../../utils/taskInfoSync';

test('unchanged inference recording heartbeat preserves selector identity', () => {
  const payload = { topicReceived: true, running: true, taskNum: '1' };
  const state = reducer(undefined, setInferenceRecordingStatus(payload));
  const repeated = reducer(state, setInferenceRecordingStatus({ ...payload }));
  expect(repeated).toBe(state);
  expect(repeated.inferenceRecordingStatus).toBe(state.inferenceRecordingStatus);
  const changed = reducer(repeated, setInferenceRecordingStatus({ running: false }));
  expect(changed.inferenceRecordingStatus).not.toBe(state.inferenceRecordingStatus);
  expect(changed.inferenceRecordingStatus.running).toBe(false);
});

test.each([true, false])('canonical Action Steps topic wins when it arrives before acknowledgement: %s', (topicFirst) => {
  let state = reducer(undefined, setInferenceTaskInfo({
    policyId: 'lerobot:diffusion', actionSteps: 5,
  }));
  state = reducer(state, markLocalTaskInfoEdited({ source: 'inference' }));
  const submitted = selectInferenceTaskInfo({ tasks: state });
  const snapshot = receiveServerInferenceTaskInfo({
    taskInfo: { ...submitted, actionSteps: 0 },
    sourceId: 'server', revision: 2, hasTaskInfo: true,
  });
  if (topicFirst) state = reducer(state, snapshot);
  state = reducer(state, markInferenceTaskInfoSyncSuccess({
    taskInfo: submitted, taskKey: getInferenceTaskInfoKey(submitted),
  }));
  state = reducer(state, snapshot);
  expect(state.inferenceTaskInfo.actionSteps).toBe(0);
  // New browsers receive the same central setting, without browser-local state.
  expect(reducer(undefined, snapshot).inferenceTaskInfo.actionSteps).toBe(0);
});

const makeStorage = (initial = {}) => {
  const values = { ...initial };
  return {
    getItem: jest.fn((key) => (
      Object.prototype.hasOwnProperty.call(values, key) ? values[key] : null
    )),
    setItem: jest.fn((key, value) => {
      values[key] = value;
    }),
    removeItem: jest.fn((key) => {
      delete values[key];
    }),
    values,
  };
};

describe('taskSlice task ownership', () => {
  const savedInference = {
    taskType: 'inference', policyId: 'lerobot:groot', serviceType: 'lerobot',
    policyPath: '/models/groot', taskInstruction: ['Pick the ball'],
    inferenceHz: 30, controlHz: 80, chunkAlignWindowS: 0.5,
    inferenceMode: 'robot', actionRequestMode: 'sync', recordInferenceMode: true,
    initialPoseSync: true, initialPoseSyncDurationS: 7,
    policyParameters: { temperature: 0.2 },
  };
  const settingsSnapshot = (taskInfo = savedInference, revision = 1, sourceId = 'server') => (
    receiveServerInferenceTaskInfo({ taskInfo, revision, sourceId, hasTaskInfo: true })
  );

  test('fresh browsers restore all settings without changing execution state or record identity', () => {
    for (let browser = 0; browser < 2; browser += 1) {
      let state = reducer(undefined, setRecordTaskInfo({ taskNum: '7', taskName: 'record' }));
      state = reducer(state, settingsSnapshot());
      expect(selectInferenceTaskInfo({ tasks: state })).toMatchObject(savedInference);
      expect(state.recordTaskInfo).toMatchObject({ taskNum: '7', taskName: 'record' });
      expect(state.inferenceStatus.loadedModelPath).toBe('');
      expect(state.inferenceTaskInfoSync.dirty).toBe(false);
    }
  });

  test('newer settings win over old snapshots and legacy recording inference echoes', () => {
    let state = reducer(undefined, settingsSnapshot());
    const newer = { ...savedInference, policyPath: '/models/next', inferenceHz: 20 };
    state = reducer(state, settingsSnapshot(newer, 2));
    state = reducer(state, settingsSnapshot(savedInference, 1));
    state = reducer(state, receiveServerRecordTaskInfo(savedInference));
    expect(selectInferenceTaskInfo({ tasks: state })).toMatchObject(newer);
    state = reducer(state, settingsSnapshot(savedInference, 1, 'restarted-server'));
    expect(selectInferenceTaskInfo({ tasks: state })).toMatchObject(savedInference);
  });

  test('snapshots protect incomplete local edits and a late ACK cannot clear a newer edit', () => {
    let state = reducer(undefined, settingsSnapshot());
    state = reducer(state, setInferenceTaskInfo({ inferenceHz: '' }));
    state = reducer(state, markLocalTaskInfoEdited({ source: 'inference' }));
    state = reducer(state, settingsSnapshot(savedInference, 2));
    state = reducer(state, markInferenceTaskInfoSyncSuccess({
      taskInfo: savedInference, taskKey: getInferenceTaskInfoKey(savedInference),
    }));
    expect(state.inferenceTaskInfo.inferenceHz).toBe('');
    expect(state.inferenceTaskInfoSync.dirty).toBe(true);
    state = reducer(state, setInferenceTaskInfo({ inferenceHz: 25 }));
    state = reducer(state, settingsSnapshot({ ...savedInference, inferenceHz: 25 }, 3));
    expect(state.inferenceTaskInfoSync.dirty).toBe(false);
  });

  test('empty server snapshot does not replace defaults with ROS zero values', () => {
    const state = reducer(undefined, receiveServerInferenceTaskInfo({
      sourceId: 'server', revision: 0, hasTaskInfo: false, taskInfo: null,
    }));
    expect(state.inferenceTaskInfo).toMatchObject({ controlHz: 100, inferenceHz: 15 });
    expect(state.inferenceTaskInfoSync.serverTaskInfo).toBeNull();
  });

  test('record status cannot replace the restored inference instruction or trigger a record save', () => {
    let state = reducer(undefined, receiveServerRecordTaskInfo({
      taskType: 'record', taskNum: '7', taskName: 'record', taskInstruction: ['Record prompt'],
    }));
    state = reducer(state, settingsSnapshot());
    expect(state.taskInfoSync.dirty).toBe(false);
    expect(selectRecordTaskInfo({ tasks: state }).taskInstruction).toEqual(['Record prompt']);
    state = reducer(state, receiveServerRecordTaskInfo({
      taskType: 'record', taskNum: '7', taskName: 'record', taskInstruction: ['Other recording'],
    }));
    expect(selectInferenceTaskInfo({ tasks: state }).taskInstruction).toEqual(['Pick the ball']);
    state = reducer(state, setInferenceTaskInfo({ taskInstruction: ['New inference'] }));
    expect(selectRecordTaskInfo({ tasks: state }).taskInstruction).toEqual(['Other recording']);
  });

  test('ignores older inference snapshots but accepts a restarted publisher', () => {
    const running = reducer(undefined, setInferenceStatus({
      sourceId: 'first', sequence: 5, runtimeState: 'running', topicReceived: true,
    }));
    const stale = reducer(running, setInferenceStatus({
      sourceId: 'first', sequence: 4, runtimeState: 'paused',
    }));
    expect(stale.inferenceStatus.runtimeState).toBe('running');
    const restarted = reducer(stale, setInferenceStatus({
      sourceId: 'second', sequence: 1, runtimeState: 'paused',
    }));
    expect(restarted.inferenceStatus.runtimeState).toBe('paused');
    const disconnected = reducer(restarted, setInferenceStatus({
      topicReceived: false, runtimeState: 'unknown',
    }));
    expect(disconnected.inferenceStatus.topicReceived).toBe(false);
  });
  test('defaults inference to simulation mode', () => {
    const state = reducer(undefined, { type: '@@INIT' });
    const inferenceInfo = selectInferenceTaskInfo({ tasks: state });

    expect(inferenceInfo.inferenceMode).toBe('simulation');
    expect(inferenceInfo.actionRequestMode).toBe('async');
    expect(inferenceInfo.accelerationMode).toBe('pytorch');
    expect(inferenceInfo.initialPoseSync).toBe(false);
    expect(inferenceInfo.initialPoseSyncDurationS).toBe(5.0);
  });

  test('sets inference mode without changing record identity', () => {
    const withRecordInfo = reducer(
      undefined,
      receiveServerRecordTaskInfo({
        taskNum: '7',
        taskName: 'record-task',
        taskType: 'record',
        taskInstruction: ['record prompt'],
      })
    );

    const next = reducer(withRecordInfo, setInferenceMode('robot'));

    expect(selectInferenceTaskInfo({ tasks: next }).inferenceMode).toBe('robot');
    expect(selectRecordTaskInfo({ tasks: next }).taskNum).toBe('7');
    expect(selectRecordTaskInfo({ tasks: next }).taskName).toBe('record-task');
  });

  test('record echo hydrates record identity, shared instruction, and segment plan', () => {
    const next = reducer(
      undefined,
      receiveServerRecordTaskInfo({
        taskNum: '11',
        taskName: 'task',
        taskType: 'record',
        taskInstruction: ['main'],
        subtaskInstruction: ['sub 1', 'sub 2', 'sub 3'],
      })
    );

    expect(selectRecordTaskInfo({ tasks: next }).taskNum).toBe('11');
    expect(selectRecordTaskInfo({ tasks: next }).taskInstruction).toEqual(['main']);
    expect(selectInferenceTaskInfo({ tasks: next }).taskInstruction).toEqual(['main']);
    expect(next.plannedCount).toBe(3);
    expect(next.plannedSubTasks).toEqual(['sub 1', 'sub 2', 'sub 3']);
    expect(next.slotToServerIdx).toEqual([-1, -1, -1]);
    expect(next.activeSlotIndex).toBe(0);
  });

  test('inference echo updates inference settings and shared instruction only', () => {
    const withRecordInfo = reducer(
      undefined,
      receiveServerRecordTaskInfo({
        taskNum: '7',
        taskName: 'record-task',
        taskType: 'record',
        taskInstruction: ['old prompt'],
        subtaskInstruction: ['record sub 1', 'record sub 2'],
      })
    );

    const next = reducer(
      withRecordInfo,
      receiveServerRecordTaskInfo({
        taskNum: '999',
        taskName: 'inference-task',
        taskType: 'inference',
        taskInstruction: ['new prompt'],
        subtaskInstruction: ['should not replace record subtasks'],
        serviceType: 'groot',
        actionRequestMode: 'sync',
      })
    );

    expect(selectRecordTaskInfo({ tasks: next }).taskNum).toBe('7');
    expect(selectRecordTaskInfo({ tasks: next }).taskName).toBe('record-task');
    expect(selectRecordTaskInfo({ tasks: next }).subtaskInstruction).toEqual([
      'record sub 1',
      'record sub 2',
    ]);
    expect(selectRecordTaskInfo({ tasks: next }).taskInstruction).toEqual(['new prompt']);
    expect(selectInferenceTaskInfo({ tasks: next }).serviceType).toBe('groot');
    expect(selectInferenceTaskInfo({ tasks: next }).actionRequestMode).toBe('sync');
    expect(next.plannedSubTasks).toEqual(['record sub 1', 'record sub 2']);
  });

  test('stale record echo does not revert an inference-owned instruction edit', () => {
    const baseRecordTaskInfo = {
      taskNum: '7',
      taskName: 'record-task',
      taskType: 'record',
      taskInstruction: ['old prompt'],
      subtaskInstruction: ['record sub'],
    };
    const withRecordInfo = reducer(
      undefined,
      receiveServerRecordTaskInfo(baseRecordTaskInfo)
    );
    const edited = reducer(
      reducer(
        withRecordInfo,
        setInferenceTaskInfo({ taskInstruction: ['new prompt'] })
      ),
      markLocalTaskInfoEdited({ source: 'inference' })
    );
    const submitted = reducer(edited, markInferenceTaskInfoSyncSubmitted());

    const next = reducer(
      submitted,
      receiveServerRecordTaskInfo(baseRecordTaskInfo)
    );

    expect(selectRecordTaskInfo({ tasks: next }).taskInstruction).toEqual(['new prompt']);
    expect(selectInferenceTaskInfo({ tasks: next }).taskInstruction).toEqual(['new prompt']);
    expect(next.inferenceTaskInfoSync.syncStatus).toBe('syncing');
  });

  test('stale inference echo does not revert an inference-owned instruction edit', () => {
    const oldInferenceTaskInfo = {
      taskType: 'inference',
      taskInstruction: ['old prompt'],
      policyPath: '/policy/old',
      serviceType: 'groot',
    };
    const withInferenceInfo = reducer(
      undefined,
      receiveServerRecordTaskInfo(oldInferenceTaskInfo)
    );
    const edited = reducer(
      reducer(
        withInferenceInfo,
        setInferenceTaskInfo({ taskInstruction: ['new prompt'] })
      ),
      markLocalTaskInfoEdited({ source: 'inference' })
    );

    const next = reducer(
      edited,
      receiveServerRecordTaskInfo(oldInferenceTaskInfo)
    );

    expect(selectInferenceTaskInfo({ tasks: next }).taskInstruction).toEqual([
      'new prompt',
    ]);
    expect(next.inferenceTaskInfoSync.dirty).toBe(true);
    expect(next.inferenceTaskInfoSync.syncStatus).toBe('pending');
  });

  test('matching inference echo accepts an inference-owned instruction edit', () => {
    const edited = reducer(
      reducer(
        undefined,
        setInferenceTaskInfo({
          taskInstruction: ['new prompt'],
          policyPath: '/policy/new',
          serviceType: 'groot',
        })
      ),
      markLocalTaskInfoEdited({ source: 'inference' })
    );

    const next = reducer(
      edited,
      receiveServerRecordTaskInfo({
        taskType: 'inference',
        taskInstruction: ['new prompt'],
        policyPath: '/policy/new',
        serviceType: 'groot',
      })
    );

    expect(selectInferenceTaskInfo({ tasks: next }).taskInstruction).toEqual([
      'new prompt',
    ]);
    expect(next.inferenceTaskInfoSync.dirty).toBe(false);
    expect(next.inferenceTaskInfoSync.syncStatus).toBe('synced');
  });

  test('successful inference sync marks local task info synced without echo', () => {
    const edited = reducer(
      reducer(
        undefined,
        setInferenceTaskInfo({
          taskInstruction: ['new prompt'],
          policyPath: '/policy/new',
          serviceType: 'groot',
        })
      ),
      markLocalTaskInfoEdited({ source: 'inference' })
    );
    const taskKey = getInferenceTaskInfoKey(selectInferenceTaskInfo({ tasks: edited }));

    const next = reducer(
      edited,
      markInferenceTaskInfoSyncSuccess({ taskKey })
    );

    expect(next.inferenceTaskInfoSync.dirty).toBe(false);
    expect(next.inferenceTaskInfoSync.syncStatus).toBe('synced');
    expect(next.inferenceTaskInfoSync.serverTaskKey).toBe(taskKey);
    expect(selectInferenceTaskInfo({ tasks: next }).taskInstruction).toEqual([
      'new prompt',
    ]);
  });

  test('stale inference echo after successful sync does not revert instruction', () => {
    const oldInferenceTaskInfo = {
      taskType: 'inference',
      taskInstruction: ['old prompt'],
      policyPath: '/policy/old',
      serviceType: 'groot',
    };
    const withInferenceInfo = reducer(
      undefined,
      receiveServerRecordTaskInfo(oldInferenceTaskInfo)
    );
    const edited = reducer(
      reducer(
        withInferenceInfo,
        setInferenceTaskInfo({
          taskInstruction: ['new prompt'],
          policyPath: '/policy/new',
          serviceType: 'groot',
        })
      ),
      markLocalTaskInfoEdited({ source: 'inference' })
    );
    const synced = reducer(
      edited,
      markInferenceTaskInfoSyncSuccess({
        taskKey: getInferenceTaskInfoKey(selectInferenceTaskInfo({ tasks: edited })),
      })
    );

    const next = reducer(
      synced,
      receiveServerRecordTaskInfo(oldInferenceTaskInfo)
    );

    expect(selectInferenceTaskInfo({ tasks: next }).taskInstruction).toEqual([
      'new prompt',
    ]);
    expect(selectInferenceTaskInfo({ tasks: next }).policyPath).toBe('/policy/new');
    expect(next.inferenceTaskInfoSync.syncStatus).toBe('synced');
  });

  test('new inference echo after successful sync can still update other tabs', () => {
    const oldInferenceTaskInfo = {
      taskType: 'inference',
      taskInstruction: ['old prompt'],
      policyPath: '/policy/old',
      serviceType: 'groot',
    };
    const withInferenceInfo = reducer(
      undefined,
      receiveServerRecordTaskInfo(oldInferenceTaskInfo)
    );
    const edited = reducer(
      reducer(
        withInferenceInfo,
        setInferenceTaskInfo({
          taskInstruction: ['new prompt'],
          policyPath: '/policy/new',
          serviceType: 'groot',
        })
      ),
      markLocalTaskInfoEdited({ source: 'inference' })
    );
    const synced = reducer(
      edited,
      markInferenceTaskInfoSyncSuccess({
        taskKey: getInferenceTaskInfoKey(selectInferenceTaskInfo({ tasks: edited })),
      })
    );

    const next = reducer(
      synced,
      receiveServerRecordTaskInfo({
        taskType: 'inference',
        taskInstruction: ['external prompt'],
        policyPath: '/policy/external',
        serviceType: 'groot',
      })
    );

    expect(selectInferenceTaskInfo({ tasks: next }).taskInstruction).toEqual([
      'external prompt',
    ]);
    expect(selectInferenceTaskInfo({ tasks: next }).policyPath).toBe('/policy/external');
    expect(next.inferenceTaskInfoSync.syncStatus).toBe('synced');
  });

  test('backend defaults do not overwrite blank inference timing edits', () => {
    const edited = reducer(
      reducer(
        undefined,
        setInferenceTaskInfo({
          taskInstruction: ['new prompt'],
          policyPath: '/policy/new',
          serviceType: 'groot',
          controlHz: '',
          inferenceHz: '',
          chunkAlignWindowS: '',
        })
      ),
      markLocalTaskInfoEdited({ source: 'inference' })
    );

    const next = reducer(
      edited,
      receiveServerRecordTaskInfo({
        taskType: 'inference',
        taskInstruction: ['new prompt'],
        policyPath: '/policy/new',
        serviceType: 'groot',
        controlHz: 100,
        inferenceHz: 15,
        chunkAlignWindowS: 0.3,
      })
    );

    expect(selectInferenceTaskInfo({ tasks: next })).toMatchObject({
      taskInstruction: ['new prompt'],
      controlHz: '',
      inferenceHz: '',
      chunkAlignWindowS: '',
    });
    expect(next.inferenceTaskInfoSync.dirty).toBe(true);
  });

  test('first stale record echo does not revert an inference-owned instruction edit', () => {
    const edited = reducer(
      reducer(
        undefined,
        setInferenceTaskInfo({ taskInstruction: ['new prompt'] })
      ),
      markLocalTaskInfoEdited({ source: 'inference' })
    );

    const next = reducer(
      edited,
      receiveServerRecordTaskInfo({
        taskNum: '7',
        taskName: 'record-task',
        taskType: 'record',
        taskInstruction: ['old prompt'],
        subtaskInstruction: ['record sub'],
      })
    );

    expect(selectRecordTaskInfo({ tasks: next }).taskNum).toBe('7');
    expect(selectRecordTaskInfo({ tasks: next }).taskInstruction).toEqual([
      'new prompt',
    ]);
    expect(selectInferenceTaskInfo({ tasks: next }).taskInstruction).toEqual([
      'new prompt',
    ]);
    expect(next.plannedSubTasks).toEqual(['record sub']);
  });

  test('stale inference echo does not revert a record-owned instruction edit', () => {
    const oldInferenceTaskInfo = {
      taskType: 'inference',
      taskInstruction: ['old prompt'],
      policyPath: '/policy/old',
      serviceType: 'groot',
    };
    const withInferenceInfo = reducer(
      undefined,
      receiveServerRecordTaskInfo(oldInferenceTaskInfo)
    );
    const edited = reducer(
      reducer(
        withInferenceInfo,
        setRecordTaskInfo({
          taskNum: '7',
          taskName: 'record-task',
          taskInstruction: ['record prompt'],
        })
      ),
      markLocalTaskInfoEdited({ source: 'record' })
    );

    const next = reducer(
      edited,
      receiveServerRecordTaskInfo(oldInferenceTaskInfo)
    );

    expect(selectRecordTaskInfo({ tasks: next }).taskInstruction).toEqual([
      'record prompt',
    ]);
    expect(selectInferenceTaskInfo({ tasks: next }).taskInstruction).toEqual([
      'record prompt',
    ]);
    expect(next.taskInfoSync.dirty).toBe(true);
  });

  test('record sync key ignores inference-only fields from server echo', () => {
    const local = reducer(
      reducer(
        undefined,
        setRecordTaskInfo({
          taskNum: '7',
          taskName: 'record-task',
          taskInstruction: ['prompt'],
          subtaskInstruction: ['sub'],
        })
      ),
      markTaskInfoSyncSuccess()
    );

    const next = reducer(
      local,
      receiveServerRecordTaskInfo({
        taskNum: '7',
        taskName: 'record-task',
        taskType: 'record',
        taskInstruction: ['prompt'],
        subtaskInstruction: ['sub'],
        serviceType: 'lerobot',
        inferenceMode: 'simulation',
        actionRequestMode: 'async',
        accelerationMode: 'pytorch',
      })
    );

    expect(next.taskInfoSync.syncStatus).toBe('synced');
    expect(next.taskInfoSync.dirty).toBe(false);
    expect(next.taskInfoSync.serverTaskKey).toBe(
      getRecordTaskInfoKey(selectRecordTaskInfo({ tasks: next }))
    );
  });

  test('new record echo can still update shared instruction after inference edit is synced', () => {
    const baseRecordTaskInfo = {
      taskNum: '7',
      taskName: 'record-task',
      taskType: 'record',
      taskInstruction: ['old prompt'],
      subtaskInstruction: ['record sub'],
    };
    const withRecordInfo = reducer(
      undefined,
      receiveServerRecordTaskInfo(baseRecordTaskInfo)
    );
    const edited = reducer(
      reducer(
        withRecordInfo,
        setInferenceTaskInfo({ taskInstruction: ['new prompt'] })
      ),
      markLocalTaskInfoEdited({ source: 'inference' })
    );
    const afterStaleEcho = reducer(
      edited,
      receiveServerRecordTaskInfo(baseRecordTaskInfo)
    );

    const synced = reducer(
      afterStaleEcho,
      receiveServerRecordTaskInfo({
        taskType: 'inference',
        taskInstruction: ['new prompt'],
      })
    );

    const next = reducer(
      synced,
      receiveServerRecordTaskInfo({
        ...baseRecordTaskInfo,
        taskInstruction: ['record page prompt'],
      })
    );

    expect(selectRecordTaskInfo({ tasks: next }).taskInstruction).toEqual([
      'record page prompt',
    ]);
    expect(selectInferenceTaskInfo({ tasks: next }).taskInstruction).toEqual([
      'record page prompt',
    ]);
  });

  test('inference echo queues record sync when shared instruction changes record payload', () => {
    const withRecordInfo = reducer(
      reducer(
        undefined,
        setRecordTaskInfo({
          taskNum: '7',
          taskName: 'record-task',
          taskInstruction: ['old prompt'],
          subtaskInstruction: ['record sub'],
        })
      ),
      markTaskInfoSyncSuccess()
    );
    const oldRecordTaskKey = getRecordTaskInfoKey(
      selectRecordTaskInfo({ tasks: withRecordInfo })
    );

    const next = reducer(
      withRecordInfo,
      receiveServerRecordTaskInfo({
        taskType: 'inference',
        taskInstruction: ['new prompt'],
        policyPath: '/policy/new',
        serviceType: 'groot',
      })
    );

    expect(selectRecordTaskInfo({ tasks: next }).taskInstruction).toEqual([
      'new prompt',
    ]);
    expect(selectInferenceTaskInfo({ tasks: next }).taskInstruction).toEqual([
      'new prompt',
    ]);
    expect(next.taskInfoSync.serverTaskKey).toBe(oldRecordTaskKey);
    expect(next.taskInfoSync.editBaseServerTaskKey).toBe(oldRecordTaskKey);
    expect(next.taskInfoSync.dirty).toBe(true);
    expect(next.taskInfoSync.conflict).toBe(false);
    expect(next.taskInfoSync.syncStatus).toBe('pending');
    expect(next.inferenceTaskInfoSync.syncStatus).toBe('synced');
  });
});

describe('taskSlice robot type session state', () => {
  test('restores robot type from tab session storage', () => {
    const storage = makeStorage({
      [ROBOT_TYPE_STORAGE_KEY]: ' ffw_sg2_rev2 ',
    });

    expect(resolveInitialRobotType(storage)).toBe('ffw_sg2_rev2');
  });

  test('persists and clears robot type', () => {
    const storage = makeStorage();

    persistRobotType(' ffw_sg2_rev2 ', storage);
    persistRobotType('', storage);

    expect(storage.setItem).toHaveBeenCalledWith(
      ROBOT_TYPE_STORAGE_KEY,
      'ffw_sg2_rev2'
    );
    expect(storage.removeItem).toHaveBeenCalledWith(ROBOT_TYPE_STORAGE_KEY);
  });

  test('user-selected robot type ignores stale status during guard window', () => {
    const selectedAtMs = 1000;
    const selected = reducer(
      undefined,
      selectRobotType({
        robotType: 'ffw_sg2_rev2',
        source: 'user',
        selectedAtMs,
      })
    );

    const staleStatus = reducer(
      selected,
      selectRobotType({
        robotType: 'ffw_sg2_rev1',
        source: 'status',
        receivedAtMs: selectedAtMs + 100,
      })
    );

    expect(staleStatus.robotType).toBe('ffw_sg2_rev2');
    expect(staleStatus.robotTypeStatusGuardUntilMs).toBe(
      selectedAtMs + ROBOT_TYPE_STATUS_GUARD_MS
    );
  });

  test('matching robot status clears user-selection guard', () => {
    const selectedAtMs = 1000;
    const selected = reducer(
      undefined,
      selectRobotType({
        robotType: 'ffw_sg2_rev2',
        source: 'user',
        selectedAtMs,
      })
    );

    const confirmed = reducer(
      selected,
      selectRobotType({
        robotType: 'ffw_sg2_rev2',
        source: 'status',
        receivedAtMs: selectedAtMs + 100,
      })
    );

    expect(confirmed.robotType).toBe('ffw_sg2_rev2');
    expect(confirmed.robotTypeStatusGuardUntilMs).toBe(0);
  });

  test('robot status can update after user-selection guard expires', () => {
    const selectedAtMs = 1000;
    const selected = reducer(
      undefined,
      selectRobotType({
        robotType: 'ffw_sg2_rev2',
        source: 'user',
        selectedAtMs,
      })
    );

    const laterStatus = reducer(
      selected,
      selectRobotType({
        robotType: 'ffw_sg2_rev1',
        source: 'status',
        receivedAtMs: selectedAtMs + ROBOT_TYPE_STATUS_GUARD_MS + 1,
      })
    );

    expect(laterStatus.robotType).toBe('ffw_sg2_rev1');
  });
});

describe('taskSlice recording progress', () => {
  test('resets saved segment progress when applying a server task', () => {
    const initial = reducer(undefined, { type: '@@INIT' });
    const serverTaskInfo = {
      taskNum: '2',
      taskName: 'new',
      taskInstruction: ['new main'],
      subtaskInstruction: ['new 1', 'new 2'],
    };
    const state = {
      ...initial,
      plannedSubTasks: ['old 1', 'old 2'],
      plannedCount: 2,
      slotToServerIdx: [0, 1],
      activeSlotIndex: 1,
      taskInfoSync: {
        ...initial.taskInfoSync,
        serverTaskKey: '2:new',
        serverTaskInfo,
      },
    };

    const next = reducer(state, applyServerTaskInfo());

    expect(next.plannedSubTasks).toEqual(['new 1', 'new 2']);
    expect(next.slotToServerIdx).toEqual([-1, -1]);
    expect(next.activeSlotIndex).toBe(0);
  });
});

describe('taskSlice recording monitor', () => {
  test('preserves camera monitor rows when rosbag monitor updates', () => {
    const initial = reducer(undefined, { type: '@@INIT' });
    const withCamera = reducer(
      initial,
      setCameraRecordingMonitor([
        {
          name: '/camera/image/compressed',
          cameraName: 'cam_left_head',
          rateHz: 30,
          baselineHz: 30,
          secondsSinceLast: 0,
          status: 0,
          source: 'camera',
        },
      ])
    );

    const next = reducer(
      withCamera,
      setRecordingMonitor({
        topics: [{ name: '/joint_states', rateHz: 100, baselineHz: 100, status: 0 }],
        totalReceived: 10,
        totalWritten: 8,
      })
    );

    expect(next.recordingMonitor.topics).toHaveLength(1);
    expect(next.recordingMonitor.cameraTopics).toHaveLength(1);
    expect(next.recordingMonitor.cameraTopics[0].cameraName).toBe('cam_left_head');
    expect(next.recordingMonitor.totalReceived).toBe(10);
    expect(next.recordingMonitor.totalWritten).toBe(8);
  });

  test('updates camera monitor rows independently', () => {
    const state = reducer(
      undefined,
      setRecordingMonitor({
        topics: [{ name: '/joint_states', rateHz: 100, baselineHz: 100, status: 0 }],
      })
    );

    const next = reducer(
      state,
      setCameraRecordingMonitor([
        {
          name: '/camera/image/compressed',
          cameraName: 'cam_right_wrist',
          rateHz: 0,
          baselineHz: 30,
          secondsSinceLast: 2.5,
          status: 2,
          source: 'camera',
        },
      ])
    );

    expect(next.recordingMonitor.topics).toHaveLength(1);
    expect(next.recordingMonitor.cameraTopics).toHaveLength(1);
    expect(next.recordingMonitor.cameraTopics[0].status).toBe(2);
  });
});
