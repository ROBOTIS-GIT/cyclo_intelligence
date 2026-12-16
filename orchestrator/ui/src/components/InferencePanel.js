// Copyright 2025 ROBOTIS CO., LTD.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Author: Kiwoong Park

import React, { useState, useEffect, useCallback, useMemo, useRef } from 'react';
import { shallowEqual, useSelector, useDispatch } from 'react-redux';
import clsx from 'clsx';
import toast from 'react-hot-toast';
import {
  MdFolderOpen,
  MdHourglassEmpty,
  MdInfoOutline,
  MdPrecisionManufacturing,
  MdSync,
  MdViewInAr,
  MdWarningAmber,
} from 'react-icons/md';
import FileBrowserModal from './FileBrowserModal';
import InferenceModelSelector from './InferenceModelSelector';
import PolicyParameterFields from './PolicyParameterFields';
import SavedPoseControlPanel from './SavedPoseControlPanel';
import PolicyBackendControl from './PolicyBackendControl';
import TrtEngineControl from './TrtEngineControl';
import Tooltip from './Tooltip';
import { InferencePhase } from '../constants/taskPhases';
import { DEFAULT_PATHS } from '../constants/paths';
import {
  markLocalTaskInfoEdited,
  markInferenceTaskInfoSyncFailed,
  markInferenceTaskInfoSyncing,
  markInferenceTaskInfoSyncPending,
  markInferenceTaskInfoSyncSuccess,
  selectInferenceTaskInfo,
  setInferenceMode,
  setInferenceTaskInfo,
} from '../features/tasks/taskSlice';
import { useRosServiceCaller } from '../hooks/useRosServiceCaller';
import { findPolicy, usePolicyCatalog } from '../contexts/PolicyCatalogContext';
import { getInferenceTaskInfoKey } from '../utils/taskInfoSync';
import {
  getInferenceTimingWarnings,
  hasIncompleteInferenceTiming,
} from '../utils/inferenceTiming';

const AUTO_SYNC_DELAY_MS = 700;

const InferencePanel = ({ embedded = false, isActive = true }) => {
  const dispatch = useDispatch();

  const info = useSelector(selectInferenceTaskInfo, shallowEqual);
  const taskInfoSync = useSelector((state) => state.tasks.inferenceTaskInfoSync);
  const robotType = useSelector((state) => state.tasks.robotType);
  const inferenceStatus = useSelector((state) => state.tasks.inferenceStatus);
  const poseReturning = useSelector((state) => Boolean(state.tasks.robotPoseStatus?.returning));
  const { catalog, status: catalogStatus, error: catalogError, retry: retryCatalog } = usePolicyCatalog();
  const selectedPolicy = findPolicy(
    catalog,
    info.policyId,
    info.serviceType,
    info.policyType
  );
  const selectedRuntime = selectedPolicy?.runtime;
  const showInstruction = Boolean(selectedPolicy?.requires_instruction);

  const [showPolicyBrowser, setShowPolicyBrowser] = useState(false);

  // InferencePage's lock — only the inference-side phase matters here.
  // Record phase is the InfoPanel's concern (D18, plan record-zippy-sunrise).
  const isTaskRunning = inferenceStatus.inferencePhase !== InferencePhase.READY;
  const isInferencing =
    inferenceStatus.inferencePhase === InferencePhase.INFERENCING;
  const inferenceMode = info.inferenceMode || 'simulation';
  const isRobotMode = inferenceMode === 'robot';
  const actionRequestMode =
    String(info.actionRequestMode || '').trim().toLowerCase() === 'sync'
      ? 'sync'
      : 'async';
  const isTensorRtEnabled = info.accelerationMode === 'tensorrt_dit';
  const isTensorRtCapable = selectedRuntime?.capabilities?.operations?.includes('groot_trt');
  const actionRequestModes = selectedRuntime?.capabilities?.action_request_modes || [];
  const initialPoseSyncEnabled = Boolean(info.initialPoseSync);
  const timingInputIncomplete = hasIncompleteInferenceTiming(info);
  const timingWarnings = getInferenceTimingWarnings({
    inferenceHz: info.inferenceHz,
    controlHz: info.controlHz,
  });
  const trtTaskInstruction = (info.taskInstruction?.[0] || '').trim();
  const isModeSwitchLocked =
    inferenceStatus.inferencePhase === InferencePhase.LOADING;
  const isModelActive = [
    InferencePhase.INFERENCING,
    InferencePhase.PAUSED,
    InferencePhase.SYNCING,
  ].includes(inferenceStatus.inferencePhase);
  const disabled = isTaskRunning || catalogStatus !== 'ready' || !selectedPolicy;
  const actionStepsSupported = selectedPolicy?.execution_mode === 'chunk';
  const actionStepsHelp = selectedPolicy?.execution_mode === 'step'
    ? 'This policy manages its own action queue. Only All is supported.'
    : !actionStepsSupported
      ? 'Action Steps support is unknown. Refresh the policy catalog before selecting a count.'
      : 'Choose how many actions to use from each prediction after alignment. Leave empty for All. Max shows the latest model chunk length after Start, not the selected count. Changes apply on Start; alignment may leave fewer actions.';
  const canEditActionSteps = catalogStatus === 'ready' && actionStepsSupported
    && [InferencePhase.READY, InferencePhase.PAUSED].includes(inferenceStatus.inferencePhase);
  const observedChunkSize = inferenceStatus.observedChunkSize;
  const hasObservedChunk = actionStepsSupported && inferenceStatus.topicReceived && isModelActive
    && selectedPolicy?.policy_id === inferenceStatus.loadedPolicyId
    && Boolean(info.policyPath)
    && info.policyPath.replace(/\/+$/, '') === (inferenceStatus.loadedModelPath || '').replace(/\/+$/, '')
    && Number.isInteger(observedChunkSize) && observedChunkSize > 0;
  const [isEditable, setIsEditable] = useState(!disabled);
  const [isUpdatingInstruction, setIsUpdatingInstruction] = useState(false);
  const syncGenerationRef = useRef(0);
  const syncTimerRef = useRef(null);

  const { sendRecordCommand } = useRosServiceCaller('inference');
  const inferenceRecording = useSelector((state) => state.tasks.inferenceRecordingStatus);

  const handleChange = useCallback(
    (field, value) => {
      // taskInstruction stays editable while inference is running so a
      // multi-task language-conditioned policy can be re-conditioned via
      // the "Update Task Instruction" button below.
      if (field === 'actionSteps') {
        if (!canEditActionSteps) return;
      } else if (field !== 'taskInstruction' && !isEditable) return;
      dispatch(setInferenceTaskInfo({ [field]: value }));
      dispatch(markLocalTaskInfoEdited({ source: 'inference' }));
    },
    [isEditable, canEditActionSteps, dispatch]
  );

  const taskSyncKey = useMemo(
    () => getInferenceTaskInfoKey(info),
    [info]
  );
  const taskInfoRef = useRef(info);
  useEffect(() => { taskInfoRef.current = info; }, [info]);

  useEffect(
    () => () => {
      if (syncTimerRef.current) {
        clearTimeout(syncTimerRef.current);
      }
    },
    []
  );

  useEffect(() => {
    if (syncTimerRef.current) {
      clearTimeout(syncTimerRef.current);
      syncTimerRef.current = null;
    }

    if (taskInfoSync.conflict) {
      return;
    }

    if (!taskInfoSync.dirty) {
      return;
    }

    // Keep an input blank while the user is replacing its value. Sending an
    // incomplete uint16 field would make the backend echo its default and
    // overwrite the in-progress edit.
    if (timingInputIncomplete) {
      return;
    }

    const generation = syncGenerationRef.current + 1;
    syncGenerationRef.current = generation;
    const submittedTaskKey = taskSyncKey;
    // Status updates rebuild the selector result but must not restart the debounce.
    const submittedTaskInfo = taskInfoRef.current;
    dispatch(markInferenceTaskInfoSyncPending());

    syncTimerRef.current = setTimeout(async () => {
      dispatch(markInferenceTaskInfoSyncing());
      try {
        const result = await sendRecordCommand('set_task_info', {
          autofillEmptyTaskFields: false,
        });
        if (syncGenerationRef.current !== generation) return;
        if (result && result.success) {
          dispatch(markInferenceTaskInfoSyncSuccess({
            taskKey: submittedTaskKey, taskInfo: submittedTaskInfo,
          }));
        } else {
          dispatch(markInferenceTaskInfoSyncFailed(
            (result && result.message) || 'Inference task info not synced.'
          ));
        }
      } catch (error) {
        if (syncGenerationRef.current !== generation) return;
        dispatch(markInferenceTaskInfoSyncFailed(
          `Inference task info not synced. ${error.message || error}`
        ));
      }
    }, AUTO_SYNC_DELAY_MS);

    return () => {
      if (syncTimerRef.current) {
        clearTimeout(syncTimerRef.current);
        syncTimerRef.current = null;
      }
    };
  }, [
    dispatch,
    sendRecordCommand,
    taskInfoSync.conflict,
    taskInfoSync.dirty,
    taskSyncKey,
    timingInputIncomplete,
  ]);

  const handleDeployModeChange = useCallback(
    async (mode) => {
      if (mode === inferenceMode || isModeSwitchLocked) return;

      if (isModelActive) {
        const result = await sendRecordCommand('finish').catch((error) => {
          toast.error(`Deploy target reset failed: ${error.message || error}`);
          return null;
        });
        if (!result || result.success === false) {
          toast.error(result?.message || 'Inference reset failed');
          return;
        }
        toast('Inference reset before deploy target switch');
      }

      dispatch(setInferenceMode(mode));
      dispatch(markLocalTaskInfoEdited({ source: 'inference' }));
    },
    [
      dispatch,
      inferenceMode,
      isModeSwitchLocked,
      isModelActive,
      sendRecordCommand,
    ]
  );

  const currentInstruction = (info.taskInstruction?.[0] || '').trim();
  const canUpdateInstruction =
    isInferencing && currentInstruction !== '' && !isUpdatingInstruction;

  const handleUpdateInstruction = useCallback(async () => {
    if (!canUpdateInstruction) return;
    setIsUpdatingInstruction(true);
    try {
      const result = await sendRecordCommand('update_instruction');
      if (result?.success) {
        toast.success(
          `Instruction updated: "${currentInstruction.slice(0, 60)}${
            currentInstruction.length > 60 ? '…' : ''
          }"`
        );
      } else {
        toast.error(result?.message || 'Failed to update instruction');
      }
    } catch (err) {
      toast.error(err?.message || 'Failed to update instruction');
    } finally {
      setIsUpdatingInstruction(false);
    }
  }, [canUpdateInstruction, sendRecordCommand, currentInstruction]);

  const handlePolicyFolderSelect = useCallback((item) => {
    if (!isEditable) return;
    const fullPath = item?.full_path || '';
    if (fullPath) {
      dispatch(setInferenceTaskInfo({ policyPath: fullPath }));
      dispatch(markLocalTaskInfoEdited({ source: 'inference' }));
    }
    setShowPolicyBrowser(false);
  }, [isEditable, dispatch]);

  const policyBrowserPath = selectedRuntime?.checkpoint_root || '/workspace/model';

  // Update isEditable state when the disabled prop changes
  useEffect(() => {
    setIsEditable(!disabled);
  }, [disabled]);

  const classLabel = clsx('text-sm', 'text-gray-600', embedded ? 'w-24 sm:w-28' : 'w-28', 'flex-shrink-0', 'font-medium');

  const classInfoPanel = embedded ? 'p-4 w-full min-w-0 relative' : clsx(
    'bg-white',
    'border',
    'border-gray-200',
    'rounded-2xl',
    'shadow-md',
    'p-4',
    'w-full',
    'max-w-[350px]',
    'relative',
    'overflow-y-auto',
    'scrollbar-thin'
  );

  // taskInstruction stays always-editable so multi-task LLM-conditioned
  // policies can be re-conditioned mid-run. No isEditable gate here.
  const classTaskInstructionTextarea = clsx(
    'min-w-0',
    'text-sm',
    'resize-y',
    'min-h-10',
    'max-h-20',
    'w-full',
    'p-2',
    'border',
    'border-gray-300',
    'rounded-md',
    'focus:outline-none',
    'focus:ring-2',
    'focus:ring-blue-500',
    'focus:border-transparent',
    'bg-white',
  );

  const classPolicyPathTextarea = clsx(
    'min-w-0',
    'text-sm',
    'resize-y',
    'min-h-16',
    'max-h-24',
    'w-full',
    'p-2',
    'border',
    'border-gray-300',
    'rounded-md',
    'focus:outline-none',
    'focus:ring-2',
    'focus:ring-blue-500',
    'focus:border-transparent',
    {
      'bg-gray-100 cursor-not-allowed': !isEditable,
      'bg-white': isEditable,
    }
  );

  const classTextInput = clsx(
    'min-w-0',
    'text-sm',
    'w-full',
    'h-8',
    'p-2',
    'border',
    'border-gray-300',
    'rounded-md',
    'focus:outline-none',
    'focus:ring-2',
    'focus:ring-blue-500',
    'focus:border-transparent',
    {
      'bg-gray-100 cursor-not-allowed': !isEditable,
      'bg-white': isEditable,
    }
  );

  const deployButtonClass = (active, danger = false) => clsx(
    'min-h-[44px] sm:min-h-[36px]',
    'py-1',
    'min-w-0',
    'px-2',
    'rounded-md',
    'flex',
    'items-center',
    'justify-center',
    'gap-1.5',
    'text-xs',
    'font-semibold',
    'whitespace-normal',
    'transition-colors',
    'focus:outline-none',
    'focus:ring-2',
    active
      ? danger
        ? 'bg-orange-500 text-white focus:ring-orange-300'
        : 'bg-emerald-500 text-white focus:ring-emerald-300'
      : 'bg-white text-gray-600 hover:bg-gray-50 focus:ring-gray-300 border border-gray-200',
    {
      'opacity-50 cursor-not-allowed': isModeSwitchLocked,
      'cursor-pointer': !isModeSwitchLocked,
    }
  );

  const actionModeButtonClass = (active) => clsx(
    'h-8',
    'min-w-0',
    'px-2',
    'rounded-md',
    'flex',
    'items-center',
    'justify-center',
    'gap-1.5',
    'text-xs',
    'font-semibold',
    'whitespace-nowrap',
    'transition-colors',
    'focus:outline-none',
    'focus:ring-2',
    active
      ? 'bg-blue-500 text-white focus:ring-blue-300'
      : 'bg-white text-gray-600 hover:bg-gray-50 focus:ring-gray-300 border border-gray-200',
    {
      'opacity-50 cursor-not-allowed': !isEditable,
      'cursor-pointer': isEditable,
    }
  );

  return (
    <div className={classInfoPanel}>
      <div className={clsx('text-lg', 'font-semibold', 'mb-3', 'text-gray-800')}>
        Task Information
      </div>

      {catalogStatus === 'error' && (
        <div className="mb-3 border border-red-300 bg-red-50 p-2 text-sm text-red-700">
          <div>{catalogError || 'Policy catalog is unavailable.'}</div>
          <button
            type="button"
            className="mt-2 text-blue-600 underline"
            onClick={retryCatalog}
          >
            Retry
          </button>
        </div>
      )}

      <InferenceModelSelector readonly={!isEditable} />

      <PolicyBackendControl
        isActive={isActive}
        serviceType={info.serviceType}
        runtime={selectedRuntime}
      />

      <div className="mb-3 rounded-lg border border-gray-200 bg-gray-50 p-2">
        <div className="flex items-center justify-between gap-2 mb-1.5">
          <span className="text-sm font-medium text-gray-600">Deploy Target</span>
          <span className={clsx(
            'inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-xs font-semibold whitespace-nowrap',
            isRobotMode
              ? 'bg-orange-100 text-orange-700'
              : 'bg-emerald-100 text-emerald-700'
          )}>
            {isRobotMode ? <MdWarningAmber size={14} /> : <MdViewInAr size={14} />}
            {isRobotMode ? 'Commands Enabled' : 'Commands Blocked'}
          </span>
        </div>
        <div className="grid grid-cols-2 gap-1">
          <button
            type="button"
            onClick={() => handleDeployModeChange('simulation')}
            disabled={isModeSwitchLocked}
            className={deployButtonClass(!isRobotMode)}
            aria-label="Use 3D Sim Deploy"
            title="3D Sim Deploy"
          >
            <MdViewInAr size={17} className="shrink-0" />
            <span className="min-w-0 whitespace-normal break-words leading-tight">3D Sim Deploy</span>
          </button>
          <button
            type="button"
            onClick={() => handleDeployModeChange('robot')}
            disabled={isModeSwitchLocked}
            className={deployButtonClass(isRobotMode, true)}
            aria-label="Use Real Robot Deploy"
            title="Real Robot Deploy"
          >
            <MdPrecisionManufacturing size={17} className="shrink-0" />
            <span className="min-w-0 whitespace-normal break-words leading-tight">Real Robot Deploy</span>
          </button>
        </div>
      </div>

      {/* Edit mode indicator */}
      <div
        className={clsx('mb-3', 'p-2', 'rounded-md', 'text-sm', 'font-medium', {
          'bg-green-100 text-green-800': isEditable,
          'bg-gray-100 text-gray-600': !isEditable,
        })}
      >
        {isEditable ? (
          '✏️ Edit mode'
        ) : (
          <div className="leading-tight">
            <div>🔒 Read only</div>
            <div className="text-xs mt-1 opacity-80">task is running or robot is not connected</div>
          </div>
        )}
      </div>

      {/* Policy Path */}
      <div className={clsx('flex', 'items-start', 'mb-2.5')}>
        <span className={clsx(classLabel, 'pt-2')}>Policy Path</span>
        <div className="flex flex-row items-start gap-2 flex-1 min-w-0">
          <textarea
            className={classPolicyPathTextarea}
            value={info.policyPath || ''}
            onChange={(e) => handleChange('policyPath', e.target.value)}
            disabled={!isEditable}
            placeholder="Enter Policy Path or Repo ID"
          />
          <button
            type="button"
            onClick={() => setShowPolicyBrowser(true)}
            disabled={!isEditable}
            className="flex items-center justify-center w-9 h-9 text-blue-500 bg-gray-200 rounded-md hover:text-blue-700 disabled:opacity-50 disabled:cursor-not-allowed shrink-0"
            aria-label="Browse for policy model folder"
          >
            <MdFolderOpen className="w-5 h-5" />
          </button>
        </div>
      </div>

      {/* Task Instruction is shown when the selected catalog model requires it. */}
      {showInstruction && (
        <>
          <div className={clsx('flex', 'items-start', 'mb-1')}>
            <span className={clsx(classLabel, 'pt-2')}>Task Instruction</span>
            <textarea
              className={classTaskInstructionTextarea}
              value={(info.taskInstruction && info.taskInstruction[0]) || ''}
              onChange={(e) => handleChange('taskInstruction', [e.target.value])}
              placeholder="Enter Task Instruction"
            />
          </div>
          <div className={clsx('flex', 'items-center', 'mb-2.5')}>
            <span className={classLabel} />
            <button
              type="button"
              onClick={handleUpdateInstruction}
              disabled={!canUpdateInstruction}
              className={clsx(
                'px-3 py-1.5 text-sm rounded-md',
                'bg-blue-500 text-white hover:bg-blue-600',
                'disabled:bg-gray-300 disabled:text-gray-500 disabled:cursor-not-allowed',
                'transition-colors'
              )}
              title={
                isInferencing
                  ? 'Send the current Task Instruction to the running policy'
                  : 'Inference must be running to update the instruction'
              }
            >
              {isUpdatingInstruction ? 'Updating…' : 'Update Task Instruction'}
            </button>
          </div>
        </>
      )}

      <PolicyParameterFields
        model={selectedPolicy}
        info={info}
        disabled={!isEditable}
        labelClassName={classLabel}
        onTaskInfoChange={handleChange}
        onPolicyParametersChange={(value) => handleChange('policyParameters', value)}
        excludedBindings={isTensorRtCapable ? ['task_info.accelerationEnginePath'] : []}
      />

      {isTensorRtCapable && isTensorRtEnabled && (
        <>
          <TrtEngineControl
            modelPath={info.policyPath}
            enginePath={info.accelerationEnginePath}
            robotType={robotType}
            taskInstruction={trtTaskInstruction}
            disabled={!isEditable}
            labelClassName={classLabel}
          />
        </>
      )}

      <hr className="my-2 border-gray-300" />

      <div role="group" aria-label="Action requests" className="flex flex-col items-stretch gap-1 sm:flex-row sm:items-center sm:gap-0 mb-2.5">
        <div className={clsx(classLabel, 'max-sm:w-full', 'flex', 'items-center', 'gap-1')}>
          <Tooltip content="Choose when the next action chunk is requested." position="bottom">
            <MdInfoOutline className="text-gray-400 hover:text-gray-600 cursor-help" size={14} />
          </Tooltip>
          <span>Action Request</span>
        </div>
        <div className="grid grid-cols-2 gap-1 flex-1 min-w-0 w-full sm:w-auto">
          {actionRequestModes.includes('async') && <button
            type="button"
            onClick={() => handleChange('actionRequestMode', 'async')}
            disabled={!isEditable}
            className={actionModeButtonClass(actionRequestMode !== 'sync')}
            aria-label="Use async action requests"
            title="Async"
          >
            <MdSync size={16} className="shrink-0" />
            <span>Async</span>
          </button>}
          {actionRequestModes.includes('sync') && <button
            type="button"
            onClick={() => handleChange('actionRequestMode', 'sync')}
            disabled={!isEditable}
            className={actionModeButtonClass(actionRequestMode === 'sync')}
            aria-label="Use sync action requests"
            title="Sync"
          >
            <MdHourglassEmpty size={16} className="shrink-0" />
            <span>Sync</span>
          </button>}
        </div>
      </div>

      <div className={clsx('flex', 'items-center', 'mb-2.5')}>
        <div className={clsx(classLabel, 'flex', 'items-center', 'gap-1')}>
          <Tooltip
            content="Frame rate used by the training dataset. This determines the time interval between predicted action waypoints."
            position="bottom"
          >
            <MdInfoOutline className="text-gray-400 hover:text-gray-600 cursor-help" size={14} />
          </Tooltip>
          <span>Dataset FPS</span>
        </div>
        <input
          className={classTextInput}
          type="number"
          step="1"
          min="1"
          value={info.inferenceHz || ''}
          onChange={(e) => {
            const v = e.target.value;
            handleChange('inferenceHz', v === '' ? '' : Number(v));
          }}
          disabled={!isEditable}
          aria-label="Dataset FPS"
        />
      </div>

      <div className={clsx('flex', 'items-center', 'mb-2.5')}>
        <div className={clsx(classLabel, 'flex', 'items-center', 'gap-1')}>
          <Tooltip content="Rate of commands sent to the robot." position="bottom">
            <MdInfoOutline className="text-gray-400 hover:text-gray-600 cursor-help" size={14} />
          </Tooltip>
          <span>Control Hz</span>
        </div>
        <input
          className={classTextInput}
          type="number"
          step="5"
          min="1"
          value={info.controlHz || ''}
          onChange={(e) => {
            const v = e.target.value;
            handleChange('controlHz', v === '' ? '' : Number(v));
          }}
          disabled={!isEditable}
          aria-label="Control Hz"
        />
      </div>

      <div className="flex items-center mb-2.5">
        <div className={clsx(classLabel, 'flex', 'items-center', 'gap-1')}>
          <Tooltip
            content={actionStepsHelp}
            position="bottom"
          >
            <MdInfoOutline aria-label="About Action Steps" className="text-gray-400 hover:text-gray-600 cursor-help" size={14} />
          </Tooltip>
          <label htmlFor="inference-action-steps">Action Steps</label>
        </div>
        <div className={clsx(
          'flex items-center min-w-0 w-full h-8 border border-gray-300 rounded-md',
          'focus-within:ring-2 focus-within:ring-blue-500 focus-within:border-transparent',
          canEditActionSteps ? 'bg-white' : 'bg-gray-100'
        )}>
          <input
            id="inference-action-steps"
            className="min-w-0 flex-1 w-full h-full p-2 text-sm bg-transparent rounded-md focus:outline-none disabled:cursor-not-allowed"
            type="number"
            min="1"
            max="2147483647"
            step="1"
            placeholder={selectedPolicy?.execution_mode ? 'All' : 'Unknown'}
            aria-describedby={hasObservedChunk ? 'inference-action-steps-limit' : undefined}
            value={actionStepsSupported ? (info.actionSteps || '') : ''}
            onChange={(event) => {
              const value = event.target.value === '' ? 0 : Number(event.target.value);
              if (Number.isInteger(value) && value >= 0 && value <= 2147483647) {
                handleChange('actionSteps', value);
              }
            }}
            disabled={!canEditActionSteps}
          />
          {hasObservedChunk && (
            <Tooltip
              className="shrink-0 pr-2"
              content={`Latest model chunk: ${observedChunkSize} steps, independent of the selected Action Steps. Future chunk lengths may differ.`}
            >
              <span id="inference-action-steps-limit" className="text-xs text-gray-500 whitespace-nowrap tabular-nums">
                Max {observedChunkSize}
              </span>
            </Tooltip>
          )}
        </div>
      </div>

      {timingWarnings.length > 0 && (
        <div className="mb-2.5 space-y-1" role="status" aria-label="Timing warnings">
          {timingWarnings.map((warning) => (
            <div
              key={warning}
              className="flex items-start gap-1.5 text-xs text-amber-700"
            >
              <MdWarningAmber size={14} className="mt-0.5 shrink-0" />
              <span>{warning}</span>
            </div>
          ))}
        </div>
      )}

      <div className={clsx('flex', 'items-center', 'mb-2.5')}>
        <div className={clsx(classLabel, 'flex', 'items-center', 'gap-1')}>
          <Tooltip
            content="Move slowly to the first predicted robot pose before inference."
            position="bottom"
          >
            <MdInfoOutline className="text-gray-400 hover:text-gray-600 cursor-help" size={14} />
          </Tooltip>
          <span>Slow Start</span>
        </div>
        <label className={clsx('flex', 'items-center', 'gap-2', 'text-sm')}>
          <input
            type="checkbox"
            className={clsx('w-4 h-4', {
              'cursor-not-allowed opacity-50': !isEditable || !isRobotMode,
              'cursor-pointer': isEditable && isRobotMode,
            })}
            checked={initialPoseSyncEnabled}
            onChange={(e) => handleChange('initialPoseSync', e.target.checked)}
            disabled={!isEditable || !isRobotMode}
            aria-label="Slow Start"
          />
          <span className="text-gray-500">Enable</span>
        </label>
      </div>

      {initialPoseSyncEnabled && (
        <div className={clsx('flex', 'items-center', 'mb-2.5')}>
          <span className={classLabel}>Duration (s)</span>
          <input
            className={clsx(classTextInput, {
              'bg-gray-100 cursor-not-allowed': !isEditable || !isRobotMode,
            })}
            type="number"
            step="0.5"
            min="1"
            max="60"
            value={info.initialPoseSyncDurationS ?? 5.0}
            onChange={(e) => {
              const value = e.target.value;
              handleChange(
                'initialPoseSyncDurationS',
                value === '' ? '' : Number(value)
              );
            }}
            disabled={!isEditable || !isRobotMode}
            aria-label="Slow Start duration"
          />
        </div>
      )}

      {(isRobotMode || poseReturning) && <hr className="my-2 border-gray-300" />}
      <SavedPoseControlPanel />

      {isRobotMode && <>
      <hr className="my-3 border-gray-300" />
      <div className="flex items-center mb-2.5">
        <div className={clsx(classLabel, 'flex items-center gap-1')}>
          <Tooltip
            content="Record a separate episode from inference Start to Stop. Manual Record, Save and Discard remain independent. Teleop handoff saves this episode; automatic resume starts the next one. Subtasks are not used."
          >
            <MdInfoOutline aria-label="About recording during inference" className="shrink-0 text-gray-400 hover:text-gray-600 cursor-help" size={14} />
          </Tooltip>
          <label htmlFor="inference-auto-record">Record</label>
        </div>
        <input id="inference-auto-record" type="checkbox" className="h-4 w-4 shrink-0 cursor-pointer disabled:cursor-not-allowed disabled:opacity-50"
          checked={Boolean(info.recordInferenceMode)}
          disabled={disabled || ![InferencePhase.READY, InferencePhase.PAUSED].includes(inferenceStatus.inferencePhase)
            || inferenceStatus.runtimeState === 'preparing'}
          onChange={(event) => {
            dispatch(setInferenceTaskInfo({ recordInferenceMode: event.target.checked }));
            dispatch(markLocalTaskInfoEdited({ source: 'inference' }));
          }} />
        {inferenceRecording?.topicReceived && inferenceRecording.running && (
          <span className="ml-2 text-xs font-semibold text-green-700 dark:text-green-400"
            title={`Task_${inferenceRecording.taskNum}_${inferenceRecording.taskName}_inference_MCAP`}>
            Recording
          </span>
        )}
      </div>
      </>}

      <FileBrowserModal
        isOpen={showPolicyBrowser}
        onClose={() => setShowPolicyBrowser(false)}
        onFileSelect={handlePolicyFolderSelect}
        title="Select policy model folder"
        selectButtonText="Select"
        allowDirectorySelect={true}
        allowFileSelect={false}
        initialPath={policyBrowserPath}
        defaultPath={policyBrowserPath}
        homePath={DEFAULT_PATHS.POLICY_CHECKPOINTS_PATH}
      />
    </div>
  );
};

export default InferencePanel;
