/*
 * Copyright 2025 ROBOTIS CO., LTD.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * Author: Kiwoong Park
 */

import { createSlice } from '@reduxjs/toolkit';
import HFStatus from '../../constants/HFStatus';

// Remember one publisher queue's worth of completed jobs across retries.
const HF_JOB_HISTORY_LIMIT = 10;

const initialState = {
  // --- Merge (rosbag task folders) -----------------------------------------
  mergeSourceTaskDirs: [],
  mergeOutputPath: '',
  mergeOutputFolderName: '',
  mergeMoveSources: false,

  // --- Delete (rosbag task folder) ----------------------------------------
  deleteTaskDir: '',
  deleteEpisodeNums: [],
  deleteCompact: true,

  // --- Task info displayed by Delete section ------------------------------
  datasetInfo: {
    robotType: '',
    taskInstruction: '',
    episodeCount: 0,
    totalDurationS: 0.0,
    fps: 0,
  },

  // --- Hugging Face section -----------------------------------------------
  // Currently active endpoint URL (matches one of HF_ENDPOINT_PRESETS or a
  // user-registered custom URL). Empty when nothing has been registered yet.
  hfActiveEndpoint: '',
  // List of registered endpoints from the server, shape:
  //   [{ endpoint: string, label: string, userId: string }]
  hfEndpoints: [],
  hfUserId: '',
  hfRepoIdUpload: '',
  hfRepoIdDownload: '',
  hfDataType: 'dataset',
  hfTransfer: { status: HFStatus.IDLE },
  closedHFJobIds: [],

  // --- Conversion (rosbag → MP4 → LeRobot) progress -----------------------
  // Sourced from /data/status (DataOperationStatus) filtered by
  // operation_type == OP_CONVERSION. status mirrors DataOperationStatus
  // enum names lower-cased.
  conversionStatus: {
    status: 'idle',  // 'idle' | 'running' | 'completed' | 'failed' | 'cancelled'
    progress: 0,
    stage: '',
    message: '',
    jobId: '',
  },
};

const editDatasetSlice = createSlice({
  name: 'editDataset',
  initialState,
  reducers: {
    // Merge
    setMergeSourceTaskDirs: (state, action) => {
      state.mergeSourceTaskDirs = action.payload;
    },
    setMergeOutputPath: (state, action) => {
      state.mergeOutputPath = action.payload;
    },
    setMergeOutputFolderName: (state, action) => {
      state.mergeOutputFolderName = action.payload;
    },
    setMergeMoveSources: (state, action) => {
      state.mergeMoveSources = action.payload;
    },
    // Delete
    setDeleteTaskDir: (state, action) => {
      state.deleteTaskDir = action.payload;
    },
    setDeleteEpisodeNums: (state, action) => {
      state.deleteEpisodeNums = action.payload;
    },
    setDeleteCompact: (state, action) => {
      state.deleteCompact = action.payload;
    },
    // Info
    setDatasetInfo: (state, action) => {
      state.datasetInfo = action.payload;
    },
    // Hugging Face
    setHFActiveEndpoint: (state, action) => {
      state.hfActiveEndpoint = action.payload || '';
    },
    setHFEndpoints: (state, action) => {
      state.hfEndpoints = action.payload || [];
    },
    setHFUserId: (state, action) => {
      state.hfUserId = action.payload;
    },
    setHFRepoIdUpload: (state, action) => {
      state.hfRepoIdUpload = action.payload;
    },
    setHFRepoIdDownload: (state, action) => {
      state.hfRepoIdDownload = action.payload;
    },
    setHFDataType: (state, action) => {
      state.hfDataType = action.payload;
    },
    resetHFTransfer: (state) => {
      state.hfTransfer = { status: HFStatus.IDLE };
      state.closedHFJobIds = [];
    },
    acceptHFTransfer: (state, { payload }) => {
      // A fast transfer can finish before its service response reaches the UI.
      if (state.hfTransfer.job_id === payload.job_id || state.closedHFJobIds.includes(payload.job_id)) return;
      state.hfTransfer = {
        ...payload,
        status: payload.operation === 'upload' ? HFStatus.UPLOADING : HFStatus.DOWNLOADING,
      };
    },
    receiveHFTransfer: (state, { payload }) => {
      const previous = state.hfTransfer;
      if (payload.job_id && state.closedHFJobIds.includes(payload.job_id)) return;
      if (previous.job_id) {
        // Once job-scoped snapshots are available, ignore the unscoped legacy topic.
        if (!payload.job_id) return;
        const active = previous.status === HFStatus.UPLOADING || previous.status === HFStatus.DOWNLOADING;
        if (active && payload.job_id !== previous.job_id) return;
      }
      if (payload.status === HFStatus.IDLE && payload.operation !== 'stop') return;
      if (payload.job_id && [HFStatus.SUCCESS, HFStatus.FAILED, HFStatus.IDLE].includes(payload.status)) {
        state.closedHFJobIds.unshift(payload.job_id);
        if (state.closedHFJobIds.length > HF_JOB_HISTORY_LIMIT) state.closedHFJobIds.pop();
      }
      state.hfTransfer = payload;
      const [owner, repo] = (payload.repo_id || '').split('/');
      if (owner && repo) {
        // A repository can be owned by an organization, not the signed-in user.
        const input = owner === state.hfUserId ? repo : payload.repo_id;
        if (payload.operation === 'upload') state.hfRepoIdUpload = input;
        if (payload.operation === 'download') state.hfRepoIdDownload = input;
      }
    },
    setConversionStatus: (state, action) => {
      state.conversionStatus = { ...state.conversionStatus, ...action.payload };
    },
  },
});

export const {
  setMergeSourceTaskDirs,
  setMergeOutputPath,
  setMergeOutputFolderName,
  setMergeMoveSources,
  setDeleteTaskDir,
  setDeleteEpisodeNums,
  setDeleteCompact,
  setDatasetInfo,
  setHFActiveEndpoint,
  setHFEndpoints,
  setHFUserId,
  setHFRepoIdUpload,
  setHFRepoIdDownload,
  setHFDataType,
  acceptHFTransfer,
  receiveHFTransfer,
  resetHFTransfer,
  setConversionStatus,
} = editDatasetSlice.actions;

export default editDatasetSlice.reducer;
