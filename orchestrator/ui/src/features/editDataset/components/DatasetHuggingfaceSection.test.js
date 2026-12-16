import { configureStore } from '@reduxjs/toolkit';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { Provider } from 'react-redux';
import toast from 'react-hot-toast';
import editDatasetReducer, {
  acceptHFTransfer, receiveHFTransfer,
} from '../editDatasetSlice';
import DatasetDownloadModal from '../../../components/DatasetDownloadModal';
import PolicyDownloadModal from '../../../components/PolicyDownloadModal';
import HuggingfaceSection from './DatasetHuggingfaceSection';

const mockControlHfServer = jest.fn();
const mockListHFEndpoints = jest.fn();
const mockGetRegisteredHFUser = jest.fn();
const endpoint = 'https://huggingface.co';

jest.mock('../../../hooks/useRosServiceCaller', () => ({
  useRosServiceCaller: () => ({
    controlHfServer: mockControlHfServer,
    listHFEndpoints: mockListHFEndpoints,
    getRegisteredHFUser: mockGetRegisteredHFUser,
  }),
}));
jest.mock('../../../hooks/useWorkspaceMount', () => () => null);
jest.mock('react-hot-toast', () => ({ success: jest.fn(), error: jest.fn() }));
jest.mock('../../../components/TokenInputPopup', () => () => null);
jest.mock('../../../components/FileBrowserModal', () => (props) => (
  props.isOpen ? (
    <button
      aria-label={props.title}
      data-initial-path={props.initialPath}
      data-default-path={props.defaultPath}
      onClick={() => props.onFileSelect({ full_path: `${props.initialPath}/owner/checkpoint` })}
    >
      Select checkpoint
    </button>
  ) : null
));

beforeEach(() => {
  jest.clearAllMocks();
  mockControlHfServer.mockResolvedValue({ success: true });
  mockListHFEndpoints.mockResolvedValue({
    success: true, active: endpoint, endpoints: [endpoint], user_ids: ['owner'],
  });
  mockGetRegisteredHFUser.mockResolvedValue({ success: true, user_id_list: ['owner'] });
});

async function showSection(section) {
  const store = configureStore({
    reducer: { editDataset: editDatasetReducer },
    preloadedState: {
      editDataset: {
        ...editDatasetReducer(undefined, { type: '@@init' }),
        hfUserId: 'owner', hfRepoIdUpload: 'checkpoint', hfRepoIdDownload: 'checkpoint',
        hfActiveEndpoint: endpoint,
      },
    },
  });
  render(<Provider store={store}><HuggingfaceSection /></Provider>);
  await waitFor(() => expect(mockGetRegisteredHFUser).toHaveBeenCalledWith(endpoint));
  fireEvent.click(screen.getByRole('button', { name: `Switch to ${section} section` }));
  fireEvent.click(screen.getByRole('radio', { name: 'Model' }));
  fireEvent.click(screen.getByRole('radio', { name: 'RLDX' }));
  return store;
}

test('RLDX upload browses its checkpoint root and sends the selected folder as a model', async () => {
  await showSection('upload');
  expect(screen.getByDisplayValue('/workspace/model/rldx')).toBeInTheDocument();
  fireEvent.click(screen.getByRole('button', { name: 'Browse files for local directory' }));
  const browser = screen.getByRole('button', { name: 'Select Local Directory for Upload' });
  expect(browser).toHaveAttribute('data-initial-path', '/workspace/model/rldx');
  expect(browser).toHaveAttribute('data-default-path', '/workspace/model/rldx');
  fireEvent.click(browser);
  fireEvent.click(screen.getByRole('button', { name: 'Upload', exact: true }));
  await waitFor(() => expect(mockControlHfServer).toHaveBeenCalledWith(
    'upload', 'owner/checkpoint', 'model', '/workspace/model/rldx/owner/checkpoint', endpoint
  ));
});

test('RLDX download sends the model root and switches back to existing backend defaults', async () => {
  await showSection('download');
  expect(screen.getByDisplayValue('/workspace/model/rldx')).toBeInTheDocument();
  fireEvent.click(screen.getByRole('button', { name: 'Download', exact: true }));
  await waitFor(() => expect(mockControlHfServer).toHaveBeenCalledWith(
    'download', 'owner/checkpoint', 'model', '/workspace/model/rldx', endpoint
  ));
  await waitFor(() => expect(screen.getByRole('radio', { name: 'GR00T' })).toBeEnabled());
  fireEvent.click(screen.getByRole('radio', { name: 'GR00T' }));
  expect(screen.getByDisplayValue('/workspace/model/groot')).toBeInTheDocument();
  fireEvent.click(screen.getByRole('radio', { name: 'LeRobot' }));
  expect(screen.getByDisplayValue('/workspace/model/lerobot')).toBeInTheDocument();
  fireEvent.click(screen.getByRole('radio', { name: 'Dataset' }));
  expect(screen.getByDisplayValue('/workspace/rosbag2')).toBeInTheDocument();
});

test('selecting RLDX preserves a custom destination', async () => {
  await showSection('download');
  fireEvent.change(screen.getByDisplayValue('/workspace/model/rldx'), {
    target: { value: '/workspace/custom_models' },
  });
  fireEvent.click(screen.getByRole('radio', { name: 'LeRobot' }));
  fireEvent.click(screen.getByRole('radio', { name: 'RLDX' }));
  expect(screen.getByDisplayValue('/workspace/custom_models')).toBeInTheDocument();
});

test.each([
  ['upload', 'model', '/workspace/model/abot/acme/checkpoint', 'ABot'],
  ['download', 'model', '/workspace/model/rldx/custom', 'RLDX'],
  ['download', 'dataset', '/workspace/other', null],
])('restores a running %s of a %s without replacing the signed-in account', async (operation, repoType, localPath, backend) => {
  const store = configureStore({ reducer: { editDataset: editDatasetReducer } });
  const uploading = operation === 'upload';
  store.dispatch(receiveHFTransfer({
    job_id: 'existing', operation, repo_type: repoType, local_path: localPath,
    repo_id: 'acme/checkpoint', status: uploading ? 'Uploading' : 'Downloading',
  }));
  render(<Provider store={store}><HuggingfaceSection /></Provider>);
  await waitFor(() => expect(store.getState().editDataset.hfUserId).toBe('owner'));
  expect(screen.getByDisplayValue('acme/checkpoint')).toBeDisabled();
  expect(screen.getByDisplayValue(localPath)).toBeDisabled();
  if (backend) {
    expect(screen.getByRole('radio', { name: backend })).toHaveAttribute('aria-checked', 'true');
  }
  expect(screen.getByRole('button', { name: uploading ? 'Upload' : 'Download' })).toBeDisabled();
  mockControlHfServer.mockRejectedValueOnce(new Error('Worker busy'));
  fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
  await waitFor(() => expect(toast.error).toHaveBeenCalledWith(expect.stringContaining('Worker busy')));
  expect(toast.success).not.toHaveBeenCalled();
  expect(mockControlHfServer).toHaveBeenCalledWith('cancel', 'acme/checkpoint', repoType, '', endpoint);
  expect(screen.getByRole('button', { name: 'Cancel' })).toBeEnabled();
});

test.each(['upload', 'download'])('ABot %s uses its own model root', async (operation) => {
  await showSection(operation);
  fireEvent.click(screen.getByRole('radio', { name: 'ABot' }));
  expect(screen.getByDisplayValue('/workspace/model/abot')).toBeInTheDocument();
  if (operation === 'upload') {
    fireEvent.change(screen.getByDisplayValue('/workspace/model/abot'), {
      target: { value: '/workspace/model/abot/owner/checkpoint' },
    });
  }
  fireEvent.click(screen.getByRole('button', {
    name: operation === 'upload' ? 'Upload' : 'Download', exact: true,
  }));
  await waitFor(() => expect(mockControlHfServer).toHaveBeenCalledWith(
    operation, 'owner/checkpoint', 'model',
    operation === 'upload' ? '/workspace/model/abot/owner/checkpoint' : '/workspace/model/abot',
    endpoint
  ));
});

test.each(['upload', 'download'])('LingBot-VLA %s uses its own model root', async (operation) => {
  await showSection(operation);
  fireEvent.click(screen.getByRole('radio', { name: 'LingBot-VLA' }));
  expect(screen.getByDisplayValue('/workspace/model/lingbot_vla')).toBeInTheDocument();
  if (operation === 'upload') {
    fireEvent.change(screen.getByDisplayValue('/workspace/model/lingbot_vla'), {
      target: { value: '/workspace/model/lingbot_vla/owner/checkpoint' },
    });
  }
  fireEvent.click(screen.getByRole('button', {
    name: operation === 'upload' ? 'Upload' : 'Download', exact: true,
  }));
  await waitFor(() => expect(mockControlHfServer).toHaveBeenCalledWith(
    operation, 'owner/checkpoint', 'model',
    operation === 'upload' ? '/workspace/model/lingbot_vla/owner/checkpoint' : '/workspace/model/lingbot_vla',
    endpoint
  ));
});

test.each([
  ['download', 'model'], ['download', 'dataset'],
  ['upload', 'model'], ['upload', 'dataset'],
])('%s %s progress follows the active operation and repository', async (operation, repoType) => {
  const store = await showSection(operation);
  if (repoType === 'dataset') fireEvent.click(screen.getByRole('radio', { name: 'Dataset' }));
  const uploading = operation === 'upload';
  const status = uploading ? 'Uploading' : 'Downloading';
  const details = {
    job_id: 'current', status, operation, repo_type: repoType, repo_id: 'owner/checkpoint',
    transferred_bytes: 7.73e9, total_bytes: 16e9,
    progress_percentage: 48.31, bytes_per_second: 45.2e6, eta_seconds: 183,
  };
  act(() => {
    store.dispatch(acceptHFTransfer({
      job_id: details.job_id, operation, repo_type: repoType, repo_id: details.repo_id,
    }));
    store.dispatch(receiveHFTransfer({ ...details, job_id: 'old', repo_id: 'other/model' }));
    store.dispatch(receiveHFTransfer({ ...details, job_id: 'old', operation: uploading ? 'download' : 'upload' }));
  });
  expect(screen.queryByRole('progressbar')).not.toBeInTheDocument();
  act(() => store.dispatch(receiveHFTransfer(details)));
  const bar = screen.getByRole('progressbar', {
    name: uploading ? 'Upload progress' : 'Download progress',
  });
  expect(bar).toHaveAttribute('aria-valuenow', '48.31');
  expect(bar.firstElementChild).toHaveStyle({ width: '48.31%' });
  expect(screen.getByText('48.3%')).toBeInTheDocument();
  expect(screen.getByText(/7.73 \/ 16.00 GB/)).toBeInTheDocument();
  expect(screen.getByText('45.2 MB/s')).toBeInTheDocument();
  expect(screen.getByText('ETA 03:03')).toBeInTheDocument();
  act(() => store.dispatch(receiveHFTransfer({ ...details, eta_seconds: -1 })));
  expect(screen.getByText('ETA Calculating…')).toBeInTheDocument();
  act(() => {
    store.dispatch(receiveHFTransfer({ job_id: details.job_id, status: 'Idle', operation: 'stop' }));
    store.dispatch(receiveHFTransfer(details));
    store.dispatch(acceptHFTransfer({
      job_id: 'retry', operation, repo_type: repoType, repo_id: details.repo_id,
    }));
    store.dispatch(receiveHFTransfer(details));
    store.dispatch(receiveHFTransfer({ ...details, status: 'Success' }));
  });
  expect(store.getState().editDataset.hfTransfer.job_id).toBe('retry');
  expect(screen.queryByRole('progressbar')).not.toBeInTheDocument();
});

test('keeps file progress for uploads without a byte estimate', async () => {
  const store = await showSection('upload');
  act(() => {
    store.dispatch(receiveHFTransfer({
      operation: 'upload', status: 'Uploading', repo_id: 'owner/checkpoint',
      progress_current: 3, progress_total: 4, progress_percentage: 75,
    }));
  });
  expect(screen.getByRole('progressbar')).toHaveAttribute('aria-valuenow', '75');
  expect(screen.getByText('3/4')).toBeInTheDocument();
});

test('download shows preparation or unknown size without implying zero percent', async () => {
  const store = await showSection('download');
  const job = { job_id: 'new', operation: 'download', status: 'Downloading', repo_id: 'owner/checkpoint' };
  for (const message of ['Checking files and local cache...', 'Downloading (total size unavailable)']) {
    act(() => store.dispatch(receiveHFTransfer({ ...job, message })));
    expect(screen.getByText(message)).toBeInTheDocument();
    expect(screen.queryByRole('progressbar')).not.toBeInTheDocument();
  }
  act(() => store.dispatch(receiveHFTransfer({ ...job, status: 'Failed' })));
  expect(screen.queryByText('Downloading (total size unavailable)')).not.toBeInTheDocument();
});

test.each([
  [DatasetDownloadModal, 'dataset'], [PolicyDownloadModal, 'model'],
])('download modal shows progress only for the selected repository type (%p, %s)', (Modal, type) => {
  const store = configureStore({ reducer: { editDataset: editDatasetReducer } });
  render(<Provider store={store}><Modal isOpen onClose={jest.fn()} /></Provider>);
  const details = {
    job_id: 'new', operation: 'download', status: 'Downloading', repo_id: 'owner/checkpoint', repo_type: type,
    transferred_bytes: 2e6, total_bytes: 4e6, progress_percentage: 50,
    eta_seconds: 1, bytes_per_second: 2e6,
  };
  fireEvent.change(screen.getByRole('textbox'), { target: { value: details.repo_id } });
  act(() => {
    store.dispatch(receiveHFTransfer({
      ...details, job_id: 'other', repo_type: type === 'model' ? 'dataset' : 'model',
    }));
  });
  expect(screen.queryByRole('progressbar')).not.toBeInTheDocument();
  expect(screen.queryByRole('button', { name: 'Cancel' })).not.toBeInTheDocument();
  act(() => {
    store.dispatch(receiveHFTransfer({ job_id: 'other', status: 'Idle', operation: 'stop' }));
    store.dispatch(receiveHFTransfer(details));
  });
  expect(screen.getByText('2.00 / 4.00 MB')).toBeInTheDocument();
  act(() => store.dispatch(receiveHFTransfer({ job_id: 'new', status: 'Idle', operation: 'stop' })));
  expect(screen.queryByRole('progressbar')).not.toBeInTheDocument();
});

test.each([
  [DatasetDownloadModal, 'dataset', '/root/.cache/huggingface/lerobot', 'Use This Dataset'],
  [PolicyDownloadModal, 'model', '/workspace/model/lerobot', 'Use This Policy'],
])('download modal %s waits for its own success before handing off a %s', async (Modal, type, path, label) => {
  const store = configureStore({ reducer: { editDataset: editDatasetReducer } });
  const onDownloadComplete = jest.fn();
  const job = {
    job_id: 'mine', operation: 'download', repo_id: 'owner/checkpoint',
    repo_type: type, local_path: path,
  };
  mockControlHfServer.mockImplementationOnce(async () => {
    store.dispatch(acceptHFTransfer(job));
    return { success: true, job_id: job.job_id };
  });
  render(<Provider store={store}>
    <Modal isOpen onClose={jest.fn()} onDownloadComplete={onDownloadComplete} />
  </Provider>);
  fireEvent.change(screen.getByRole('textbox'), { target: { value: job.repo_id } });
  fireEvent.click(screen.getByRole('button', { name: 'Download' }));
  await waitFor(() => expect(screen.getByRole('button', { name: 'Cancel' })).toBeEnabled());
  expect(mockControlHfServer).toHaveBeenCalledWith('download', job.repo_id, type, path);
  act(() => store.dispatch(receiveHFTransfer({ ...job, job_id: 'other', status: 'Success' })));
  expect(screen.queryByRole('button', { name: label })).not.toBeInTheDocument();
  act(() => store.dispatch(receiveHFTransfer({ ...job, status: 'Success' })));
  expect(onDownloadComplete).not.toHaveBeenCalled();
  fireEvent.click(screen.getByRole('button', { name: label }));
  expect(onDownloadComplete).toHaveBeenCalledWith(type === 'dataset' ? `${path}/${job.repo_id}` : job.repo_id);
});
