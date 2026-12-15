import { configureStore } from '@reduxjs/toolkit';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { Provider } from 'react-redux';
import editDatasetReducer, {
  setDownloadStatus, setHFStatus, setTransferProgress, setUploadStatus,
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
  const setStatus = uploading ? setUploadStatus : setDownloadStatus;
  const details = {
    operation, repo_type: repoType, repo_id: 'owner/checkpoint',
    transferred_bytes: 7.73e9, total_bytes: 16e9,
    percentage: 48.31, bytes_per_second: 45.2e6, eta_seconds: 183,
  };
  act(() => {
    store.dispatch(setHFStatus(status));
    store.dispatch(setStatus({ repoId: details.repo_id }));
    store.dispatch(setTransferProgress({ ...details, repo_id: 'other/model' }));
    store.dispatch(setTransferProgress({ ...details, operation: uploading ? 'download' : 'upload' }));
  });
  expect(screen.queryByRole('progressbar')).not.toBeInTheDocument();
  act(() => store.dispatch(setTransferProgress(details)));
  const bar = screen.getByRole('progressbar', {
    name: uploading ? 'Upload progress' : 'Download progress',
  });
  expect(bar).toHaveAttribute('aria-valuenow', '48.31');
  expect(bar.firstElementChild).toHaveStyle({ width: '48.31%' });
  expect(screen.getByText('48.3%')).toBeInTheDocument();
  expect(screen.getByText(/7.73 \/ 16.00 GB/)).toBeInTheDocument();
  expect(screen.getByText('45.2 MB/s')).toBeInTheDocument();
  expect(screen.getByText('ETA 03:03')).toBeInTheDocument();
  act(() => store.dispatch(setTransferProgress({ ...details, eta_seconds: -1 })));
  expect(screen.getByText('ETA Calculating…')).toBeInTheDocument();
  act(() => {
    store.dispatch(setHFStatus('Idle'));
    store.dispatch(setTransferProgress(details));
    store.dispatch(setHFStatus(status));
  });
  expect(screen.queryByRole('progressbar')).not.toBeInTheDocument();
});

test('keeps file progress for uploads without a byte estimate', async () => {
  const store = await showSection('upload');
  act(() => {
    store.dispatch(setHFStatus('Uploading'));
    store.dispatch(setUploadStatus({ repoId: 'owner/checkpoint', current: 3, total: 4, percentage: '75.00' }));
  });
  expect(screen.getByRole('progressbar')).toHaveAttribute('aria-valuenow', '75');
  expect(screen.getByText('3/4')).toBeInTheDocument();
});

test.each([
  [DatasetDownloadModal, 'dataset'], [PolicyDownloadModal, 'model'],
])('download modal shows progress only for the selected repository type (%p, %s)', (Modal, type) => {
  const store = configureStore({ reducer: { editDataset: editDatasetReducer } });
  render(<Provider store={store}><Modal isOpen onClose={jest.fn()} /></Provider>);
  const details = {
    operation: 'download', repo_id: 'owner/checkpoint', repo_type: type,
    transferred_bytes: 2e6, total_bytes: 4e6, percentage: 50,
    eta_seconds: 1, bytes_per_second: 2e6,
  };
  fireEvent.change(screen.getByRole('textbox'), { target: { value: details.repo_id } });
  act(() => {
    store.dispatch(setHFStatus('Downloading'));
    store.dispatch(setDownloadStatus({ repoId: details.repo_id }));
    store.dispatch(setTransferProgress({ ...details, repo_type: type === 'model' ? 'dataset' : 'model' }));
  });
  expect(screen.queryByRole('progressbar')).not.toBeInTheDocument();
  act(() => store.dispatch(setTransferProgress(details)));
  expect(screen.getByText('2.00 / 4.00 MB')).toBeInTheDocument();
  act(() => store.dispatch(setHFStatus('Idle')));
  expect(screen.queryByRole('progressbar')).not.toBeInTheDocument();
});
