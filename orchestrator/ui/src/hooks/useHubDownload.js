import { useState } from 'react';
import { useSelector } from 'react-redux';
import toast from 'react-hot-toast';
import HFStatus from '../constants/HFStatus';

// A download modal may be open while another tab owns the single Hub worker.
export default function useHubDownload(controlHfServer, repoId, repoType, localDir) {
  const transfer = useSelector((state) => state.editDataset.hfTransfer);
  const [jobId, setJobId] = useState(null);
  const [pending, setPending] = useState(false);
  const matches = transfer.operation === 'download' && transfer.repo_id === repoId &&
    (!transfer.repo_type || transfer.repo_type === repoType) &&
    (!transfer.local_path || transfer.local_path === localDir);
  const active = matches && transfer.status === HFStatus.DOWNLOADING;
  const ready = [HFStatus.IDLE, HFStatus.SUCCESS, HFStatus.FAILED].includes(transfer.status);

  const run = async (mode) => {
    setPending(true);
    try {
      if (mode === 'cancel') {
        await controlHfServer(mode, repoId, repoType);
        toast.success('Download cancelled.');
      } else {
        setJobId(null);
        const result = await controlHfServer(mode, repoId, repoType, localDir);
        setJobId(result.job_id || '');
        toast.success(`Download started for ${repoId}!`);
      }
    } catch (error) {
      toast.error(`Failed to ${mode} ${repoType}: ${error.message}`);
    } finally {
      setPending(false);
    }
  };

  return {
    isDownloading: pending || active,
    canDownload: !pending && ready,
    canCancel: !pending && active,
    completed: matches && transfer.status === HFStatus.SUCCESS && jobId === (transfer.job_id || ''),
    start: () => run('download'),
    cancel: () => run('cancel'),
  };
}
