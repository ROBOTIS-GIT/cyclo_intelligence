import { useSelector } from 'react-redux';
import HFStatus from '../constants/HFStatus';

export function DownloadStatusText({ repoId }) {
  return useSelector(({ editDataset: { hfTransfer } }) => {
    if (hfTransfer.status !== HFStatus.DOWNLOADING) return 'Starting download...';
    return ((!repoId || repoId === hfTransfer.repo_id) && hfTransfer.message) || 'Downloading...';
  });
}

const formatEta = (seconds) => {
  if (!Number.isFinite(seconds) || seconds < 0) return 'Calculating…';
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.floor((seconds % 3600) / 60);
  const pad = (n) => String(n).padStart(2, '0');
  return [hours || null, pad(minutes), pad(seconds % 60)].filter(Boolean).join(':');
};

export default function TransferProgress({ operation, repoType, repoId }) {
  const progress = useSelector((state) => state.editDataset.hfTransfer);
  const uploading = operation === 'upload';
  if (progress.status !== (uploading ? HFStatus.UPLOADING : HFStatus.DOWNLOADING) ||
      progress.operation !== operation || (repoType && progress.repo_type !== repoType) ||
      (repoId && progress.repo_id !== repoId)) return null;
  // Keep the file-based display for servers that only publish HFOperationStatus.
  const { transferred_bytes, total_bytes, bytes_per_second, eta_seconds } = progress;
  if (!total_bytes && (!uploading || !progress.progress_total)) return null;

  const percentage = progress.progress_percentage;
  const unit = total_bytes < 1e9 ? 'MB' : 'GB';
  const size = (bytes) => (bytes / (unit === 'GB' ? 1e9 : 1e6)).toFixed(2);

  return (
    <div className="w-full flex flex-col gap-2 text-sm tabular-nums text-gray-600">
      <div className="flex items-center gap-3">
        <div
          role="progressbar"
          aria-label={uploading ? 'Upload progress' : 'Download progress'}
          aria-valuenow={percentage}
          className="flex-1 min-w-0 h-3 overflow-hidden rounded-full bg-gray-200"
        >
          <div
            className="h-full rounded-full bg-blue-500 transition-all duration-300 ease-out"
            style={{ width: `${percentage}%` }}
          />
        </div>
        <span className="font-semibold text-blue-600">{percentage.toFixed(1)}%</span>
      </div>
      {total_bytes ? (
        <div className="flex flex-wrap gap-x-4 gap-y-1">
          <span className="mr-auto">
            {uploading && '≈ '}{size(transferred_bytes)} / {size(total_bytes)} {unit}
          </span>
          {bytes_per_second > 0 && <span>{(bytes_per_second / 1e6).toFixed(1)} MB/s</span>}
          <span>ETA {formatEta(eta_seconds)}</span>
        </div>
      ) : (
        <span>{progress.progress_current}/{progress.progress_total}</span>
      )}
    </div>
  );
}
