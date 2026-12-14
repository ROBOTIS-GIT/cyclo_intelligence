import { useSelector } from 'react-redux';

const formatEta = (seconds) => {
  if (!Number.isFinite(seconds) || seconds < 0) return 'Calculating…';
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.floor((seconds % 3600) / 60);
  const pad = (n) => String(n).padStart(2, '0');
  return [hours || null, pad(minutes), pad(seconds % 60)].filter(Boolean).join(':');
};

export default function ModelDownloadProgress() {
  const progress = useSelector((state) => state.editDataset.modelDownloadProgress);
  if (!progress) return null;

  const { downloaded_bytes, total_bytes, percentage, bytes_per_second, eta_seconds } = progress;
  const unit = total_bytes < 1e9 ? 'MB' : 'GB';
  const size = (bytes) => (bytes / (unit === 'GB' ? 1e9 : 1e6)).toFixed(2);

  return (
    <div className="w-full flex flex-col gap-2 text-sm tabular-nums text-gray-600">
      <div className="flex items-center gap-3">
        <div
          role="progressbar"
          aria-label="Model download progress"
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
      <div className="flex flex-wrap gap-x-4 gap-y-1">
        <span className="mr-auto">{size(downloaded_bytes)} / {size(total_bytes)} {unit}</span>
        {bytes_per_second > 0 && <span>{(bytes_per_second / 1e6).toFixed(1)} MB/s</span>}
        <span>ETA {formatEta(eta_seconds)}</span>
      </div>
    </div>
  );
}
