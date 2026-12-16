# Copyright 2026 ROBOTIS CO., LTD.
# Licensed under the Apache License, Version 2.0

"""Best-effort byte estimates for Hugging Face model and dataset transfers."""

from collections import deque
import logging
import math
from pathlib import Path
import queue
import re
import time


# Only the aggregate reconstruction bar counts downloaded file bytes.
_SIZE = r'(\d+(?:\.\d+)?)\s*([kKMGT]?)B?'
_DOWNLOAD = re.compile(
    r'^(?:Reconstructing|Downloading) \(incomplete total\.{3}\):'
    r'(?:.*\||\s*\d+%)\s*' + _SIZE + r'\s*/'
)
# Large-folder reports count pre-uploaded and committed files cumulatively.
_REPORT = re.compile(r'(?:pre-uploaded|committed):\s*\d+/\d+\s+\(' + _SIZE + r'/')
# The streaming uploader prints a transfer total followed by an optional rate.
_UPLOAD = re.compile(r'^Uploading\s+.*?[\d,]+\s*/\s*[\d,]+ files\s+' + _SIZE + r'(?=\s|$)')
_UNITS = {'': 1, 'k': 10**3, 'm': 10**6, 'g': 10**9, 't': 10**12}


class TransferProgress:
    """Track one request, using a fixed denominator and recent progress samples."""

    @classmethod
    def for_download(cls, repo_id, repo_type, save_dir, endpoint, token, progress_queue):
        cls._enqueue(progress_queue, {'message': 'Checking files and local cache...'})
        try:
            from huggingface_hub import snapshot_download

            files = snapshot_download(
                repo_id=repo_id, repo_type=repo_type, local_dir=save_dir,
                endpoint=endpoint or None, token=token or None, dry_run=True,
            )
            total = sum(f.file_size for f in files)
            cached = sum(f.file_size for f in files if not f.will_download)
            if total > 0 and files[0].commit_hash:
                return cls(files[0].commit_hash, total, cached, progress_queue)
        except Exception as exc:
            # Older clients and some custom endpoints lack dry-run support.
            logging.getLogger(__name__).warning(
                'Snapshot size unavailable (%s), continuing with hf download', type(exc).__name__)
        cls._enqueue(progress_queue, {'message': 'Downloading (total size unavailable)'})
        return None

    @staticmethod
    def _enqueue(progress_queue, update):
        try:
            progress_queue.put_nowait(update)
        except (queue.Full, ValueError, OSError):
            pass

    @classmethod
    def for_upload(cls, local_dir, progress_queue):
        if progress_queue is None:
            return None
        try:
            root = Path(local_dir)
            # Match the Hub's default exclusions, including nested repositories.
            total = 0
            for path in root.rglob('*'):
                relative = path.relative_to(root)
                if '.git' in relative.parts or '/.cache/huggingface/' in f'/{relative.as_posix()}/':
                    continue
                if path.is_file():
                    total += path.stat().st_size
            if total:
                return cls(None, total, 0, progress_queue)
        except OSError as exc:
            logging.getLogger(__name__).warning(
                'Folder size unavailable (%s), continuing with upload', type(exc).__name__)
        return None

    def __init__(self, revision, total, cached, progress_queue):
        self.revision = revision
        self.total = total
        self.cached = cached
        self.completed = cached
        self.progress_queue = progress_queue
        self.samples = deque()

    def _advance(self, match):
        size = float(match[1]) * _UNITS[match[2].lower()]
        if math.isfinite(size):
            self.completed = min(self.total, max(self.completed, self.cached + round(size)))

    def read_line(self, line):
        match = _DOWNLOAD.match(line)
        if match:
            self._advance(match)

    def upload_report(self, line, counts):
        # These stages overlap. Counting both would double-count large files.
        for match in _REPORT.finditer(line):
            self._advance(match)
        self.publish(counts)

    def publish(self, counts=None):
        now = time.monotonic()
        if self.samples and now - self.samples[-1][0] < 0.5:
            return
        self.samples.append((now, self.completed))
        while len(self.samples) > 1 and now - self.samples[0][0] > 10:
            self.samples.popleft()
        start, initial = self.samples[0]
        elapsed = now - start
        # Tiny config files during startup give wildly inflated ETAs.
        delta = self.completed - initial
        enough_data = delta >= min(10**6, self.total / 100)
        speed = delta / elapsed if elapsed >= 1 and enough_data else 0.0
        remaining = self.total - self.completed
        self._enqueue(self.progress_queue, {
            **(counts or {}),
            'transferred_bytes': self.completed,
            'total_bytes': self.total,
            # Hub units are rounded. Only a successful result means 100%.
            'percentage': min(99.9, self.completed * 100 / self.total),
            'bytes_per_second': speed,
            'eta_seconds': math.ceil(remaining / speed) if speed and remaining else -1,
        })


class UploadProgressStream:
    """Observe the Hub's live upload display inside the single-task worker."""

    def __init__(self, stream, progress):
        self.stream = stream
        self.progress = progress

    def __getattr__(self, name):
        return getattr(self.stream, name)

    def isatty(self):
        # Without a terminal the Hub suppresses its half-second display.
        return True

    def write(self, text):
        for line in text.splitlines():
            line = line.removeprefix('\x1b[K').strip()
            if line.startswith('Uploading '):
                match = _UPLOAD.match(line)
                if match:
                    self.progress._advance(match)
                self.progress.publish()
        return self.stream.write(text)
