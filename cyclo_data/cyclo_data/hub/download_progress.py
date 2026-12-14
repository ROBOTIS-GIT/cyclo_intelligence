# Copyright 2026 ROBOTIS CO., LTD.
# Licensed under the Apache License, Version 2.0

"""Best-effort model progress for the hf download subprocess."""

from collections import deque
import logging
import math
import queue
import re
import time


# hf-xet's network byte count can differ from the model size. Only read
# the aggregate file reconstruction bar, never a per-file or transfer bar.
_BYTE_BAR = re.compile(
    r'^(?:Reconstructing|Downloading) \(incomplete total\.{3}\):'
    r'(?:.*\||\s*\d+%)\s*'
    r'(\d+(?:\.\d+)?)\s*([kKMGT]?)B?\s*/'
)
_UNITS = {'': 1, 'k': 10**3, 'm': 10**6, 'g': 10**9, 't': 10**12}


class ModelDownloadProgress:
    """Use a fixed snapshot size even as the CLI discovers more shards."""

    @classmethod
    def prepare(cls, repo_id, save_dir, endpoint, token, progress_queue):
        try:
            from huggingface_hub import snapshot_download

            files = snapshot_download(
                repo_id=repo_id, repo_type='model', local_dir=save_dir,
                endpoint=endpoint or None, token=token or None, dry_run=True,
            )
            total = sum(f.file_size for f in files)
            cached = sum(f.file_size for f in files if not f.will_download)
            if total > 0 and files[0].commit_hash:
                return cls(files[0].commit_hash, total, cached, progress_queue)
        except Exception as exc:
            # Older clients and some custom endpoints lack dry-run support.
            logging.getLogger(__name__).warning(
                'Model size unavailable (%s), continuing with hf download', type(exc).__name__)
        return None

    def __init__(self, revision, total, cached, progress_queue):
        self.revision = revision
        self.total = total
        self.cached = cached
        self.completed = cached
        self.progress_queue = progress_queue
        self.samples = deque()

    def read_line(self, line):
        match = _BYTE_BAR.match(line)
        if match:
            size = float(match[1]) * _UNITS[match[2].lower()]
            if math.isfinite(size):
                self.completed = min(self.total, max(self.completed, self.cached + round(size)))

    def publish(self):
        now = time.monotonic()
        if self.samples and now - self.samples[-1][0] < 0.5:
            return
        self.samples.append((now, self.completed))
        while len(self.samples) > 1 and now - self.samples[0][0] > 10:
            self.samples.popleft()
        start, initial = self.samples[0]
        elapsed = now - start
        # Tiny config files during CLI startup give wildly inflated ETAs.
        delta = self.completed - initial
        enough_data = delta >= min(10**6, self.total / 100)
        speed = delta / elapsed if elapsed >= 1 and enough_data else 0.0
        remaining = self.total - self.completed
        try:
            self.progress_queue.put_nowait({
                'downloaded_bytes': self.completed,
                'total_bytes': self.total,
                # CLI units are rounded. Only a successful exit means 100%.
                'percentage': min(99.9, self.completed * 100 / self.total),
                'bytes_per_second': speed,
                'eta_seconds': math.ceil(remaining / speed) if speed and remaining else -1,
            })
        except (queue.Full, ValueError, OSError):
            pass
