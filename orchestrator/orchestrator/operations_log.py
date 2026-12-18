"""Mirror the standard bringup console into host-mounted daily incident logs."""

from copy import copy
from datetime import date, datetime
import fcntl
import logging
import os
from pathlib import Path
import re
import sys
import time


_RETENTION_DAYS = 14
_LOCK_WAIT_S = 0.05
_CLEANUP_RETRY_S = 60
_CLOCK_JUMP_S = 24 * 60 * 60
# Backstop for exceptions printed by third-party clients, not a reason to log payloads.
_SECRET_KEY = r'(?:hf[-_]token|access[-_]token|token|password|api[-_]key)'
_CREDENTIAL = re.compile(
    r"""(?i)(\bbearer\s+|\bauthorization["']?\s*:\s*["']?basic\s+|"""
    rf"""--{_SECRET_KEY}\s+|\b{_SECRET_KEY}["']?\s*[:=]\s*)"""
    r'''(?:"(?:\\.|[^"\\])*(?:"|$)|'(?:\\.|[^'\\])*(?:'|$)|[^\s"',;&}]+)'''
)
_URL_USERINFO = re.compile(r"""(?i)(https?://)[^\s/?#"'<>]*@""")
_URL_QUERY = re.compile(r"""(?i)(https?://[^\s?"']+)\?[^\s"']+""")
_ANSI = re.compile(r'\x1b\[[0-9;]*m')
_LEVEL = r'(?P<level>DEBUG|INFO|WARN(?:ING)?|ERROR|FATAL|CRITICAL)'
_SOURCE = r'(?P<source>[\w./:-]+)'
# ROS console, conversion worker and SDK formats. Match only a complete prefix.
_CHILD_HEADERS = (
    re.compile(rf'^\[{_LEVEL}\] \[\d+(?:\.\d+)?\] \[{_SOURCE}\]: '),
    re.compile(rf'^\[{_SOURCE}\] {_LEVEL}: '),
    re.compile(rf'^\d{{4}}-\d\d-\d\d \d\d:\d\d:\d\d(?:[.,]\d+)? - {_SOURCE} - {_LEVEL} - '),
    re.compile(rf'^{_LEVEL}:(?P<source>[\w./-]+):'),
)


def _file_record(record):
    """Unwrap launch output without changing the shared console record."""
    line = copy(record)
    message = _ANSI.sub('', record.getMessage())
    line.name = record.name or 'root'
    process, _, stream = line.name.rpartition('-')
    if process and stream in ('stdout', 'stderr'):
        # A stream is not a severity. ROS writes even INFO messages to stderr.
        line.name, line.levelname = process, stream.upper()
        message = message.removeprefix(f'[{process}] ')
        for header in _CHILD_HEADERS:
            match = header.match(message)
            if match:
                line.name, line.levelname = match['source'], match['level']
                message = message[match.end():]
                break
    line.levelname = {'WARNING': 'WARN', 'CRITICAL': 'FATAL'}.get(line.levelname, line.levelname)
    line.msg, line.args = message, ()
    return line


def redact_credentials(message):
    message = _URL_USERINFO.sub(r'\1[redacted]@', message)
    message = _URL_QUERY.sub(r'\1?[redacted]', message)
    return _CREDENTIAL.sub(r'\1[redacted]', message)


class _IncidentFile(logging.Handler):
    def __init__(self, directory, *, retention_days=_RETENTION_DAYS):
        super().__init__()
        self.directory = Path(directory)
        self._retention_days = retention_days
        self._cleanup_day = None
        self._cleanup_retry_at = 0
        self._clock_offset = None
        self._missed = None
        self._start = None
        self.setFormatter(logging.Formatter(
            '%(local_time)s | %(levelname)-6s | %(name)-24s | %(message)s'))

    def start(self):
        self._start = logging.LogRecord(
            'launch', logging.INFO, __file__, 0, '========== Cyclo launch started | pid=%d ==========',
            (os.getpid(),), None)
        self.handle(self._start)

    def _expire(self, directory_fd, today):
        # Keep today and the preceding N-1 calendar days, even across downtime.
        complete = True
        with os.scandir(directory_fd) as entries:
            for entry in entries:
                if not re.fullmatch(r'\d{4}-\d{2}-\d{2}\.log', entry.name):
                    continue
                try:
                    day = date.fromisoformat(entry.name[:-4])
                except ValueError:
                    continue
                if (today - day).days < self._retention_days:
                    continue
                try:
                    if entry.is_file(follow_symlinks=False):
                        os.unlink(entry.name, dir_fd=directory_fd)
                except FileNotFoundError:
                    continue
                except OSError as exc:
                    complete = False
                    print(f'Cannot remove expired incident log {entry.name}: {exc}', file=sys.stderr)
        return complete

    def format(self, record):
        local = _file_record(record)
        timestamp = datetime.fromtimestamp(record.created).astimezone()
        local.local_time = timestamp.isoformat(timespec='milliseconds')
        line = redact_credentials(super().format(local))
        return line if len(line) <= 16384 else line[:8192] + ' [truncated] ' + line[-8192:]

    def _lock(self, fd):
        # This runs in the launch console filter. Never wait indefinitely for
        # another process, or repeatedly delay the console during an outage.
        deadline = time.monotonic() + _LOCK_WAIT_S
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except BlockingIOError:
                if self._missed is not None or time.monotonic() >= deadline:
                    raise
                time.sleep(0.001)

    def _clean_before_write(self, fd, today, timestamp):
        if not self._retention_days or today == self._cleanup_day:
            return
        now = time.monotonic()
        if now < self._cleanup_retry_at:
            return
        # Elapsed time is legitimate (including a quiet weekend). A sudden
        # wall-clock jump within this launch must not erase recent evidence.
        offset = timestamp - now
        if self._clock_offset is not None and offset - self._clock_offset > _CLOCK_JUMP_S:
            self._cleanup_day = today
            return 'Incident log cleanup deferred: system clock jumped forward'
        self._clock_offset = offset
        try:
            if self._expire(fd, today):
                self._cleanup_day = today
                return
        except OSError as exc:
            print(f'Cannot scan incident logs in {self.directory}: {exc}', file=sys.stderr)
        self._cleanup_retry_at = now + _CLEANUP_RETRY_S
        return 'Incident log cleanup incomplete; will retry'

    def _append(self, fd, record, today, line):
        def opener(name, flags):
            return os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o640, dir_fd=fd)

        warning = self._clean_before_write(fd, today, record.created)
        with open(f'{today}.log', 'a', encoding='utf-8', errors='backslashreplace',
                  opener=opener) as output:
            if self._missed is not None and output.tell():
                # ENOSPC may have left only a prefix of the previous line.
                output.write('\n')
            if self._start is not None and record is not self._start:
                marker = self._start
                started = datetime.fromtimestamp(marker.created).astimezone()
                if started.date() != today:
                    # Replay the marker in today's file, not a backdated event.
                    marker = copy(marker)
                    marker.created = record.created
                    marker.msg += f' | started_at={started.isoformat(timespec="milliseconds")}'
                output.write(self.format(marker) + '\n')
            if self._missed is not None:
                self._notice(output, record, f'Incident log recovered | missed={self._missed}')
            if warning:
                self._notice(output, record, warning)
            output.write(line + '\n')
        self._start = self._missed = None

    def _notice(self, output, record, message):
        notice = logging.LogRecord('launch', logging.WARNING, __file__, 0, message, (), None)
        notice.created = record.created
        output.write(self.format(notice) + '\n')

    def emit(self, record):
        try:
            today = datetime.fromtimestamp(record.created).date()
            line = self.format(record)
            flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
            try:
                fd = os.open(self.directory, flags)
            except FileNotFoundError:
                self.directory.mkdir(mode=0o750, parents=True, exist_ok=True)
                fd = os.open(self.directory, flags)
            try:
                self._lock(fd)
                self._append(fd, record, today, line)
            finally:
                os.close(fd)  # Releases the lock and allows directory replacement.
        except Exception:
            self.handleError(record)

    def handleError(self, record):
        if self._missed is None:
            self._missed = 0
            try:
                print(f'Cannot write incident log in {self.directory}: {sys.exc_info()[1]}',
                      file=sys.stderr)
            except (OSError, ValueError):
                pass  # stderr itself may be closed during shutdown.
        if record is not self._start:
            self._missed += 1


class _ConsoleMirror:
    def __init__(self, sink):
        self.sink = sink

    def filter(self, record):
        self.sink.handle(record)
        return True  # Never suppress or reformat the original launch output.


def enable_operations_log():
    from launch.logging import launch_config

    directory = os.environ.get('CYCLO_OPERATIONS_LOG_DIR')
    if not directory:
        return
    screen = launch_config.get_screen_handler()
    if any(isinstance(f, _ConsoleMirror) for f in screen.filters):
        return
    try:
        days = int(os.environ.get('CYCLO_OPERATIONS_LOG_RETENTION_DAYS') or _RETENTION_DAYS)
        if days < 1:
            raise ValueError
    except ValueError:
        print('Invalid CYCLO_OPERATIONS_LOG_RETENTION_DAYS; automatic cleanup disabled', file=sys.stderr)
        days = None
    sink = _IncidentFile(directory, retention_days=days)
    screen.addFilter(_ConsoleMirror(sink))
    sink.start()
