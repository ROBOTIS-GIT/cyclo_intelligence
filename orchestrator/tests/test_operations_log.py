from datetime import datetime, timedelta
import errno
import fcntl
import logging
import multiprocessing
import os
import sys
import time
from types import SimpleNamespace

import pytest

from orchestrator.operations_log import _IncidentFile, enable_operations_log


@pytest.fixture
def seoul_time(monkeypatch):
    try:
        with monkeypatch.context() as env:
            env.setenv('TZ', 'Asia/Seoul')
            time.tzset()
            yield
    finally:
        time.tzset()


@pytest.mark.parametrize('name, message, level, source, body', [
    ('cyclo_data-2-stderr', '[cyclo_data-2] \x1b[0m[INFO] [123.456] [cyclo_data]: Saved\x1b[0m',
     'INFO', 'cyclo_data', 'Saved'),
    ('cyclo_data-2-stderr', '[cyclo_data-2] [MP4_CONVERSION_WORKER] WARNING: Slow disk',
     'WARN', 'MP4_CONVERSION_WORKER', 'Slow disk'),
    ('runtime-1-stderr', '[runtime-1] 2026-12-15 12:41:19 - zenoh_ros2_sdk.engine - ERROR - Timeout',
     'ERROR', 'zenoh_ros2_sdk.engine', 'Timeout'),
    ('runtime-1-stderr', '[runtime-1] ERROR:main_runtime.service_handler:callback failed: reason',
     'ERROR', 'main_runtime.service_handler', 'callback failed: reason'),
    ('runtime-1-stderr', '[runtime-1] CRITICAL:root:crash', 'FATAL', 'root', 'crash'),
    ('runtime-1-stdout', '[runtime-1] ERROR: malformed input', 'STDOUT', 'runtime-1', 'ERROR: malformed input'),
    ('runtime-1-stderr', '[runtime-1]   File "model.py", line 5',
     'STDERR', 'runtime-1', '  File "model.py", line 5'),
    ('worker-2-stdout', '[worker-2] [unknown] [1.2] [custom]: raw text',
     'STDOUT', 'worker-2', '[unknown] [1.2] [custom]: raw text'),
    ('launch', 'process exited', 'WARN', 'launch', 'process exited'),
    (None, 'no logger name', 'WARN', 'root', 'no logger name'),
])
def test_columns_preserve_source_and_payload(tmp_path, seoul_time, name, message, level, source, body):
    sink = _IncidentFile(tmp_path)
    record = logging.LogRecord(name, logging.WARNING, __file__, 1, '%s', (message,), None)
    record.created, record.msecs = 0.125, 125
    try:
        assert sink.format(record) == f'1970-01-01T09:00:00.125+09:00 | {level:<6} | {source:<24} | {body}'
    finally:
        sink.close()
    assert (record.name, record.levelname, record.getMessage()) == (name, 'WARNING', message)


def _record(when, message):
    return logging.makeLogRecord({'name': 'test', 'msg': message, 'created': when.timestamp()})


def _write(directory, label, count):
    sink = _IncidentFile(directory)
    try:
        for i in range(count):
            when = datetime(2026, 12, 15, 23, 59, 35) + timedelta(seconds=i)
            sink.handle(_record(when, f'{label}:{i}'))
    finally:
        sink.close()


def test_two_launches_cross_midnight_without_losing_or_duplicating_lines(tmp_path):
    processes = [multiprocessing.get_context('spawn').Process(
        target=_write, args=(tmp_path, label, 50)) for label in ('a', 'b')]
    for p in processes:
        p.start()
    for p in processes:
        p.join(10)
        assert p.exitcode == 0
    files = sorted(tmp_path.iterdir())
    assert [f.name for f in files] == ['2026-12-15.log', '2026-12-16.log']
    for f, start in zip(files, [0, 25]):
        lines = f.read_text().splitlines()
        assert all(line.startswith(f.stem + 'T') for line in lines)
        assert sorted(line.split()[-1] for line in lines) == sorted(
            f'{label}:{i}' for label in ('a', 'b') for i in range(start, start + 25))


def test_local_midnight_and_calendar_retention_after_downtime(tmp_path, seoul_time):
    for day in ('2025-01-01', '2026-12-01', '2026-12-02', '2026-12-03', '2026-12-15'):
        (tmp_path / f'{day}.log').write_text('earlier\n')
    untouched = ['operations.log', 'operations.log.1', '2026-02-30.log',
                 '2026-11-01.log.tmp', '2026-12-30.log', 'notes.txt']
    for name in untouched:
        (tmp_path / name).write_text('not expired')
    (tmp_path / '2026-11-01.log').symlink_to('notes.txt')
    (tmp_path / '2026-11-02.log').mkdir()
    sink = _IncidentFile(tmp_path)
    try:
        sink.handle(_record(datetime(2026, 12, 15, 23, 59, 59, 999000), 'late'))
        assert not (tmp_path / '2025-01-01.log').exists()
        assert not (tmp_path / '2026-12-01.log').exists()
        assert (tmp_path / '2026-12-02.log').exists()
        sink.handle(_record(datetime(2026, 12, 16), 'early'))
    finally:
        sink.close()
    assert not (tmp_path / '2026-12-02.log').exists()
    assert (tmp_path / '2026-12-03.log').exists()
    assert (tmp_path / '2026-12-15.log').read_text().startswith('earlier\n2026-12-15T23:59:59.999+09:00')
    today = tmp_path / '2026-12-16.log'
    assert today.read_text().startswith('2026-12-16T00:00:00.000+09:00')
    assert today.stat().st_mode & 0o007 == 0
    assert all((tmp_path / name).read_text() == 'not expired' for name in untouched)
    assert (tmp_path / '2026-11-01.log').is_symlink()
    assert (tmp_path / '2026-11-02.log').is_dir()


def test_cleanup_failure_does_not_stop_today_or_skip_other_files(tmp_path, capsys, monkeypatch):
    expired = tmp_path / '2026-11-01.log'
    protected = tmp_path / '2026-11-02.log'
    expired.touch()
    protected.touch()
    unlink = os.unlink

    def deny_one(name, **kwargs):
        if name == protected.name:
            raise PermissionError('protected')
        unlink(name, **kwargs)

    monkeypatch.setattr(os, 'unlink', deny_one)
    _write(tmp_path, 'event', 2)
    assert not expired.exists()
    assert protected.exists()
    assert capsys.readouterr().err.count('Cannot remove expired incident log 2026-11-02.log') == 1
    assert (tmp_path / '2026-12-15.log').read_text().count('event:') == 2


def test_unwritable_mirror_never_follows_symlink(tmp_path, capsys):
    target = tmp_path / 'notes.txt'
    target.write_text('untouched')
    (tmp_path / '2026-12-15.log').symlink_to(target)
    _write(tmp_path, 'fail', 2)
    assert target.read_text() == 'untouched'
    assert capsys.readouterr().err.count('Cannot write incident log') == 1


@pytest.mark.parametrize('days', ['2', '0', '-1', 'invalid'])
def test_launch_separator_and_retention_setting(tmp_path, monkeypatch, capsys, days):
    monkeypatch.setenv('CYCLO_OPERATIONS_LOG_DIR', str(tmp_path))
    monkeypatch.setenv('CYCLO_OPERATIONS_LOG_RETENTION_DAYS', days)
    old = tmp_path / f'{datetime.now().date() - timedelta(days=2)}.log'
    old.touch()
    for i in range(2):
        screen = logging.StreamHandler()
        config = SimpleNamespace(get_screen_handler=lambda: screen)
        monkeypatch.setitem(sys.modules, 'launch.logging', SimpleNamespace(launch_config=config))
        enable_operations_log()
        enable_operations_log()
        assert len(screen.filters) == 1
        try:
            screen.handle(_record(datetime.now(), f'command-{i}'))
        finally:
            screen.filters[0].sink.close()
    assert old.exists() == (days != '2')
    console = capsys.readouterr().err
    assert ('automatic cleanup disabled' in console) == (days != '2')
    assert 'Cyclo launch started' not in console
    assert 'command-0' in console and 'command-1' in console
    lines = [line for path in sorted(tmp_path.glob('*.log')) for line in path.read_text().splitlines()]
    assert len(lines) == 4
    for offset in (0, 2):
        assert f'Cyclo launch started | pid={os.getpid()}' in lines[offset]
        assert lines[offset + 1].endswith(f'command-{offset // 2}')


def test_large_record_keeps_reason_and_does_not_modify_console_record(tmp_path):
    sink = _IncidentFile(tmp_path)
    record = logging.makeLogRecord({'name': 'test', 'msg': 'x' * 100_000 + ': reason'})
    try:
        sink.handle(record)
    finally:
        sink.close()
    text = next(tmp_path.glob('*.log')).read_text()
    assert ' [truncated] ' in text and text.endswith(': reason\n')
    assert len(text) < 17_000
    assert len(record.getMessage()) > 100_000


def test_file_masks_authentication_and_signed_urls_without_changing_console(tmp_path):
    sink = _IncidentFile(tmp_path)
    message = ('HTTP 401 Authorization: Bearer private-token '
               'https://example.org/model?X-Amz-Signature=private-signature&x=secret '
               '{"access_token": "private-value"} request_id=42')
    record = logging.makeLogRecord({'name': 'worker', 'msg': message})
    try:
        sink.handle(record)
    finally:
        sink.close()
    saved = next(tmp_path.glob('*.log')).read_text()
    assert 'HTTP 401' in saved and 'request_id=42' in saved
    assert 'private-' not in saved and 'secret' not in saved
    assert record.getMessage() == message


def test_redact_url_credentials_and_quoted_or_cli_secrets(tmp_path):
    message = ('https://user:private-url@host:123/path?x=private-param '
               '--token private-cli --api-key="private key" '
               "password='a private phrase' " '{"token": "a private token"} request_id=42')
    sink = _IncidentFile(tmp_path)
    try:
        line = sink.format(_record(datetime.now(), message))
    finally:
        sink.close()
    assert 'private' not in line and 'user:' not in line
    assert 'host:123/path' in line and 'request_id=42' in line


def test_cleanup_frees_space_before_first_append(tmp_path, monkeypatch):
    expired = tmp_path / '2026-11-01.log'
    expired.touch()
    original = os.open

    def disk_full(name, flags, *args, **kwargs):
        if flags & os.O_APPEND and expired.exists():
            raise OSError(errno.ENOSPC, 'full')
        return original(name, flags, *args, **kwargs)

    monkeypatch.setattr(os, 'open', disk_full)
    _write(tmp_path, 'first', 1)
    assert not expired.exists()
    assert 'first:0' in (tmp_path / '2026-12-15.log').read_text()


def test_log_recovers_after_unavailable_directory_and_reports_each_outage(tmp_path, monkeypatch, capsys):
    folder = tmp_path / 'logs'
    folder.touch()
    screen = logging.StreamHandler()
    config = SimpleNamespace(get_screen_handler=lambda: screen)
    monkeypatch.setitem(sys.modules, 'launch.logging', SimpleNamespace(launch_config=config))
    monkeypatch.setenv('CYCLO_OPERATIONS_LOG_DIR', str(folder))
    enable_operations_log()
    assert len(screen.filters) == 1
    try:
        now = datetime.now()
        screen.handle(_record(now, 'missed'))
        folder.unlink()
        screen.handle(_record(now, 'first recovery'))
        first = folder / f'{now.date()}.log'
        assert 'Cyclo launch started' in first.read_text()
        assert 'first recovery' in first.read_text()
        assert 'missed=1' in first.read_text()
        folder.rename(tmp_path / 'previous')
        folder.touch()
        screen.handle(_record(now, 'second failure'))
        folder.unlink()
        screen.handle(_record(now, 'second recovery'))
        assert 'second recovery' in first.read_text()
        assert 'missed=1' in first.read_text()
        assert 'second recovery' not in (tmp_path / 'previous' / first.name).read_text()
        console = capsys.readouterr().err
        assert console.count('Cannot write incident log') == 2
        assert 'second failure' in console
    finally:
        screen.filters[0].sink.close()


def test_startup_outage_recovered_after_midnight(tmp_path, seoul_time, monkeypatch):
    folder = tmp_path / 'blocked'
    folder.touch()
    sink = _IncidentFile(folder)
    try:
        started = datetime(2026, 12, 31, 23, 59, 59)
        with monkeypatch.context() as clock:
            clock.setattr(time, 'time', started.timestamp)
            clock.setattr(time, 'time_ns', lambda: int(started.timestamp() * 1e9))
            sink.start()
        sink.handle(_record(started, 'first failure'))
        folder.unlink()
        sink.handle(_record(datetime(2027, 1, 1), 'available'))
        text = (folder / '2027-01-01.log').read_text()
        assert all(line.startswith('2027-01-01T') for line in text.splitlines())
        assert text.count('Cyclo launch started') == 1
        assert 'started_at=2026-12-31T23:59:59.000+09:00' in text
        assert 'missed=1' in text and 'available' in text
    finally:
        sink.close()


def test_unexpected_clock_jump_does_not_expire_history(tmp_path):
    sink = _IncidentFile(tmp_path)
    try:
        for day in range(3, 17):
            sink.handle(_record(datetime(2026, 12, day), 'history'))
        sink.handle(_record(datetime(2027, 12, 16), 'clock jumped'))
        sink.handle(_record(datetime(2027, 12, 17), 'still ahead'))
        assert len(list(tmp_path.glob('2026-*.log'))) == 14
        assert 'clock jumped' in (tmp_path / '2027-12-16.log').read_text()
        sink.handle(_record(datetime(2026, 12, 17), 'corrected'))
        assert not (tmp_path / '2026-12-03.log').exists()
        assert (tmp_path / '2026-12-04.log').exists()
    finally:
        sink.close()


def test_long_quiet_period_is_not_a_clock_jump(tmp_path, monkeypatch):
    sink = _IncidentFile(tmp_path)
    try:
        now = 10.0
        monkeypatch.setattr(time, 'monotonic', lambda: now)
        sink.handle(_record(datetime(2026, 12, 1), 'before downtime'))
        now += 20 * 86400
        sink.handle(_record(datetime(2026, 12, 21), 'after downtime'))
        assert not (tmp_path / '2026-12-01.log').exists()
        assert 'deferred' not in (tmp_path / '2026-12-21.log').read_text()
    finally:
        sink.close()


def test_cleanup_scan_is_retried_after_transient_failure(tmp_path, monkeypatch):
    sink = _IncidentFile(tmp_path)
    old = tmp_path / '2026-11-01.log'
    old.touch()
    original = os.scandir
    scans = []

    def flaky(fd):
        scans.append(fd)
        if len(scans) == 1:
            raise PermissionError('denied')
        return original(fd)

    try:
        now = 10.0
        monkeypatch.setattr(time, 'monotonic', lambda: now)
        monkeypatch.setattr(os, 'scandir', flaky)
        for _ in range(3):
            sink.handle(_record(datetime(2026, 12, 16), 'event'))
        assert old.exists() and len(scans) == 1
        now += 61
        sink.handle(_record(datetime(2026, 12, 16, 0, 1, 1), 'event'))
        assert not old.exists() and len(scans) == 2
        assert (tmp_path / '2026-12-16.log').read_text().count('event') == 4
    finally:
        sink.close()


def test_contended_lock_does_not_stall_launch_indefinitely(tmp_path, monkeypatch, capsys):
    lock = os.open(tmp_path, os.O_DIRECTORY)
    sink = _IncidentFile(tmp_path)
    # Refuse any blocking call even if the implementation regresses.
    flock = fcntl.flock
    flock(lock, fcntl.LOCK_EX)

    def checked(fd, flags):
        if flags & fcntl.LOCK_EX and not flags & fcntl.LOCK_NB:
            raise AssertionError('blocking lock')
        flock(fd, flags)

    monkeypatch.setattr(fcntl, 'flock', checked)
    try:
        now = datetime.now()
        path = tmp_path / f'{now.date()}.log'
        path.write_text('partial')
        sink.handle(_record(now, 'locked'))
        flock(lock, fcntl.LOCK_UN)
        sink.handle(_record(now, 'unlocked'))
        assert path.read_text().splitlines()[1].endswith('missed=1')
        assert 'blocking lock' not in capsys.readouterr().err
    finally:
        os.close(lock)
        sink.close()
