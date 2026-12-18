"""Correlate recorder diagnostics without sharing mutable state between commands."""

from contextlib import contextmanager
from contextvars import ContextVar


_request_id = ContextVar('recording_request_id', default='')


@contextmanager
def recording_request(request_id):
    token = _request_id.set(request_id)
    try:
        yield
    finally:
        _request_id.reset(token)


def recording_message(message):
    request_id = _request_id.get()
    return f'{message} | request_id={request_id}' if request_id else message
