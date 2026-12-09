import threading
import traceback
from collections import deque


class _S:
    cv = threading.Condition()
    jobs = deque()
    pending = 0
    tokens = 0
    errors = {}
    thread = None


def _run():
    while True:
        with _S.cv:
            while not _S.jobs:
                _S.cv.wait()
            token, fn = _S.jobs.popleft()
        failed = None
        try:
            fn()
        except BaseException as exc:
            traceback.clear_frames(exc.__traceback__)
            failed = exc
        with _S.cv:
            if failed is not None:
                _S.errors[token] = failed
            _S.pending -= 1
            _S.cv.notify_all()


def _start_locked():
    if _S.thread is None:
        _S.thread = threading.Thread(target=_run, daemon=True, name="bv_dgjit")
        _S.thread.start()


def submit(fn):
    with _S.cv:
        _S.tokens += 1
        _S.jobs.append((_S.tokens, fn))
        _S.pending += 1
        _S.cv.notify_all()
        return _S.tokens


def start():
    with _S.cv:
        _start_locked()


def join(token=None):
    with _S.cv:
        if _S.pending:
            _start_locked()
        while _S.pending:
            _S.cv.wait()
        error = None if token is None else _S.errors.get(token)
    if error is not None:
        raise error
