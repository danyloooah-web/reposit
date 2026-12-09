import contextlib
import os

_KEY = "TORCH_SYMM_MEM_DISABLE_MULTICAST"


@contextlib.contextmanager
def no_multicast():
    prior = os.environ.get(_KEY)
    os.environ[_KEY] = "1"
    try:
        yield
    finally:
        if prior is None:
            os.environ.pop(_KEY, None)
        else:
            os.environ[_KEY] = prior


def bound(handle):
    try:
        return bool(getattr(handle, "multicast_ptr", None))
    except Exception:
        return None
