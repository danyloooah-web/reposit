import contextlib
import torch
from bv_core import levlog

SCI_ON = True


class _S:
    memo = []
    served = 0
    stock = None
    ok = SCI_ON
    why = "the same conversion, once a forward"


def start():
    _S.memo.clear()


def _as(t, dtype):
    if t.dtype is dtype:
        return t
    for src, out in _S.memo:
        if out.dtype is dtype and (src is t or (src.data_ptr() == t.data_ptr() and src.shape == t.shape and src.dtype is t.dtype and src.stride() == t.stride())):
            _S.served += 1
            return out
    out = t.to(dtype)
    _S.memo.append((t, out))
    return out


def _gather_scatter(hidden_states, sconv_cache, track_conv_indices, mask, dst_indices):
    on = levlog.arm("SCI") is not False
    levlog.count("SCI", on)
    return _S.stock(hidden_states=hidden_states, sconv_cache=sconv_cache, track_conv_indices=_as(track_conv_indices, torch.int32) if on else track_conv_indices, mask=mask, dst_indices=_as(dst_indices, torch.int64) if on else dst_indices)


def _module():
    try:
        from sglang.srt.models.inkling_common import sconv
    except Exception:
        return None
    return sconv if hasattr(sconv, "fused_gather_scatter_to_sconv_cache") else None


@contextlib.contextmanager
def routed(prefill):
    if not SCI_ON or not prefill:
        yield
        return
    m = _module()
    if m is None or m.fused_gather_scatter_to_sconv_cache is _gather_scatter:
        yield
        return
    saved = _S.stock = m.fused_gather_scatter_to_sconv_cache
    m.fused_gather_scatter_to_sconv_cache = _gather_scatter
    try:
        yield
    finally:
        m.fused_gather_scatter_to_sconv_cache = saved
