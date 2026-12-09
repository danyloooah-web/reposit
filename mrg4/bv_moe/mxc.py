import contextlib
import torch

MXC_ON = False
MXC_FREE_GIB = 16.0
MXC_MAX_GIB = 20.0
MXC_MIN_SIGHTS = 2
MXC_BOOT_EXTRA_GIB = 5.0


class _S:
    stock = None
    cache = {}
    sights = {}
    bytes = 0
    closed = set()
    said = []
    scope = None


def _say(msg):
    _S.said.append(msg)
    print(f"[bv_mxc] {msg}", flush=True)


def _capturing():
    try:
        return torch.cuda.is_current_stream_capturing()
    except Exception:
        return False


def _phase():
    if _S.scope is None:
        try:
            from sglang.srt.model_executor.runner_utils.prefill_graph import is_in_prefill_graph_scope
            _S.scope = is_in_prefill_graph_scope
        except Exception:
            _S.scope = False
    if _S.scope is False:
        return "boot"
    try:
        return "boot" if _S.scope() else "serve"
    except Exception:
        return "boot"


def _free_bytes(device):
    try:
        return torch.cuda.mem_get_info(device)[0]
    except Exception:
        return 0


def _key(words, scales, out):
    return (words.data_ptr(), tuple(words.shape), scales.data_ptr(), tuple(out.shape), out.dtype, out.device.index)


def _unpack(words, scales, out):
    if not MXC_ON:
        return _S.stock(words, scales, out)
    key = _key(words, scales, out)
    hit = _S.cache.get(key)
    if hit is not None:
        return hit
    n = _S.sights[key] = _S.sights.get(key, 0) + 1
    if n < MXC_MIN_SIGHTS or _capturing():
        return _S.stock(words, scales, out)
    phase = _phase()
    if phase in _S.closed:
        return _S.stock(words, scales, out)
    need = out.numel() * out.element_size()
    gib = 1 << 30
    reserve = MXC_FREE_GIB + (MXC_BOOT_EXTRA_GIB if phase == "boot" else 0.0)
    free = _free_bytes(out.device)
    if _S.bytes + need > MXC_MAX_GIB * gib or free - need < reserve * gib:
        _S.closed.add(phase)
        _say(f"MXC: cache closed ({phase}) at {len(_S.cache)} entries ({_S.bytes / gib:.1f} GiB): "
             f"{free / gib:.1f} GiB free, reserve {reserve} GiB, cap {MXC_MAX_GIB} GiB")
        return _S.stock(words, scales, out)
    t = _S.stock(words, scales, torch.empty(out.shape, dtype=out.dtype, device=out.device))
    _S.cache[key] = t
    _S.bytes += need
    _say(f"MXC: cached {tuple(out.shape)} BF16 experts ({phase}; entry {len(_S.cache)}, {_S.bytes / gib:.1f} GiB, "
         f"{(free - need) / gib:.1f} GiB free after it)")
    return t


@contextlib.contextmanager
def routed():
    from bv_base import grouped as g
    if g.unpack is _unpack:
        yield
        return
    if _S.stock is None:
        _S.stock = g.unpack
    if g.unpack is not _S.stock:
        raise RuntimeError("grouped.unpack is not stock's at entry")
    g.unpack = _unpack
    try:
        yield
    finally:
        g.unpack = _S.stock
