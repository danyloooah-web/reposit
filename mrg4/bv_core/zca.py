import contextlib
import torch
from bv_core import pushar, symm

try:
    from bv_core import arf
except ImportError:
    arf = None
ZCA_ON = True
ZCA2_ON = True
ZCA2_GATE_AFTER = 48
ZCA_MIN_ROWS = 513
ZCA_MAX_ROWS = 32768


class _S:
    stock = None
    buf = None
    bound = None
    failed = False
    said = []
    stock_input = None
    stock_reduce = None
    module = None
    v2 = {}
    sights = {}


def _say(msg):
    _S.said.append(msg)
    print(f"[bv_zca] {msg}", flush=True)


def _on_sm90(x):
    return x.is_cuda and torch.cuda.get_device_capability(x.device)[0] == 9


def _capturing():
    try:
        return torch.cuda.is_current_stream_capturing()
    except Exception:
        return False


def _agree(group, ok, device):
    import torch.distributed as dist
    flag = torch.tensor([1 if ok else 0], dtype=torch.int32, device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group.device_group)
    return int(flag.item()) == 1


def _symm_empty(numel, device):
    import torch.distributed._symmetric_memory as symm_mem
    with torch.inference_mode(False), torch.no_grad():
        return symm_mem.empty(numel, dtype=torch.bfloat16, device=device)


def _rendezvous(buf, group):
    import torch.distributed._symmetric_memory as symm_mem
    return symm_mem.rendezvous(buf, group.device_group.group_name)


def _build(group, width, device):
    buf, why = None, ""
    try:
        buf = _symm_empty(ZCA_MAX_ROWS * width, device)
    except Exception as e:
        why = f"allocation: {type(e).__name__}: {str(e)[:160]}"
    if not _agree(group, buf is not None, device):
        _S.failed = True
        _say(f"ZCA OFF: {why or 'the other rank could not allocate'}")
        return
    ok = False
    try:
        with symm.no_multicast():
            handle = _rendezvous(buf, group)
        ok = handle is not None
        why = "" if ok else "no handle"
        _S.bound = symm.bound(handle)
    except Exception as e:
        why = f"rendezvous: {type(e).__name__}: {str(e)[:160]}"
    if not _agree(group, ok, device):
        _S.failed = True
        _say(f"ZCA OFF: {why or 'the other rank could not rendezvous'}")
        return
    _S.buf = (width, buf)
    _say(f"ZCA ON: attention all-reduce of {ZCA_MIN_ROWS}..{ZCA_MAX_ROWS} rows x {width} BF16 staged in its own "
         f"symmetric buffer ({ZCA_MAX_ROWS * width * 2 / 2**20:.0f} MiB), returned without a clone")


def _unicast():
    from bv_base import twoshot_prefill
    from sglang.kernels.ops.communication import inkling2_comm
    return inkling2_comm.multicast_all_reduce is twoshot_prefill._reduce


def _all_reduce(x, group, *, multicast=False):
    rows = x.shape[0] if x.dim() == 2 else 0
    if multicast and pushar.serves(x, group):
        return pushar.reduce(x)
    if (not ZCA_ON or _S.failed or not multicast or group.world_size != 2 or x.dtype != torch.bfloat16
            or not ZCA_MIN_ROWS <= rows <= ZCA_MAX_ROWS or not _on_sm90(x) or not _unicast()):
        return _S.stock(x, group, multicast=multicast)
    width = x.shape[1]
    if _S.buf is None:
        if _capturing():
            return _S.stock(x, group, multicast=multicast)
        _build(group, width, x.device)
        if _S.buf is None:
            return _S.stock(x, group, multicast=multicast)
    if _S.buf[0] != width:
        return _S.stock(x, group, multicast=multicast)
    from sglang.kernels.ops.communication import inkling2_comm
    out = _S.buf[1][: x.numel()]
    out.copy_(x.contiguous().view(-1))
    return inkling2_comm.multicast_all_reduce(out, group).view(x.shape)


def _gate2(wo, rows):
    try:
        gen = torch.Generator(device=wo.weight.device).manual_seed(20261128 + rows)
        x = torch.randn((rows, wo.weight.shape[1]), generator=gen, device=wo.weight.device).to(torch.bfloat16)
        ref = wo.quant_method.apply(wo, x, bias=None)
        out = torch.empty((rows, wo.weight.shape[0]), dtype=torch.bfloat16, device=wo.weight.device)
        got = wo.quant_method.apply_into(wo, x, out, bias=None)
        ok = (got.data_ptr() == out.data_ptr() and ref.shape == got.shape and ref.dtype == got.dtype
              and torch.equal(ref.view(torch.int16), got.view(torch.int16)))
        if not ok:
            _say(f"ZCA-2 OFF at {rows} rows: wo_ud apply_into differs from apply (ZCA-1 serves)")
        return ok
    except Exception as e:
        _say(f"ZCA-2 OFF at {rows} rows: {type(e).__name__}: {str(e)[:160]}")
        return False


def _input(group, rows, cols, dtype, tag=""):
    pair = _pair_input(group, rows, cols, dtype, tag)
    view = None if arf is None else arf.claim(_S.module, group, rows, cols, dtype, tag, _S.buf)
    return pair if view is None else view


def _pair_input(group, rows, cols, dtype, tag=""):
    wo = getattr(_S.module, "wo_ud", None)
    weight = getattr(wo, "weight", None)
    if (not ZCA_ON or not ZCA2_ON or _S.failed or wo is None or getattr(wo, "bias", None) is not None
            or not isinstance(weight, torch.Tensor) or group.world_size != 2 or dtype != torch.bfloat16 or tag
            or not ZCA_MIN_ROWS <= rows <= ZCA_MAX_ROWS or pushar.takes(rows) or weight.dim() != 2 or cols != weight.shape[0]
            or not _on_sm90(weight) or not _unicast()):
        return _S.stock_input(group, rows, cols, dtype, tag)
    if _S.buf is None:
        if _capturing():
            return _S.stock_input(group, rows, cols, dtype, tag)
        _build(group, cols, wo.weight.device)
    if _S.buf is None or _S.buf[0] != cols:
        return _S.stock_input(group, rows, cols, dtype, tag)
    key = (rows, cols, wo.weight.shape[1], wo.weight.device.index)
    verdict = _S.v2.get(key)
    if verdict is None:
        if _capturing():
            return _S.stock_input(group, rows, cols, dtype, tag)
        seen = _S.sights[key] = _S.sights.get(key, 0) + 1
        if seen <= ZCA2_GATE_AFTER:
            return _S.stock_input(group, rows, cols, dtype, tag)
        _S.sights.pop(key, None)
        verdict = _S.v2[key] = _gate2(wo, rows)
    if not verdict:
        return _S.stock_input(group, rows, cols, dtype, tag)
    return _S.buf[1][: rows * cols].view(rows, cols)


def _reduce(x, group, acc_f32=False, tag=""):
    if arf is not None and arf.done(x):
        return x
    if _S.buf is not None and not tag and x.data_ptr() == _S.buf[1].data_ptr():
        from sglang.kernels.ops.communication import inkling2_comm
        return inkling2_comm.multicast_all_reduce(x.view(-1), group).view(x.shape)
    return _S.stock_reduce(x, group, acc_f32=acc_f32, tag=tag)


@contextlib.contextmanager
def routed(module=None):
    from sglang.srt.models.inkling_common import inkling2_attn as m
    if m.all_reduce is _all_reduce:
        yield
        return
    if _S.stock is None:
        _S.stock = m.all_reduce
        _S.stock_input = getattr(m, "oneshot_all_reduce_input", None)
        _S.stock_reduce = getattr(m, "oneshot_all_reduce", None)
    if (m.all_reduce is not _S.stock or getattr(m, "oneshot_all_reduce_input", None) is not _S.stock_input
            or getattr(m, "oneshot_all_reduce", None) is not _S.stock_reduce):
        raise RuntimeError("inkling2_attn's all-reduce functions are not stock's at entry")
    two = module is not None and _S.stock_input is not None and _S.stock_reduce is not None
    m.all_reduce = _all_reduce
    if two:
        m.oneshot_all_reduce_input, m.oneshot_all_reduce = _input, _reduce
    prev, _S.module = _S.module, module
    try:
        yield
    finally:
        m.all_reduce = _S.stock
        if two:
            m.oneshot_all_reduce_input, m.oneshot_all_reduce = _S.stock_input, _S.stock_reduce
        _S.module = prev
        if arf is not None:
            arf.close()
