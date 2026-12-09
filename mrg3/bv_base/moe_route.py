from __future__ import annotations
import contextlib
import torch
from sglang.kernels.ops.gemm import inkling2_marlin_sm90 as marlin
from sglang.kernels.ops.moe.inkling2_route import ROUTE_MAX_IDS
from sglang.kernels.ops.moe import inkling2_experts_sm90 as experts_sm90
from bv_base import fake_quant2, fake_quant_sorted, fp8_grouped, grouped, moe_combine, moe_sorted, swiglu_fq2
from bv_moe import f8s as _f8s
from bv_moe import w4 as _w4
from bv_moe import cut as _cut
from bv_moe import blk as _blk
from bv_moe import mdg3 as _mdg3
from bv_moe import mrt as _mrt
from bv_moe import msn as _msn

try:
    from bv_moe import msn8 as _msn8
except ImportError:
    _msn8 = None
try:
    from bv_moe import mgx as _mgx
except ImportError:
    _mgx = None
try:
    from bv_moe import f8m as _f8m
except ImportError:
    _f8m = None
try:
    from bv_core import arf as _arf
except ImportError:
    _arf = None
try:
    from bv_moe import f8e_ink as _f8e
except Exception:
    _f8e = None
from bv_moe import mxb as _mxb
from bv_moe import rfp as _rfp
try:
    from bv_moe import r4r as _r4r
except ImportError:
    _r4r = None

_STOCK_ROUTE = marlin.route
_STOCK_GEMM = marlin.gemm
_STOCK_SWIGLU = marlin.swiglu_fake_quantize
_STOCK_FAKE_QUANT = experts_sm90.fake_quantize
_STOCK_SOURCE_PARTIAL = marlin.source_partial
_STOCK_SWIGLU8 = marlin.swiglu_fake_quantize_mxfp8
_STOCK_FAKE_QUANT8 = getattr(experts_sm90, "fake_quantize_mxfp8", None)
BLOCK_OK = _f8s.BLOCK
FAKE_QUANT_MIN_ROWS = 96
MIN_TOKENS = 3584
_SCRATCH: dict = {}


def _require(ok: bool, why: str) -> None:
    if not ok:
        raise RuntimeError(f"bundle grouped MoE: {why}")


REL_ON = True
REL_CAPTURE = True


def _release(t):
    if not REL_ON or t is None or not t.is_cuda or (not REL_CAPTURE and torch.cuda.is_current_stream_capturing()):
        return
    storage = t.untyped_storage()
    if t.storage_offset() == 0 and storage.nbytes() == t.numel() * t.element_size():
        storage.resize_(0)


def nvfp4(block) -> bool:
    return block.experts._marlin["w13"][2] is not None


def prepare(block) -> None:
    _require(torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0), "written for SM90 (H200) only")
    experts = block.experts
    _require(experts.use_marlin, "not the SM90 Marlin path")
    _require(MIN_TOKENS * experts.top_k > ROUTE_MAX_IDS,
             f"MIN_TOKENS {MIN_TOKENS} x top_k {experts.top_k} would reach the route_metadata path")
    if not nvfp4(block):
        need, device = 0, None
        for name in ("w13", "w2"):
            words, scales, global_scale = experts._marlin[name]
            count, rows, cols = words.shape
            n, k = cols // 4, rows * 16
            _require(global_scale is None and n % 64 == 0 and k % (16 * fp8_grouped.ROWS) == 0 and k % 32 == 0
                     and tuple(scales.shape) == (count, k // 32, n) and scales.dtype == torch.bfloat16,
                     f"{name}: MXFP8 Marlin words {tuple(words.shape)} and scales {tuple(scales.shape)} "
                     f"{scales.dtype} are not the layout read")
            _require(n == experts.output_sizes[name], f"{name}: {n} columns, the block's output size is "
                     f"{experts.output_sizes[name]}")
            need, device = max(need, count * n * k), words.device
        if device not in _SCRATCH or _SCRATCH[device].numel() < need:
            _SCRATCH[device] = torch.empty(need, dtype=torch.bfloat16, device=device)
        _f8s.check(block)
        return
    need, device = 0, None
    for name in ("w13", "w2"):
        words, scales, _ = experts._marlin[name]
        count, rows, cols = words.shape
        n, k = cols // 2, rows * 16
        _require(n % 64 == 0 and k % (16 * grouped.UNPACK_ROWS) == 0 and tuple(scales.shape) == (count, k // 16, n),
                 f"{name}: Marlin words {tuple(words.shape)} and scales {tuple(scales.shape)} are not the layout read")
        _require(n == experts.output_sizes[name], f"{name}: {n} columns, the block's output size is "
                 f"{experts.output_sizes[name]}")
        need, device = max(need, count * n * k), words.device
    if device not in _SCRATCH or _SCRATCH[device].numel() < need:
        _SCRATCH[device] = torch.empty(need, dtype=torch.bfloat16, device=device)


def _stock_route(counts, offsets, rows, tokens, dst2src=None, block_size=None):
    got = _rfp.table(counts, offsets, dst2src, block_size or marlin._block_size(min(tokens, rows) / counts.numel()))
    if got is not None:
        return got
    return _mrt.route(_STOCK_ROUTE, counts, offsets, rows, tokens, dst2src, block_size)


def _route(counts, offsets, rows, tokens, dst2src=None, block_size=None):
    f8 = _f8m is not None and _f8m.here(tokens)
    if (tokens >= MIN_TOKENS or _msn.here(tokens) or (_msn8 is not None and _msn8.here(tokens)) or f8) and dst2src is not None and block_size is None:
        plan = (_cut.plan(counts, offsets, dst2src, grouped.Plan) if tokens >= _msn.SORTED else None) or grouped.Plan(counts, offsets, dst2src)
        _Sorted.pending, _Sorted.xs, _Sorted.src2dst = plan, None, None
        _Sorted.msn, _Sorted.tokens, _Sorted.w13 = _msn.here(tokens), tokens, None
        _Sorted.w2l = _msn.here2(tokens)
        _Sorted.m8, _Sorted.xs8 = not f8 and _msn8 is not None and _msn8.here(tokens), None
        _Sorted.f8 = f8
        _Sorted.mgx = (False, False) if _mgx is None else _mgx.here(tokens)
        _Sorted.e8 = _f8e.claims(tokens, plan) if _f8e is not None else 0
        if _Sorted.e8 == 1:
            _Sorted.msn = _Sorted.w2l = False
            _Sorted.mgx = (False, False)
        elif _Sorted.e8 == 2:
            _Sorted.w2l = False
            _Sorted.mgx = (_Sorted.mgx[0], False)
        return plan
    if block_size is None and dst2src is not None:
        if _mdg3.decides(tokens, _blk._S.fmt, counts.numel()):
            return _mdg3.mark(_stock_route(counts, offsets, rows, tokens, dst2src, _mdg3.BLOCK))
        if _w4.low(tokens, _blk._S.fmt):
            w4 = _w4.plan(counts, offsets, rows, tokens, dst2src, None, _stock_route, low=True)
            if w4 is not None:
                return w4
        block_size = _blk.size(tokens, counts)
        if block_size is None:
            block_size = _mxb.size(_blk._S.fmt, tokens)
    w4 = _w4.plan(counts, offsets, rows, tokens, dst2src, block_size, _stock_route)
    return _stock_route(counts, offsets, rows, tokens, dst2src, block_size) if w4 is None else w4


class _Sorted:
    plan = acc = hidden = down = pending = xs = src2dst = acc8 = hidden8 = w13 = None
    m8, xs8 = False, None
    f8 = False
    msn, tokens = False, 0
    w2l = False
    mgx = (False, False)
    e8 = 0


def _gemm(xq, weights, out_size, routing, top_k):
    if isinstance(routing, grouped.Plan):
        scratch = _SCRATCH[xq.device]
        if _Sorted.e8 and weights[2] is not None and xq is not None:
            if _Sorted.e8 == 1 and top_k > 1 and xq is _Sorted.xs and routing is _Sorted.pending:
                _Sorted.plan, _Sorted.hidden = routing, None
                _Sorted.acc = _f8e.w13(xq)
                return _Sorted.acc
            if top_k == 1 and xq is _Sorted.hidden and routing is _Sorted.plan:
                if _Sorted.e8 == 1:
                    _Sorted.down = _f8e.w2(xq)
                else:
                    _Sorted.down = _f8e.w2_rows(xq, routing, _Sorted.src2dst if _Sorted.src2dst is not None else moe_combine.inverse(routing.dst2src))
                _Sorted.plan, _Sorted.src2dst = _f8e.combine_plan(routing)
                _Sorted.pending = _Sorted.plan
                return _Sorted.down
        if _Sorted.f8 and weights[2] is None and xq is not None:
            if top_k > 1 and xq is _Sorted.xs8 and routing is _Sorted.pending:
                _Sorted.plan, _Sorted.hidden8 = routing, None
                _Sorted.acc8 = _f8m.w13(xq)
                _release(xq)
                return _Sorted.acc8
            if top_k == 1 and xq is _Sorted.hidden8 and routing is _Sorted.plan:
                _Sorted.down = _f8m.w2(xq)
                _release(xq)
                _Sorted.plan, _Sorted.src2dst = _f8m.combine_plan(routing)
                _Sorted.pending = _Sorted.plan
                return _Sorted.down
        if _Sorted.m8 and weights[2] is None and xq is not None:
            if top_k > 1 and xq is _Sorted.xs8 and routing is _Sorted.pending:
                _Sorted.plan, _Sorted.hidden8 = routing, None
                _Sorted.acc8, _Sorted.w13 = _msn8.defer(xq, weights, out_size, routing, scratch)
                return _Sorted.acc8
            if top_k == 1 and xq is _Sorted.hidden8 and routing is _Sorted.plan:
                _Sorted.down = _msn8.w2_rows(xq, weights, out_size, routing, scratch)
                _release(xq)
                return _Sorted.down
        if weights[2] is None:
            if _f8s.serves(weights, routing, out_size if top_k > 1 else BLOCK_OK):
                if top_k > 1:
                    _Sorted.plan, _Sorted.acc8, _Sorted.hidden8 = routing, _f8s.w13(xq, weights, out_size, routing, top_k, scratch), None
                    return _Sorted.acc8
                if xq is _Sorted.hidden8 and xq is not None and routing is _Sorted.plan:
                    _Sorted.down = _f8s.w2(xq, weights, out_size, routing, scratch)
                    _release(xq)
                    return _Sorted.down
            return fp8_grouped.gemm(xq, weights, out_size, routing, top_k, scratch)
        if top_k > 1:
            _Sorted.plan, _Sorted.acc, _Sorted.hidden = routing, None, None
            if xq is _Sorted.xs and xq is not None and routing is _Sorted.pending:
                if _Sorted.msn and _Sorted.tokens < _msn.MAX13:
                    _Sorted.acc, _Sorted.w13 = _msn.defer(xq, weights, out_size, routing)
                elif _Sorted.mgx[0]:
                    _Sorted.acc, _Sorted.w13 = _mgx.defer(xq, weights, out_size, routing, scratch)
                else:
                    _Sorted.acc = moe_sorted.w13_rows(xq, weights, out_size, routing, scratch)
                    _release(xq)
            else:
                _Sorted.acc = moe_sorted.w13_sorted(xq, weights, out_size, routing, top_k, scratch)
            return _Sorted.acc
        if xq is _Sorted.hidden and routing is _Sorted.plan:
            _Sorted.down = _msn.w2_rows(xq, weights, out_size, routing) if (_Sorted.msn and _Sorted.tokens < _msn.MAX2) or _Sorted.w2l else (_mgx if _Sorted.mgx[1] else moe_sorted).w2_rows(xq, weights, out_size, routing, scratch)
            _release(xq)
            return _Sorted.down
        return grouped.gemm(xq, weights, out_size, routing, top_k, scratch)
    if type(routing) is _w4.Plan:
        return _w4.gemm(xq, weights, out_size, routing, top_k, _STOCK_GEMM)
    got = None if _r4r is None else _r4r.gemm(xq, weights, out_size, routing, top_k)
    if got is not None:
        return got
    if _mdg3.serves(xq, weights, out_size, routing, top_k):
        return _mdg3.gemm(xq, weights, out_size, routing, top_k)
    return _STOCK_GEMM(xq, weights, out_size, routing, top_k)


def _swiglu(acc, ids, gammas, scales, start, num_local, top_k, caps):
    if acc is _Sorted.acc and acc is not None:
        ext = getattr(_Sorted.plan, "ext", None)
        if ext is not None:
            start, num_local, scales = ext.a, ext.n, (scales[0], ext.w13_amax, scales[2])
        if _Sorted.e8 == 1:
            _Sorted.hidden, amax = _f8e.swiglu(acc, ids, gammas, scales, start, num_local, top_k, caps)
            return _Sorted.hidden, amax
        if _Sorted.w13 is not None:
            deferred, _Sorted.w13 = _Sorted.w13, None
            if _mgx is not None and type(deferred) is _mgx.Deferred:
                _Sorted.hidden, amax = _mgx.run(deferred, ids, gammas, scales, start, num_local, top_k, caps)
            else:
                _Sorted.hidden, amax = _msn.run(deferred, gammas, scales, num_local, top_k, caps)
            _release(deferred.xs)
            return _Sorted.hidden, amax
        _Sorted.hidden, amax = swiglu_fq2.swiglu_sorted(acc, _Sorted.plan, ids, gammas, scales, start, num_local,
                                                        top_k, caps)
        _release(acc)
        return _Sorted.hidden, amax
    return swiglu_fq2.swiglu_fake_quantize(acc, ids, gammas, scales, start, num_local, top_k, caps)


def _swiglu8(acc, ids, gammas, start, num_local, caps):
    if acc is _Sorted.acc8 and acc is not None:
        if _Sorted.f8:
            _Sorted.hidden8 = _f8m.swiglu(acc, gammas, caps, _Sorted.plan)
            _release(acc)
            return _Sorted.hidden8
        if _msn8 is not None and type(_Sorted.w13) is _msn8.Deferred:
            late, _Sorted.w13 = _Sorted.w13, None
            _Sorted.hidden8 = _msn8.run(late, gammas, num_local, caps)
            _release(late.xs)
            return _Sorted.hidden8
        _Sorted.hidden8 = _f8s.swiglu(acc, _Sorted.plan, gammas, num_local, caps)
        _release(acc)
        return _Sorted.hidden8
    return _STOCK_SWIGLU8(acc, ids, gammas, start, num_local, caps)


def _source_partial(x, ids, scales, start, num_local, top_k, out=None):
    if x is _Sorted.down and x is not None:
        if out is None:
            out = torch.empty((ids.numel() // top_k, x.shape[1]), dtype=torch.float32, device=x.device)
        src2dst = _Sorted.src2dst if _Sorted.pending is _Sorted.plan else None
        if _arf is not None and _arf.combine(x, _Sorted.plan, ids, scales, start, num_local, top_k, out, src2dst):
            return out
        if getattr(_Sorted.plan, "ext", None) is not None:
            return _cut.sorted_partial(x, _Sorted.plan, ids, scales, top_k, out, moe_combine.inverse(_Sorted.plan.dst2src) if src2dst is None else src2dst)
        return moe_combine.sorted_partial(x, _Sorted.plan, ids, scales, start, num_local, top_k, out, src2dst)
    return _STOCK_SOURCE_PARTIAL(x, ids, scales, start, num_local, top_k, out=out)


def _fake_quantize(x):
    plan = _Sorted.pending
    if _Sorted.e8 == 1 and plan is not None and _Sorted.xs is None and x.shape[0] == _Sorted.tokens:
        _Sorted.src2dst = moe_combine.inverse(plan.dst2src)
        _Sorted.xs, amax = _f8e.quantize(x, plan, _Sorted.src2dst)
        return _Sorted.xs, amax
    if plan is not None and _Sorted.xs is None and x.shape[0] and plan.dst2src.numel() % x.shape[0] == 0:
        _Sorted.src2dst = _rfp.inverse(plan.dst2src)
        _Sorted.xs, amax = _rfp.fake_quantize(x, plan, _Sorted.src2dst)
        return _Sorted.xs, amax
    if x.shape[0] >= FAKE_QUANT_MIN_ROWS:
        return fake_quant2.fake_quantize(x, num_warps=4)
    return _STOCK_FAKE_QUANT(x)


def _fake_quantize8(x):
    plan = _Sorted.pending
    if _Sorted.f8 and _f8m.F8M_W13 and plan is not None and _Sorted.xs8 is None and x.shape[0] == _Sorted.tokens and x.shape[0] and plan.dst2src.numel() == x.shape[0] * _f8m.TOP_K:
        src2dst = moe_combine.inverse(plan.dst2src)
        _Sorted.xs8 = _f8m.quantize(x, plan, src2dst)
        return _Sorted.xs8
    if _Sorted.m8 and plan is not None and _Sorted.xs8 is None and x.shape[0] == _Sorted.tokens and x.shape[0] and plan.dst2src.numel() % x.shape[0] == 0:
        src2dst = moe_combine.inverse(plan.dst2src)
        xs = _msn8.fake_quantize_sorted(x, plan, src2dst)
        if xs is not None:
            _Sorted.src2dst, _Sorted.xs8 = src2dst, xs
            return xs
    return _STOCK_FAKE_QUANT8(x)


@contextlib.contextmanager
def routed():
    _require(marlin.route is _STOCK_ROUTE and marlin.gemm is _STOCK_GEMM and
             marlin.swiglu_fake_quantize is _STOCK_SWIGLU and experts_sm90.fake_quantize is _STOCK_FAKE_QUANT and
             marlin.source_partial is _STOCK_SOURCE_PARTIAL and marlin.swiglu_fake_quantize_mxfp8 is _STOCK_SWIGLU8 and getattr(experts_sm90, "fake_quantize_mxfp8", None) is _STOCK_FAKE_QUANT8,
             "route / gemm / swiglu_fake_quantize / fake_quantize / source_partial are not stock's at entry")
    _Sorted.plan = _Sorted.acc = _Sorted.hidden = _Sorted.down = _Sorted.pending = _Sorted.xs = _Sorted.src2dst = None
    _Sorted.acc8 = _Sorted.hidden8 = _Sorted.w13 = None
    _Sorted.msn, _Sorted.tokens = False, 0
    _Sorted.w2l = False
    _Sorted.mgx = (False, False)
    _Sorted.m8, _Sorted.xs8 = False, None
    _Sorted.f8 = False
    _Sorted.e8 = 0
    marlin.swiglu_fake_quantize_mxfp8 = _swiglu8
    if _STOCK_FAKE_QUANT8 is not None:
        experts_sm90.fake_quantize_mxfp8 = _fake_quantize8
    marlin.route, marlin.gemm, marlin.swiglu_fake_quantize = _route, _gemm, _swiglu
    marlin.source_partial = _source_partial
    experts_sm90.fake_quantize = _fake_quantize
    try:
        yield
    finally:
        marlin.route, marlin.gemm, marlin.swiglu_fake_quantize = _STOCK_ROUTE, _STOCK_GEMM, _STOCK_SWIGLU
        marlin.source_partial = _STOCK_SOURCE_PARTIAL
        marlin.swiglu_fake_quantize_mxfp8 = _STOCK_SWIGLU8
        if _STOCK_FAKE_QUANT8 is not None:
            experts_sm90.fake_quantize_mxfp8 = _STOCK_FAKE_QUANT8
        _Sorted.m8, _Sorted.xs8 = False, None
        _Sorted.f8 = False
        _Sorted.e8 = 0
        _Sorted.acc8 = _Sorted.hidden8 = _Sorted.w13 = None
        _Sorted.msn, _Sorted.tokens = False, 0
        _Sorted.w2l = False
        _Sorted.mgx = (False, False)
        experts_sm90.fake_quantize = _STOCK_FAKE_QUANT
        _Sorted.plan = _Sorted.acc = _Sorted.hidden = _Sorted.down = _Sorted.pending = _Sorted.xs = None
        _Sorted.src2dst = None
