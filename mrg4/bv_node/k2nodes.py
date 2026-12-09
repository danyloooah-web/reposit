from __future__ import annotations
import contextlib
from bv_base import nodes as base_nodes
from bv_base import prefill_split, twoshot_prefill, verify_attn, window_attn
from bv_base import presheared_bias, qkvr_split
from bv_core import nodes as impl, pushar
from bv_dense import dg, pg
from bv_moe import nodes as impl_moe
from bv_moe import fnv
from bv_moe import spx
from bv_moe import mdg2, rfu
from bv_moe import mrt, rtk, spc3
from bv_sched import rf_late  # lever RFL: this node witnesses TARGET_VERIFY captures for the fence's check
from bv_moe import blk, mdg3
from bv_moe import mxb, rfp
from bv_moe import mx8
from bv_moe import vcut
from bv_moe import frc
from bv_moe import mfr
from bv_moe import msn

try:
    from bv_moe import mgx
except ImportError:
    mgx = None
try:
    from bv_moe import msn8
except ImportError:
    msn8 = None
try:
    from bv_moe import f8m
except ImportError:
    f8m = None
try:
    from bv_moe import f8e_ink
except Exception:
    f8e_ink = None
try:
    from bv_moe import r4dm
except ImportError:
    r4dm = None
try:
    from bv_moe import f8e_ink
except Exception:
    f8e_ink = None
from bv_moe import scb
from bv_moe import swb
from bv_moe import csr
from bv_moe import perm
from bv_moe import mxc
from bv_moe import cut
from bv_base import moe_route
from bv_core import pro4
from bv_core import wv

try:
    from bv_core import kvf
except ImportError:
    kvf = None
from bv_core import zca
from bv_core import scp
from bv_core import g7k
from bv_core import pbc
from bv_core import pre
from bv_core import pree
from bv_core import pkv
from bv_core import arx
from bv_core import axc
from bv_core import scn
from bv_core import scf
from bv_core import cmn
from bv_core import cmc
from bv_core import rik
from bv_core import gfa

try:
    from bv_core import arf
except ImportError:
    arf = None
try:
    from bv_core import kv8
except ImportError:
    kv8 = None
_G1 = {}
STATS = {"g1_calls": 0, "base_calls": 0, "dg_calls": 0, "moe_impl": 0, "moe_base": 0, "fqo": 0}
DEC_MAX_ROWS = 512
_MOE = set()
_ORDER = [0]


def _warm(fn, *args):
    import threading
    def run():
        try:
            fn(*args)
        except Exception:
            pass
    threading.Thread(target=run, daemon=True, name="bv_warm_build").start()


def _warm_stock(which):
    """F8 (r4w8): one stock JIT kernel that a cold engine otherwise builds inside its first forward (the MoE marlin
    GEMM is a single ~200 s nvcc unit); built here on a warm thread, joined by the tree-cache factory (prebuild_wait)."""
    import torch
    if which == "marlin":
        from sglang.kernels.ops.moe import moe_wna16_marlin
        moe_wna16_marlin._jit_moe_wna16_marlin_module(torch.bfloat16, False, False)
    elif which == "route":
        from sglang.kernels.ops.moe import inkling2_route
        inkling2_route._route_module()
    elif which == "sconv":
        from sglang.kernels.ops.mamba import inkling2_sconv
        inkling2_sconv._sconv_module((4, 0, False, False, False, True, 0), torch.bfloat16, torch.bfloat16, torch.bfloat16,
                                     torch.float32, torch.float32)
    elif which == "all_reduce":
        from sglang.kernels.ops.communication import all_reduce
        all_reduce.get_all_reduce_module(torch.bfloat16, 2)


def _warm_lazy():
    import torch
    if not torch.cuda.is_available():
        return
    for which in ("marlin", "route", "sconv", "all_reduce"):
        _warm(_warm_stock, which)
    from bv_core import lhp
    from bv_dense import pg
    if pg.PG_ON:
        for v in range(len(pg.VARIANTS)):
            _warm(pg._module, v)
        if pg.DD_ON:
            _warm(pg.dd_module)
    if lhp.LHP_ON:
        _warm(lhp._module)
    if rfu.RFU_ON:
        _warm(rfu.build)
    if wv.WV_ON:
        _warm(wv._module)
    try:
        from sglang.kernels.ops.gemm import inkling2_marlin_sm90 as marlin
    except Exception:
        return
    for key in ((True, 2304, 2304, 2, 4), (True, 2304, 2304, 1, 8), (True, 2304, 1152, 1, 12), (True, 2304, 1152, 1, 8),
                (False, 2304, 2304, 4, 4), (False, 2304, 1152, 2, 4)):
        _warm(marlin._gemv_module, *key)


def _prebuild_all():
    scf.prebuild()
    _warm_lazy()
    wv.prebuild()
    wv.cprebuild()
    pro4.prebuild()
    pre.prebuild()
    pree.prebuild()
    pkv.prebuild()
    arx.prebuild()
    axc.prebuild()
    scn.prebuild()
    cmn.prebuild()
    cmc.prebuild()
    mdg2.prebuild()
    mdg3.prebuild()
    vcut.prebuild()
    scb.prebuild()
    swb.prebuild()
    if kv8 is not None:
        kv8.prebuild()
    mfr.prebuild()
    frc.prebuild()
    spx.prebuild()
    msn.prebuild()
    mx8.prebuild()
    if msn8 is not None:
        msn8.prebuild()
    if mgx is not None:
        mgx.prebuild()
    if arf is not None:
        arf.prebuild()
    from bv_core import mn  # mrg2 MN: fused mix + RMSNorm build
    mn.prebuild()
    from bv_core import spf
    spf.prebuild()
    if r4dm is not None:
        r4dm.prebuild()
    from bv_dense import ufc as _ufc, opf as _opf  # w11_b: UFC / OPF builds
    _ufc.prebuild()
    _opf.prebuild()
    from bv_core import fa8m
    fa8m.prebuild()


def prebuild_wait():
    """F8 (r4w8): start every native build of the node levers and wait for them, from the tree-cache factory: that
    runs in the scheduler's init, before the scheduler's watchdog, so an engine without CUDA graphs no longer waits
    for nvcc inside its first forward. The prepares' own prebuild calls then find the builds done (each prebuild is
    idempotent; the prepares join the same threads today). Returns the number of build threads joined."""
    import threading
    _prebuild_all()
    from bv_core import lmq
    lmq.prebuild()
    from bv_base import bootwarm  # BWA (w11_a): the served path's first-use compiles, here instead of in a window
    bootwarm.warm_all()
    me, joined = threading.current_thread(), 0
    while True:
        alive = [t for t in threading.enumerate()
                 if t is not me and t.name.startswith("bv_") and t.name.endswith("_build") and t.is_alive()]
        if not alive:
            return joined
        for t in alive:
            t.join()
            joined += 1


def prepare_attn(module):
    out = base_nodes.prepare_attn(module)
    _prebuild_all()
    pbc.prepare(module)
    pre.prepare(module, impl_moe._capturing)
    pree.prepare(module, (_tp_sum, _ep_sum), impl_moe._capturing)
    pkv.prepare(module, (_tp_sum, _ep_sum), impl_moe._capturing)
    gfa.prepare(module, impl_moe._capturing, _tp_sum)
    rik.prepare(module, pbc.proj_presheared_rows, impl_moe._capturing)
    from bv_core import fa8m
    fa8m.prepare_near(module, pbc.proj_presheared_rows, impl_moe._capturing, _tp_sum)
    if not module.is_local:
        prepared = impl.prepare_gattn(module)
        if impl._State.ok:
            _G1[id(module)] = prepared
    dg.prepare_attn(module, _tp_sum)
    from bv_dense import ufc as _ufc  # w11_b UFC: after F8D's prepare (its verdict comes at layer 23's)
    _ufc.prepare_attn(module, _tp_sum, impl_moe._capturing)
    if kv8 is not None:
        kv8.prepare(module, impl_moe._capturing, impl._State.ok is True)
    from bv_core import fa8m
    fa8m.settle(_tp_sum)
    if arf is not None:
        arf.register_attn(module, _tp_sum, impl_moe._capturing)
    from bv_dense import opf as _opf  # w11_b OPF: the projection's FP8 codes once OPF is on
    _opf.register_attn(module)
    return out


def _group_sum(group, t):
    import torch.distributed as dist
    if group.world_size == 1:
        return t, 1
    dist.all_reduce(t, group=group.device_group)
    return t, group.world_size


def _tp_sum(t):
    return _group_sum(impl_moe._stock_module().get_parallel().attn_tp_group, t)


def _base_routes(routes, module, forward_batch):
    routes.enter_context((window_attn if module.is_local else verify_attn).routed())
    routes.enter_context(twoshot_prefill.attention_routed())
    routes.enter_context(presheared_bias.routed(module, forward_batch))
    routes.enter_context(qkvr_split.routed(module))
    if not module.is_local:
        routes.enter_context(prefill_split.routed())


def forward_attn(module, hidden_states, positions, forward_batch, *args, **kwargs):
    if kv8 is not None:
        kv8.begin_forward(module, forward_batch, kwargs.get("pass_idx", 0))
    with (kvf.routed(forward_batch) if kvf is not None else contextlib.nullcontext()), pro4.routed(), zca.routed(module), scp.routed(), g7k.routed(module, forward_batch), rik.routed(module, forward_batch), gfa.routed(module, forward_batch), \
            pbc.routed(module, forward_batch), pre.routed(module, forward_batch), pkv.routed(module, forward_batch):
        out = _forward_attn(module, hidden_states, positions, forward_batch, *args, **kwargs)
    if kv8 is not None:
        kv8.end_forward(module, forward_batch)
    return out


def _forward_attn(module, hidden_states, positions, forward_batch, *args, **kwargs):
    prepared = _G1.get(id(module))
    plain = not args and not set(kwargs) - {"pass_idx"}
    g1 = prepared is not None and plain and impl._State.ok and forward_batch.forward_mode.is_target_verify()
    if plain and dg.applies(module, forward_batch, hidden_states):
        STATS["dg_calls"] += 1
        STATS["g1_calls"] += g1
        with contextlib.ExitStack() as routes:
            _base_routes(routes, module, forward_batch)
            return dg.attention(module, hidden_states, positions, forward_batch,
                                impl._BalancedAttn if g1 else None, **kwargs)
    if not g1:
        STATS["base_calls"] += 1
        return base_nodes.forward_attn(module, hidden_states, positions, forward_batch, *args, **kwargs)
    STATS["g1_calls"] += 1
    with contextlib.ExitStack() as routes:
        _base_routes(routes, module, forward_batch)
        return impl.forward_gattn(prepared, hidden_states, positions, forward_batch, **kwargs)


_LAYER = [None]


def prepare_moe(module):
    from bv_moe import ep_perm
    perm.prepare(module, _LAYER[0], impl_moe._fmt(module.experts), impl_moe._agree, impl_moe._capturing, impl_moe._stock_module(), ep_perm.trades(module))
    out = base_nodes.prepare_moe(module)
    experts = module.experts
    impl_moe.prepare_experts(experts)
    order = _ORDER[0]
    _ORDER[0] += 1
    if impl_moe._fmt(experts) is not None and not getattr(experts, "native_sm120", False):
        _MOE.add(id(module))
        impl_moe.prepare_epr(experts, order)
        cut.prepare(experts, impl_moe._agree, impl_moe._capturing, impl_moe._stock_module().get_parallel())
        msn.prepare(experts, impl_moe._fmt(experts), impl_moe._agree, impl_moe._capturing)
        if mgx is not None:
            mgx.prepare(experts, impl_moe._fmt(experts), impl_moe._agree, impl_moe._capturing, (_ep_sum,))
        if arf is not None:
            arf.register_moe(experts, getattr(module, "gate", None), _ep_sum, impl_moe._capturing)
    if msn8 is not None and impl_moe._fmt(experts) is not None and not getattr(experts, "native_sm120", False):
        msn8.prepare(experts, impl_moe._fmt(experts), impl_moe._agree, impl_moe._capturing, (_ep_sum,))
    if f8m is not None and impl_moe._fmt(experts) is not None and not getattr(experts, "native_sm120", False):
        f8m.prepare(experts, impl_moe._fmt(experts), impl_moe._agree, impl_moe._capturing)
    if f8e_ink is not None and impl_moe._fmt(experts) is not None and not getattr(experts, "native_sm120", False):
        f8e_ink.prepare(experts, impl_moe._fmt(experts), impl_moe._agree, impl_moe._capturing)
    if order == 0:
        dg.prepare_router(module.gate, _ep_sum)
    if order == 0 and impl_moe._fmt(experts) == "nvfp4":
        stock = impl_moe._stock_module()
        fnv.prepare(experts, pdl=impl_moe._pdl(),
                    impl=(lambda *a: impl_moe._swiglu_fq(stock.marlin_sm90)(*a),
                          lambda x: impl_moe._fake_quantize(stock.experts_sm90)(x)))
        spx.prepare(experts, stock=stock.marlin_sm90.source_partial, pdl=impl_moe._pdl())
        mdg2.prepare(experts, stock, impl_moe._agree, impl_moe._capturing, dg._graph_us)
        rfu.prepare(stock, module.gate, experts, lambda t: _block_of(experts, t), impl_moe._capturing)
        rtk.prepare(stock, module.gate, impl_moe._capturing)
        mrt.prepare(stock, experts, impl_moe._capturing)
        swb.prepare(experts, impl_moe._capturing, (_ep_sum,))
        rfp.prepare(stock, module.gate, experts, impl_moe._capturing)
        spc3.prepare(experts, impl_moe._capturing)
        csr.prepare(stock, experts.w13_amax.device if hasattr(experts, "w13_amax") else None, impl_moe._capturing)
    blk.prepare(impl_moe._stock_module(), experts, impl_moe._fmt(experts), impl_moe._agree, _ep_sum, impl_moe._capturing)
    mxb.prepare(impl_moe._stock_module(), experts, impl_moe._fmt(experts), impl_moe._agree, _ep_sum, impl_moe._capturing, lambda t: blk.base_block(None, t, experts.w13_weight.shape[0]))
    mx8.prepare(impl_moe._stock_module(), experts, impl_moe._fmt(experts), impl_moe._agree, _ep_sum, impl_moe._capturing, lambda t: _block_of(experts, t))
    mdg3.prepare(impl_moe._stock_module(), experts, impl_moe._fmt(experts), impl_moe._agree, _ep_sum, impl_moe._capturing, mxb.case,
                 lambda t: blk._S.tables.get("nvfp4", {}).get(blk.near(t)) or blk.base_block(impl_moe._stock_module(), t, experts.w13_weight.shape[0]))
    if impl_moe._fmt(experts) is not None and not getattr(experts, "native_sm120", False):
        vcut.prepare(impl_moe._stock_module(), module.gate, experts, impl_moe._agree, _ep_sum, impl_moe._capturing, lambda *a, **k: impl_moe._forward_source(*a, **k), impl_moe._fmt(experts))
        scb.prepare(impl_moe._stock_module(), experts, order, impl_moe._agree, _ep_sum, impl_moe._capturing)
        if r4dm is not None:
            r4dm.prepare(impl_moe._stock_module(), experts, impl_moe._agree, impl_moe._capturing, (_ep_sum,))
        mfr.prepare(impl_moe._stock_module(), module.gate, experts, impl_moe._agree, (_ep_sum,), impl_moe._capturing, lambda x, block, p: _front_today(module.gate, x, block, p))
        msn.prepare_low(experts, impl_moe._fmt(experts), impl_moe._agree, impl_moe._capturing)
    return out


def _fused_route(module, tokens):
    experts = module.experts
    fmt, weight = impl_moe._fmt(experts), getattr(experts, "w13_weight", None)
    if fmt is None or weight is None:
        return contextlib.nullcontext()
    nl = weight.shape[0]
    block = mdg3.BLOCK if mdg3.would(tokens, fmt, nl) else mxb.size(fmt, tokens, count=False) or blk.base_block(None, tokens, nl)
    return rfp.routed(impl_moe._stock_module(), int(experts.ep_rank) * nl, nl, int(experts.num_global_experts), tokens, block)


def _ep_sum(t):
    return _group_sum(impl_moe._stock_module().get_parallel().moe_ep_group, t)


FQO_ON = True
FQO_MAX_ROWS = 128


class _FQO:
    streams = {}
    said = set()


class _Fork:
    __slots__ = ("y", "amax", "side", "main", "joined")

    def __init__(self, y, amax, side, main):
        self.y, self.amax, self.side, self.main, self.joined = y, amax, side, main, False

    def take(self):
        if not self.joined:
            self.main.wait_stream(self.side)
            self.joined = True
        return self.y, self.amax


def _fq_fork(experts, x):
    gated = getattr(getattr(fnv, "_S", None), "gated", None)
    if not FQO_ON or not gated or x.dim() != 2:
        return None
    import torch
    dev = x.device.index
    side = _FQO.streams.get(dev)
    if side is None and not torch.cuda.is_current_stream_capturing():
        from bv_core import gbench as _gb  # r4st: a registered side stream
        side = _FQO.streams[dev] = _gb.side(x.device, "FQO")
    ok = getattr(impl_moe, "fq_overlap_ok", None)
    rows, width = x.shape
    if (side is None or ok is None or not 0 < rows <= FQO_MAX_ROWS or x.stride(1) != 1
            or x.stride(0) != width or x.data_ptr() % 16 or width % 16 or not ok(experts, x)):
        return None
    band = next((i for i, b in enumerate(fnv.BANDS["fq"]) if b[0] <= rows <= b[1]), None)
    g = gated.get(("fq", band))
    warps = fnv.warps("fq", x, pdl=False)
    if g is None or False not in g[2] or width != g[0] or not warps:
        return None
    y = torch.empty((rows, width), dtype=x.dtype, device=x.device)
    amax = torch.empty(rows, dtype=torch.float32, device=x.device)
    main = torch.cuda.current_stream(x.device)
    side.wait_stream(main)
    try:
        with torch.cuda.stream(side):
            fnv._fq_c[(rows,)](x, y, amax, x.stride(0), width, 32 * warps, fnv.INTERPRET, False,
                               num_warps=warps, enable_fp_fusion=False)
    except Exception:
        main.wait_stream(side)
        return None
    STATS["fqo"] += 1
    if rows not in _FQO.said:
        _FQO.said.add(rows)
        print(f"[bv_k2] FQO fork at {rows} rows: fq on a side stream, {warps} warps", flush=True)
    return _Fork(y, amax, side, main)


def _block_of(experts, tokens):
    fmt = impl_moe._fmt(experts)
    kind = impl_moe._decode_kind(fmt, tokens, bool(experts.multicast_combine) and impl_moe._ep_world(experts) == 2) if fmt is not None else None
    return None if kind is None else impl_moe._marlin_block(experts, fmt, kind, tokens, 8 * tokens)


def _front_may(module, x):
    return mfr.may(module.gate, x) and impl_moe._fmt(module.experts) == "nvfp4" and _block_of(module.experts, x.shape[0]) is not None


def _front_today(gate, x, block, p):
    stock = impl_moe._stock_module()
    with vcut.routed(stock, p, block):
        dg.gate(gate, x)
    return impl_moe._fake_quantize(stock.experts_sm90)(x.contiguous())


def _gated(module, x):
    experts = module.experts
    block = _block_of(experts, x.shape[0]) if rfu.RFU_ON and rfu._S.mod is not None and impl_moe.epr.proxy_of(experts) is None else None
    proxy = None if block is None else vcut.claims(experts, x.shape[0], block)
    if proxy is not None:
        one = mfr.serve(module.gate, proxy, x, block)
        if one is not None:
            return one[0], one[1], one[2], proxy, one[3]
        with vcut.routed(impl_moe._stock_module(), proxy, block) as got:
            weights, ids = dg.gate(module.gate, x)
        return (weights, got[0][0], got[0][1], proxy, None) if got else (weights, ids, None, None, None)
    if block is None or not rfu.claims(x.shape[0], block):
        weights, ids = dg.gate(module.gate, x)
        return weights, ids, None, None, None
    one = mfr.serve_fixed(module.gate, experts, x, block) if impl_moe._fmt(experts) == "nvfp4" else None
    if one is not None:
        return one[0], one[1], one[2], None, one[3]
    nl = experts.w13_weight.shape[0]
    with rfu.routed(impl_moe._stock_module(), int(experts.ep_rank) * nl, nl, block) as got:
        weights, ids = dg.gate(module.gate, x)
    return weights, ids, got[0] if got else None, None, None


def _real(module, x, forward_batch):
    tokens, fmt = x.shape[0], impl_moe._fmt(module.experts)
    if tokens <= 512 or not (tokens >= moe_route.MIN_TOKENS or msn.takes(module.experts, tokens) if fmt == "nvfp4" else msn8 is not None and fmt == "mxfp8" and msn8.takes(module.experts, tokens)):
        return None
    return csr.real_rows(x, forward_batch, impl_moe._capturing)


def forward_moe(module, x, forward_batch=None, combine=True):
    mode = getattr(forward_batch, "forward_mode", None)
    if (id(module) in _MOE and mode is not None and (mode.is_decode() or mode.is_target_verify())
            and 0 < x.shape[0] <= DEC_MAX_ROWS and impl_moe._stock_module().get_parallel().moe_tp_size == 1):
        STATS["moe_impl"] += 1
        fork = None if _front_may(module, x) else _fq_fork(module.experts, x)
        extra = {} if fork is None else {"pre": fork}
        try:
            weights, ids, meta, proxy, pre = _gated(module, x)
            if meta is not None:
                extra["meta"] = meta
            if pre is not None:
                extra["pre"] = pre
            if proxy is not None:
                extra["proxy"] = proxy
            if not combine:
                return impl_moe.forward_experts(module.experts, x, weights, ids, combine=False, **extra)
            return impl_moe.forward_experts(module.experts, x, weights, ids, **extra)
        finally:
            if fork is not None:
                fork.take()
    STATS["moe_base"] += 1
    with csr.real(_real(module, x, forward_batch)), pushar.small(combine and mode is not None and not mode.is_decode() and not mode.is_target_verify()), mxc.routed(), rtk.routed(impl_moe._stock_module()), csr.routed(impl_moe._stock_module(), getattr(module.experts, "num_global_experts", 0), 8 * x.shape[0]), blk.active(impl_moe._fmt(module.experts)), msn.active(module.experts, x.shape[0]), (contextlib.nullcontext() if msn8 is None else msn8.active(module.experts, x.shape[0])), (contextlib.nullcontext() if f8m is None else f8m.active(module.experts, x.shape[0])), (contextlib.nullcontext() if f8e_ink is None else f8e_ink.active(module.experts, x.shape[0])), (contextlib.nullcontext() if mgx is None else mgx.active(module.experts, x.shape[0])), _fused_route(module, x.shape[0]):
        return cut.forward(module, x, forward_batch, combine, base_nodes.forward_moe, impl_moe._agree, impl_moe._capturing, msn.line(module.experts, x.shape[0]))


def prepare_layer(layer):
    from bv_core import lpn
    _LAYER[0] = getattr(layer, "layer_id", None)
    from bv_moe import ep_perm
    ep_perm.place(layer.mlp)
    return lpn.prepare(layer, prepare_attn, prepare_moe, (_tp_sum, _ep_sum))


def forward_layer(prepared, state, positions, forward_batch, *, pass_idx=0, messages=None):
    rf_late.witness(forward_batch)  # lever RFL: counts TARGET_VERIFY graph captures for the fence's check
    from bv_core import lpn
    with pg.prefetched(prepared.layer, prepared.attn, pass_idx, forward_batch, state.partial.shape[0]):
        lpn.forward(prepared, forward_attn, forward_moe, state, positions, forward_batch, pass_idx, messages)


_prebuild_all()
