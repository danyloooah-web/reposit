from __future__ import annotations
import functools
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
from bv_core import lcf, wv
from bv_dense import pg
from bv_dense import f8d

DG_ON = True
DG_MAX_ROWS = 128
DG_ROWS = tuple(range(8, DG_MAX_ROWS + 1, 8))
DG_KINDS = ("qkvr1", "qkvr3", "wo")
DG_MIN_GAIN = 1.04
DG_TOL = 2e-2
DG_REPS = 8
DG_PAIRS = 7
DG_FLUSH_BYTES = 128 << 20
DG_SEED = 20261127
DG_BIG = 1e9
CFG = {"qkvr": ((64, 64, 4, 3, 128), (128, 64, 9, 3, 64)), "wo": ((64, 64, 8, 3, 128), (128, 64, 8, 3, 64))}
NCAND = 2
assert NCAND >= max(len(c) for c in CFG.values()), "a candidate beyond NCAND would overwrite the next row's slots"
R1_KG, R1_BM, R1_BK, R1_WARPS = 256, 16, 64, 8
INTERPRET = False


class _S:
    ok = None
    reason = ""
    choice = {}
    router = {}
    router_ok = None
    shape = None
    mods = set()
    ws = {}
    pdl = None
    stream = None
    r1_mods = {}
    flush = None
    said = []
    stats = {"attn": 0, "qkvr1": 0, "qkvr3": 0, "wo": 0, "router": 0}


LOCAL_ROWS = 256


def _say(msg):
    _S.said.append(msg)
    print(f"[bv_dg] {msg}", flush=True)


@triton.jit
def _fence(x):
    return tl.inline_asm_elementwise("fence.acq_rel.gpu; mov.u32 $0, $1;", "=r,r", [x], dtype=tl.int32,
                                     is_pure=False, pack=1)


@triton.jit
def _dg_gemm(X, W, Out, Ws, Cnt, M, sx, sw, so, src_step, out_step, K0, V0, R0,
             N: tl.constexpr, K: tl.constexpr, SPLIT: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
             BK: tl.constexpr, FENCE: tl.constexpr, USE_PDL: tl.constexpr):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    split = tl.program_id(0)
    tile = tl.program_id(1)
    n0 = tile * BN
    src = (n0 >= K0).to(tl.int64) + (n0 >= V0).to(tl.int64) - 2 * (n0 >= R0).to(tl.int64)
    rm = tl.arange(0, BM)
    rn = n0 + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    xmask = rm[:, None] < M
    wmask = rn[:, None] < N
    k_lo = split * (K // SPLIT)
    xp = X + src * src_step + rm[:, None] * sx + (k_lo + rk)[None, :]
    wp = W + rn[:, None].to(tl.int64) * sw + (k_lo + rk)[None, :]
    acc = tl.zeros((BM, BN), tl.float32)
    for kk in range(0, K // SPLIT, BK):
        x = tl.load(xp + kk, mask=xmask, other=0.0)
        w = tl.load(wp + kk, mask=wmask, other=0.0)
        acc = tl.dot(x, tl.trans(w), acc)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    omask = xmask & (rn[None, :] < N)
    optr = Out + src * out_step + rm[:, None] * so + rn[None, :]
    if SPLIT == 1:
        tl.store(optr, acc.to(tl.bfloat16), omask)
    else:
        local = tl.arange(0, BM)[:, None] * BN + tl.arange(0, BN)[None, :]
        pmask = xmask & (tl.arange(0, BN)[None, :] < BN)
        base = Ws + tile.to(tl.int64) * (SPLIT * BM * BN)
        tl.store(base + split * (BM * BN) + local, acc, pmask)
        if FENCE:
            _fence(rm)
        tl.debug_barrier()
        arrived = tl.atomic_add(Cnt + tile, 1, sem="acq_rel", scope="gpu")
        if arrived == SPLIT - 1:
            total = tl.load(base + local, pmask, other=0.0, cache_modifier=".cg")
            for s in tl.static_range(1, SPLIT):
                total += tl.load(base + s * (BM * BN) + local, pmask, other=0.0, cache_modifier=".cg")
            tl.store(optr, total.to(tl.bfloat16), omask)
            tl.atomic_xchg(Cnt + tile, 0, sem="relaxed", scope="gpu")


@triton.jit
def _fpval_to_key(x):
    tm = tl.full(x.shape, 0x80000000, tl.uint32)
    fm = tl.full(x.shape, 0xFFFFFFFF, tl.uint32)
    return x ^ tl.where((x & tm) != 0, fm, tm)


@triton.jit
def _pick2(values, slots, i: tl.constexpr):
    return tl.sum(tl.where(slots[None, :] == i, values, 0.0), 1)


@triton.jit
def _r1(X, W, Bias, Ws, Cnt, Logits, Ids, Weights, GlobalScale, route_scale, M, sx, sw,
        N: tl.constexpr, K: tl.constexpr, KG: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr,
        TOPK: tl.constexpr, HAS_BIAS: tl.constexpr, FENCE: tl.constexpr, USE_PDL: tl.constexpr):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    g = tl.program_id(0)
    mt = tl.program_id(1)
    G: tl.constexpr = K // KG
    rows = mt * BM + tl.arange(0, BM)
    cols = tl.arange(0, N)
    rk = tl.arange(0, BK)
    rmask = rows[:, None] < M
    xp = X + rows[:, None] * sx + (g * KG + rk)[None, :]
    wp = W + cols[:, None] * sw + (g * KG + rk)[None, :]
    acc = tl.zeros((BM, N), tl.float32)
    for kk in range(0, KG, BK):
        x = tl.load(xp + kk, mask=rmask, other=0.0)
        w = tl.load(wp + kk)
        acc = tl.dot(x, tl.trans(w), acc)
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()
    local = tl.arange(0, BM)[:, None] * N + cols[None, :]
    pmask = rmask & (cols[None, :] < N)
    base = Ws + mt.to(tl.int64) * (G * BM * N)
    tl.store(base + g * (BM * N) + local, acc, pmask)
    if FENCE:
        _fence(rows)
    tl.debug_barrier()
    arrived = tl.atomic_add(Cnt + mt, 1, sem="acq_rel", scope="gpu")
    if arrived == G - 1:
        logits = tl.load(base + local, pmask, other=0.0, cache_modifier=".cg")
        for s in tl.static_range(1, G):
            logits = logits + tl.load(base + s * (BM * N) + local, pmask, other=0.0, cache_modifier=".cg")
        tl.store(Logits + rows[:, None] * N + cols[None, :], logits, pmask)
        selection = tl.div_rn(1.0, 1.0 + libdevice.exp(-logits))
        if HAS_BIAS:
            selection = selection + tl.load(Bias + cols)[None, :]
        keys = _fpval_to_key(selection.to(tl.uint32, bitcast=True)).to(tl.uint64) << 16
        keys = keys | (N - cols)[None, :].to(tl.uint64)
        top = tl.sort(tl.topk(keys, TOPK, dim=1), dim=1, descending=True)
        slots = tl.arange(0, TOPK)
        ids = (N - (top & 0xFFFF)).to(tl.int32)
        omask = rows[:, None] < M
        tl.store(Ids + rows[:, None] * TOPK + slots[None, :], ids, omask)
        tl.debug_barrier()
        sel = tl.load(Logits + rows[:, None] * N + ids, omask, other=0.0)
        log_probs = tl.minimum(sel, 0.0) - libdevice.log1p(libdevice.exp(-tl.abs(sel)))
        max_lp = tl.max(log_probs, 1)
        shifted = libdevice.exp(log_probs - max_lp[:, None])
        total = ((_pick2(shifted, slots, 0) + _pick2(shifted, slots, 2))
                 + (_pick2(shifted, slots, 1) + _pick2(shifted, slots, 3))) + (
                     (_pick2(shifted, slots, 4) + _pick2(shifted, slots, 6))
                     + (_pick2(shifted, slots, 5) + _pick2(shifted, slots, 7)))
        weights = libdevice.exp(log_probs - (max_lp + libdevice.log(total))[:, None])
        weights *= route_scale
        weights *= tl.load(GlobalScale)
        tl.store(Weights + rows[:, None] * TOPK + slots[None, :], weights, omask)
        tl.atomic_xchg(Cnt + mt, 0, sem="relaxed", scope="gpu")


def _pdl():
    if _S.pdl is None:
        _S.pdl = False
        if not INTERPRET:
            try:
                from sglang.kernels.jit.utils import is_arch_support_pdl
                _S.pdl = bool(is_arch_support_pdl())
            except Exception:
                _S.pdl = False
    return _S.pdl


def _workspace(kind, cfg, device, elems, tiles):
    key = (kind, cfg, str(device))
    if key not in _S.ws:
        _S.ws[key] = (torch.empty(elems, dtype=torch.float32, device=device),
                      torch.zeros(tiles, dtype=torch.int32, device=device))
    ws, cnt = _S.ws[key]
    if ws.numel() < elems or cnt.numel() < tiles:
        raise ValueError(f"DG2 {kind} candidate {cfg}: workspace {ws.numel()} / {cnt.numel()} < {elems} / {tiles}")
    return ws, cnt


def launch(kind, x, w, out, rows, *, cfg=0, src_step=0, out_step=0, ranges=None, pdl=False):
    bn, bk, split, stages, max_rows = CFG[kind][cfg]
    n, k = w.shape
    assert 0 < rows <= max_rows and k % (split * bk) == 0 and x.stride(-1) == 1 and w.stride(-1) == 1
    assert ranges is None or all(r % bn == 0 for r in ranges)
    bm = 64 if rows <= 64 else 128
    warps = 8 if (bm == 128 or bn == 128 or split >= 8) else 4
    tiles = triton.cdiv(n, bn)
    ws, cnt = _workspace(kind, cfg, w.device, tiles * split * 128 * bn, tiles)
    k0, v0, r0 = ranges if ranges is not None else (n, n, n)
    opts = {"launch_pdl": True} if pdl else {}
    _dg_gemm[(split, tiles)](x, w, out, ws, cnt, rows, x.stride(0), w.stride(0), out.stride(-2), src_step, out_step,
                             k0, v0, r0, n, k, split, bm, bn, bk, not INTERPRET, bool(pdl),
                             num_warps=warps, num_stages=stages, enable_fp_fusion=False, **opts)
    return out


def _am():
    from sglang.srt.models.inkling_common import inkling2_attn
    return inkling2_attn


def _ranges(module):
    sizes = module.split_sizes
    k0 = sizes[0]
    v0 = k0 + sizes[1]
    return k0, v0, v0 + sizes[2]


def _adjacent(sources):
    q = sources.q
    return all(x.is_contiguous() and x.shape == q.shape and x.dtype == q.dtype
               and x.untyped_storage().data_ptr() == q.untyped_storage().data_ptr()
               and x.data_ptr() == q.data_ptr() + i * q.nbytes for i, x in enumerate(sources))


def _kind(sources):
    distinct = len({id(sources.q), id(sources.k), id(sources.v)})
    return "qkvr3" if distinct == 3 else "qkvr1" if distinct == 1 else None


def project(module, sources):
    q = sources.q
    rows = q.shape[0] if q.dim() == 2 else 0
    kind = _kind(sources)
    if not getattr(module.qkvr, "gather_output", False) and not _sp_active():
        got = pg.project(module, sources, kind, rows, _ranges(module), _pdl())
        if got is not None:
            return got
    cfg = _S.choice.get((kind, rows))
    if cfg is None or q.dtype != torch.bfloat16 or not q.is_contiguous():
        return None
    if kind == "qkvr3" and not _adjacent(sources):
        return None
    if getattr(module.qkvr, "gather_output", False) or _sp_active():
        return None
    w = module.qkvr.weight
    sizes = module.split_sizes
    n = w.shape[0]
    _S.stats[kind] += 1
    if kind == "qkvr3":
        buf = torch.empty((3, rows, n), dtype=w.dtype, device=w.device)
        launch("qkvr", q, w, buf, rows, cfg=cfg, src_step=q.numel(), out_step=rows * n, ranges=_ranges(module),
               pdl=_pdl())
        qp = buf[0].split(sizes, dim=-1)[:6]
        return qp[0], buf[1].split(sizes, dim=-1)[1], buf[2].split(sizes, dim=-1)[2], qp[3], qp[4], qp[5]
    out = torch.empty((rows, n), dtype=w.dtype, device=w.device)
    launch("qkvr", q, w, out, rows, cfg=cfg, pdl=_pdl())
    p = out.split(sizes, dim=-1)[:6]
    return p[0], p[1], p[2], p[3], p[4], p[5]


def _symm():
    from sglang.srt.distributed.device_communicators.pynccl_allocator import use_symmetric_memory
    return use_symmetric_memory(_am().get_parallel().attn_tp_group)


def _wo_out(module, rows):
    with _symm():
        return torch.empty((rows, module.wo_ud.weight.shape[0]), dtype=module.wo_ud.weight.dtype, device=module.wo_ud.weight.device)


def _pg_serving(module):
    def of(kind, w, xs, rows):
        cfg = _S.choice.get((kind, rows))
        if cfg is None:
            stacked = torch.cat(xs) if len(xs) == 3 else xs[0]
            return lambda: torch.nn.functional.linear(stacked, w)
        if kind == "qkvr3":
            src, out = torch.stack(xs), torch.empty((3, rows, w.shape[0]), dtype=w.dtype, device=w.device)
            return functools.partial(launch, "qkvr", src[0], w, out, rows, cfg=cfg, src_step=src[0].numel(), out_step=rows * w.shape[0], ranges=_ranges(module), pdl=_pdl())
        out = torch.empty((rows, w.shape[0]), dtype=w.dtype, device=w.device)
        return functools.partial(launch, "wo" if kind == "wo" else "qkvr", xs[0], w, out, rows, cfg=cfg, pdl=_pdl())
    return of


def wo(module, x):
    w = module.wo_ud.weight
    rows = x.numel() // x.shape[-1]
    if x.dtype == w.dtype and x.shape[-1] == w.shape[1] and not _sp_active() and pg.claims(rows):
        return pg.wo_ex(w, x.reshape(rows, x.shape[-1]), lambda: _wo_out(module, rows), _pdl(), module.layer_id).view(*x.shape[:-1], w.shape[0])
    if x.dtype != torch.bfloat16 or not x.is_contiguous():
        return None
    flat = x.reshape(-1, x.shape[-1])
    if not _sp_active():
        got = pg.wo(w, flat, lambda: _wo_out(module, rows), _pdl())
        if got is not None:
            return got.view(*x.shape[:-1], w.shape[0])
    cfg = _S.choice.get(("wo", rows))
    if cfg is None:
        return None
    if flat.shape[1] != w.shape[1] or _sp_active():
        return None
    with _symm():
        out = torch.empty((rows, w.shape[0]), dtype=w.dtype, device=w.device)
    _S.stats["wo"] += 1
    launch("wo", flat, w, out, rows, cfg=cfg, pdl=_pdl())
    return out.view(*x.shape[:-1], w.shape[0])


def _sp_active():
    from sglang.srt.runtime_context import get_forward
    return bool(get_forward().sp_active)


def _moe():
    from sglang.srt.models.inkling_common import inkling2_moe
    return inkling2_moe


def gate(gate_module, x):
    rows = x.shape[0]
    path = _S.router.get(rows) if _S.router_ok and x.dim() == 2 else None
    if not path:
        return gate_module(x)
    _S.stats["router"] += 1
    if path == 2:
        r1 = _S.r1_mods.get(id(gate_module))
        if r1 is None:
            r1 = _S.r1_mods[id(gate_module)] = _r1_ok(gate_module)
        if r1:
            weights, ids, _ = router_r1(gate_module, x.contiguous())
            return weights, ids
    from sglang.kernels.ops.gemm.inkling2_linear import linear_k_group_partials
    stock = _moe()
    partials = linear_k_group_partials(x.contiguous(), gate_module.weight)
    if gate_module.topk == 8:
        _, ids, weights = stock.route_topk(partials, gate_module.bias, gate_module.topk, gate_module.route_scale,
                                           gate_module._one)
        return weights, ids
    logits, ids = stock.route_topk(partials, gate_module.bias, gate_module.topk)
    weights, _ = stock.renorm_topk_logits_scaled(logits, ids, 0, gate_module.route_scale, gate_module._one)
    return weights, ids


def _r1_ok(gate_module):
    w = getattr(gate_module, "weight", None)
    b = getattr(gate_module, "bias", None)
    return (w is not None and w.dtype == torch.bfloat16 and w.dim() == 2 and w.shape[0] == 128 and w.is_contiguous()
            and w.shape[1] % R1_KG == 0 and gate_module.topk == 8 and gate_module.route_scale is not None
            and (b is None or (b.dtype == torch.float32 and b.is_contiguous())))


def router_r1(gate_module, x):
    w, bias = gate_module.weight, gate_module.bias
    m, k = x.shape
    n = w.shape[0]
    assert 0 < m <= DG_MAX_ROWS and x.stride(-1) == 1
    tiles = triton.cdiv(m, R1_BM)
    full = triton.cdiv(DG_MAX_ROWS, R1_BM)
    ws, cnt = _workspace("r1", 0, x.device, full * (k // R1_KG) * R1_BM * n, full)
    logits = torch.empty((m, n), dtype=torch.float32, device=x.device)
    ids = torch.empty((m, 8), dtype=torch.int32, device=x.device)
    weights = torch.empty((m, 8), dtype=torch.float32, device=x.device)
    pdl = _pdl()
    opts = {"launch_pdl": True} if pdl else {}
    _r1[(k // R1_KG, tiles)](x, w, bias if bias is not None else logits, ws, cnt, logits, ids, weights,
                             gate_module._one, float(gate_module.route_scale), m, x.stride(0), w.stride(0), n, k, R1_KG,
                             R1_BM, R1_BK, 8, bias is not None, not INTERPRET, bool(pdl), num_warps=R1_WARPS,
                             num_stages=2, enable_fp_fusion=False, **opts)
    return weights, ids, logits


def _wanted(module, kind, rows):
    if _S.choice.get((kind, rows)) is not None or _S.choice.get(("wo", rows)) is not None:
        return True
    if pg.wants(kind, rows) or pg.wants("wo", rows):
        return True
    return bool(getattr(module, "is_local", False)) and 0 < rows <= LOCAL_ROWS and not rows % 8 and (wv.WV_ON or lcf.LCF_ON)


def applies(module, forward_batch, hidden_states):
    if not (DG_ON and _S.ok and id(module) in _S.mods) or not forward_batch.forward_mode.is_target_verify():
        return False
    if isinstance(hidden_states, torch.Tensor):
        kind, rows = "qkvr1", hidden_states.shape[0]
    else:
        kind, rows = _kind(hidden_states), hidden_states[0].shape[0]
    if not _wanted(module, kind, rows):
        return False
    am = _am()
    parallel = am.get_parallel()
    push = module.group_all_reduce or (parallel.moe_ep_size > 1
                                       and am.envs.SGLANG_OPT_INKLING2_ATTN_PUSH_ALL_REDUCE.get())
    return (push and am.get_model().kv_cache_dtype != "mxfp8" and am.get_platform().is_sm90
            and am.serving_attention_backend(forward_batch) == "fa4")


def attention(module, hidden_states, positions, forward_batch, wrap=None, *, pass_idx=0):
    index = module.pass_attn_index[pass_idx]
    attn = module.attn[index] if isinstance(module.attn, torch.nn.ModuleList) else module.attn
    if wrap is not None:
        attn = wrap(attn)
    conv_layer_id = module.conv_layer_ids[pass_idx]
    am = _am()
    _S.stats["attn"] += 1
    with module.k_sconv.state_layer_override(conv_layer_id), module.v_sconv.state_layer_override(conv_layer_id):
        sources = (am.AttentionSources(hidden_states, hidden_states, hidden_states)
                   if isinstance(hidden_states, torch.Tensor) else hidden_states)
        got = project(module, sources)
        q, k, v, r, gate_, sinks = got if got is not None else module._project_sources(sources)
        q, k, v, rel_bias = module._decode_prologue(q, k, v, r, sources, positions, forward_batch, False, verify=True)
        ctx = (lcf.Context(gate_, sinks, am.combine_gate_sink)
               if lcf.LCF_ON and wrap is None and getattr(module, "is_local", False) else None)
        with lcf.active(ctx):
            output = attn(q, k, v, forward_batch, rel_bias=rel_bias, rel_bias_compact_decode=True,
                          rel_bias_decode_epilogue=(ctx.epilogue if ctx is not None else
                                                    functools.partial(am.combine_gate_sink, gate=gate_, sinks=sinks)))
        out = wo(module, output)
        if out is None:
            out, _ = module.wo_ud(output)
        elif pg.reduced(out):
            return out
        return am.get_parallel().attn_tp_group.all_reduce(out)


def _shape(module):
    return (tuple(module.qkvr.weight.shape), tuple(module.wo_ud.weight.shape), _ranges(module))


def _module_ok(module):
    qkvr, wo_ud = module.qkvr, module.wo_ud
    w, o = getattr(qkvr, "weight", None), getattr(wo_ud, "weight", None)
    if w is None or o is None or qkvr.bias is not None or wo_ud.bias is not None:
        return False, "qkvr / wo_ud bias or no weight"
    if w.dtype != torch.bfloat16 or o.dtype != torch.bfloat16 or not w.is_contiguous() or not o.is_contiguous():
        return False, f"weights {w.dtype} / {o.dtype}, contiguous {w.is_contiguous()} / {o.is_contiguous()}"
    merged, row = _stock_linears()
    if type(qkvr).forward is not merged.forward or type(wo_ud).forward is not row.forward:
        return False, f"qkvr {type(qkvr).__name__} / wo_ud {type(wo_ud).__name__} not stock's linears"
    if type(qkvr.quant_method).__name__ != "UnquantizedLinearMethod" or \
            type(wo_ud.quant_method).__name__ != "UnquantizedLinearMethod":
        return False, "a quantized qkvr / wo_ud"
    if wo_ud.reduce_results or getattr(wo_ud, "use_decode_attn_tp", False) or not wo_ud.input_is_parallel:
        return False, "wo_ud reduces / splits its input"
    if getattr(qkvr, "gather_output", False) or not getattr(wo_ud, "use_dp_attention_reduce", False):
        return False, "qkvr gathers its output / wo_ud not on the attention group's symmetric memory"
    if not _tiles_ok(_ranges(module), w.shape[1], o.shape[1]):
        return False, f"split sizes {module.split_sizes} / K {w.shape[1]}, {o.shape[1]} off the tiles"
    if not module.fused_decode_prologue:
        return False, "no fused decode prologue (stock's compact verify path)"
    if _S.shape is not None and _shape(module) != _S.shape:
        return False, f"shapes {_shape(module)} differ from the self-tested {_S.shape}"
    return True, ""


def _tiles_ok(ranges, k_qkvr, k_wo):
    return all(not any(r % bn for r in ranges) and not k_qkvr % (split * bk) for bn, bk, split, _, _ in CFG["qkvr"]) \
        and all(not k_wo % (split * bk) for _, bk, split, _, _ in CFG["wo"])


def _serving(kind, rows):
    return [i for i, c in enumerate(CFG[kind]) if rows <= c[4]]


def _stock_linears():
    from sglang.srt.layers import linear
    return linear.MergedColumnParallelLinear, linear.RowParallelLinear


def _rel(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-6)).max().item()


def _self_test(module, pdl):
    w, o = module.qkvr.weight, module.wo_ud.weight
    dev = w.device
    g = torch.Generator(device="cpu").manual_seed(DG_SEED)
    worst, k0, v0, r0 = 0.0, *_ranges(module)
    kept = [(0, slice(0, k0)), (0, slice(r0, None)), (1, slice(k0, v0)), (2, slice(v0, r0))]
    for rows in (8, 40, 64, 72, 120, 128):
        src = (torch.randn((3, rows, w.shape[1]), generator=g) * 0.5).to(torch.bfloat16).to(dev)
        stock = torch.nn.functional.linear(src.reshape(-1, w.shape[1]), w).view(3, rows, -1)
        x = (torch.randn((rows, o.shape[1]), generator=g) * 0.5).to(torch.bfloat16).to(dev)
        want_wo = torch.nn.functional.linear(x, o)
        for cfg in _serving("qkvr", rows):
            one = launch("qkvr", src[0], w, torch.empty((rows, w.shape[0]), dtype=w.dtype, device=dev), rows, cfg=cfg,
                         pdl=pdl)
            three, again = (launch("qkvr", src[0], w, torch.empty((3, rows, w.shape[0]), dtype=w.dtype, device=dev),
                                   rows, cfg=cfg, src_step=src[0].numel(), out_step=rows * w.shape[0],
                                   ranges=(k0, v0, r0), pdl=pdl) for _ in range(2))
            worst = max(worst, _rel(one, stock[0]), *(_rel(three[i][:, c], stock[i][:, c]) for i, c in kept))
            if not all(torch.equal(three[i][:, c], again[i][:, c]) for i, c in kept):
                return False, f"qkvr candidate {cfg} not deterministic at {rows} rows"
        for cfg in _serving("wo", rows):
            got = launch("wo", x, o, torch.empty((rows, o.shape[0]), dtype=o.dtype, device=dev), rows, cfg=cfg,
                         pdl=pdl)
            worst = max(worst, _rel(got, want_wo))
    for key, (_, cnt) in _S.ws.items():
        if int(cnt.abs().sum().item()):
            return False, f"{key[0]} candidate {key[1]} arrival counters not reset"
    return worst <= DG_TOL, f"row rel err {worst:.1e} vs stock F.linear (PDL {bool(pdl)})"


def _release():
    if torch.cuda.is_available() and not torch.cuda.is_current_stream_capturing():
        torch.cuda.empty_cache()


def _flush(dev):
    if _S.flush is None:
        _S.flush = torch.ones(DG_FLUSH_BYTES // 4, dtype=torch.float32, device=dev)
    return _S.flush.sum()


def _graph_us(fn, dev):
    if _S.stream is None:
        from bv_core import gbench as _gb  # r4st: the device's one check stream
        _S.stream = _gb.stream(dev)
    def capture(f):
        s = _S.stream
        s.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(s):
            for _ in range(DG_REPS):
                _flush(dev)
                f()
        torch.cuda.current_stream(dev).wait_stream(s)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=s, capture_error_mode="thread_local"):
            for _ in range(DG_REPS):
                _flush(dev)
                f()
        return graph
    def timed(graph):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        graph.replay()
        b.record()
        b.synchronize()
        return a.elapsed_time(b) * 1000.0 / DG_REPS
    full, base = capture(fn), capture(lambda: None)
    diffs = sorted(timed(full) - timed(base) for _ in range(DG_PAIRS))
    del full, base
    return max(diffs[len(diffs) // 2], 1e-3)


def _slot(kind_index, row_index, which):
    return (kind_index * len(DG_ROWS) + row_index) * (1 + NCAND) + which


def _bench_attn(module, vec):
    w, o = module.qkvr.weight, module.wo_ud.weight
    dev = w.device
    g = torch.Generator(device="cpu").manual_seed(DG_SEED + 1)
    ranges, pdl = _ranges(module), _pdl()
    for i, rows in enumerate(DG_ROWS):
        src = (torch.randn((3, rows, w.shape[1]), generator=g) * 0.5).to(torch.bfloat16).to(dev)
        flat3 = src.reshape(-1, w.shape[1])
        x = (torch.randn((rows, o.shape[1]), generator=g) * 0.5).to(torch.bfloat16).to(dev)
        o1 = torch.empty((rows, w.shape[0]), dtype=w.dtype, device=dev)
        o3 = torch.empty((3, rows, w.shape[0]), dtype=w.dtype, device=dev)
        ow = torch.empty((rows, o.shape[0]), dtype=o.dtype, device=dev)
        cases = {
            "qkvr1": (lambda: torch.nn.functional.linear(src[0], w),
                      {c: functools.partial(launch, "qkvr", src[0], w, o1, rows, cfg=c, pdl=pdl)
                       for c in _serving("qkvr", rows)}),
            "qkvr3": (lambda: torch.nn.functional.linear(flat3, w),
                      {c: functools.partial(launch, "qkvr", src[0], w, o3, rows, cfg=c, src_step=src[0].numel(),
                                            out_step=rows * w.shape[0], ranges=ranges, pdl=pdl)
                       for c in _serving("qkvr", rows)}),
            "wo": (lambda: torch.nn.functional.linear(x, o),
                   {c: functools.partial(launch, "wo", x, o, ow, rows, cfg=c, pdl=pdl) for c in _serving("wo", rows)}),
        }
        for j, kind in enumerate(DG_KINDS):
            stock, impl = cases[kind]
            vec[_slot(j, i, 0)] = _graph_us(stock, dev)
            for c, f in impl.items():
                vec[_slot(j, i, 1 + c)] = _graph_us(f, dev)


def _decide_attn(total):
    choice = {}
    for j, kind in enumerate(DG_KINDS):
        for i, rows in enumerate(DG_ROWS):
            ts = total[_slot(j, i, 0)]
            tb, best = min((total[_slot(j, i, 1 + c)], c) for c in range(NCAND))
            if tb < DG_BIG and ts >= DG_MIN_GAIN * tb:
                choice[(kind, rows)] = best
    return choice


def _attn_trial(module, vec, pdl):
    ok, why = _self_test(module, pdl)
    if ok:
        _bench_attn(module, vec)
    return ok, why


def _dev():
    return torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")


def _checked(module):
    try:
        return _module_ok(module) if DG_ON else (False, "switch DG_ON off")
    except Exception as e:
        return False, f"shape check raised {type(e).__name__}: {str(e)[:120]}"


def prepare_attn(module, reduce_sum):
    f8d.prepare(module, reduce_sum)
    if _S.ok is not None:
        ok, why = _checked(module)
        if ok and _S.ok:
            _S.mods.add(id(module))
        elif not ok and _S.ok:
            _say(f"DG2 OFF for layer {getattr(module, 'layer_id', '?')}: {why}")
        return
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        _S.ok, _S.reason = False, "first call under CUDA-graph capture"
        _say(f"DG2 attention GEMMs OFF: {_S.reason}")
        return
    n = len(DG_KINDS) * len(DG_ROWS) * (1 + NCAND)
    vec = torch.full((n + 2,), DG_BIG, dtype=torch.float32, device=_dev())
    vec[n], vec[n + 1] = 0.0, 1.0
    try:
        ok, why = _checked(module)
        if not ok:
            raise ValueError(why)
        _S.shape = _shape(module)
        pdl = _pdl()
        try:
            ok, why = _attn_trial(module, vec, pdl)
            failure = None if ok else why
        except Exception as e:
            if not pdl:
                raise
            ok, failure = False, f"{type(e).__name__}: {str(e)[:120]}"
        if not ok and pdl:
            _S.pdl = False
            vec[:n] = DG_BIG
            ok, why = _attn_trial(module, vec, False)
            why = f"{why} (PDL off: the PDL path gave {failure})"
    except Exception as e:
        ok, why = False, f"{type(e).__name__}: {str(e)[:160]}"
    if not ok:
        vec[:n] = DG_BIG
        vec[n] = 1.0
    _S.flush = None
    _release()
    total, world = reduce_sum(vec)
    total = total.tolist()
    agreed = total[n] < 0.5 and total[n + 1] > world - 0.5
    _S.choice = _decide_attn(total) if agreed else {}
    _S.ok = bool(agreed)
    _S.reason = why if agreed else (f"{why}; a rank voted stock or the agreement failed (fail {total[n]:.0f}, ranks "
                                    f"{total[n + 1]:.0f} of {world})")
    if _S.ok:
        _S.mods.add(id(module))
    for j, kind in enumerate(DG_KINDS):
        row = " ".join(f"{r}:{min(total[_slot(j, i, 0)], 999):.1f}/" + "|".join(
            f"{min(total[_slot(j, i, 1 + c)], 999):.1f}" for c in range(NCAND)) for i, r in enumerate(DG_ROWS))
        taken = [f"{r}#{_S.choice[(kind, r)]}" for r in DG_ROWS if (kind, r) in _S.choice]
        _say(f"DG2 {kind} summed stock/own us {row} -> own at {taken or 'none'}")
    _say(f"DG2 attention GEMMs {'ON' if _S.ok else 'OFF'}: {_S.reason}")
    if agreed:
        pg.prepare(module, reduce_sum, rows_list=DG_ROWS, ranges=_ranges(module), serving=_pg_serving(module), graph_us=_graph_us, pdl=_pdl(), capturing=lambda: torch.cuda.is_available() and torch.cuda.is_current_stream_capturing(), group=_am().get_parallel().attn_tp_group)
        _S.flush = None
        _release()


def prepare_router(gate_module, reduce_sum):
    if _S.router_ok is not None:
        return _S.router_ok
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        _S.router_ok = False
        _say("DG2 router OFF: first call under CUDA-graph capture")
        return False
    n = len(DG_ROWS)
    vec = torch.zeros(3 * n + 2, dtype=torch.float32, device=_dev())
    vec[3 * n + 1] = 1.0
    why = "switch DG_ON off"
    if DG_ON:
        try:
            from sglang.kernels.ops.gemm.inkling2_linear import linear_k_group_partials
            w = gate_module.weight
            dev = w.device
            if w.dtype != torch.bfloat16 or w.dim() != 2 or not w.is_contiguous() or gate_module.topk != 8:
                raise ValueError(f"router weight {w.dtype} {tuple(w.shape)}, top-{gate_module.topk}")
            stock = _moe()
            bias, scale, one = gate_module.bias, gate_module.route_scale, gate_module._one
            r1 = _r1_ok(gate_module)
            _S.r1_mods[id(gate_module)] = r1
            r1_note = "tested" if r1 else "n/a"
            g = torch.Generator(device="cpu").manual_seed(DG_SEED + 2)
            worst = 0.0
            for i, rows in enumerate(DG_ROWS):
                x = (torch.randn((rows, w.shape[1]), generator=g) * 0.5).to(torch.bfloat16).to(dev)
                want = torch.mm(x, w.t(), out_dtype=torch.float32)
                worst = max(worst, _rel(linear_k_group_partials(x, w).sum(0), want))
                vec[i] = _graph_us(lambda: stock.route_topk(torch.mm(x, w.t(), out_dtype=torch.float32)[None], bias, 8,
                                                            scale, one), dev)
                vec[n + i] = _graph_us(lambda: stock.route_topk(linear_k_group_partials(x, w), bias, 8, scale, one),
                                       dev)
                vec[2 * n + i] = DG_BIG
                if r1:
                    rw, ri, rl = router_r1(gate_module, x)
                    _, si, sw = stock.route_topk(rl[None], bias, 8, scale, one)
                    if not (torch.equal(ri, si) and torch.equal(rw, sw)):
                        r1, r1_note = False, f"OFF (selection differs from stock route_topk at {rows} rows)"
                        _S.r1_mods[id(gate_module)] = False
                    else:
                        worst = max(worst, _rel(rl, want))
                        vec[2 * n + i] = _graph_us(lambda: router_r1(gate_module, x), dev)
            if worst > DG_TOL:
                raise ValueError(f"router logits row rel err {worst:.1e}")
            cnt = _S.ws.get(("r1", 0, str(dev)))
            if cnt is not None and int(cnt[1].abs().sum().item()):
                raise ValueError("R1 arrival counters not reset")
            if not r1:
                vec[2 * n:3 * n] = DG_BIG
            why = f"logits row rel err {worst:.1e}, R1 {r1_note}"
        except Exception as e:
            vec[:3 * n] = 0.0
            vec[3 * n] = 1.0
            why = f"{type(e).__name__}: {str(e)[:160]}"
    else:
        vec[3 * n] = 1.0
    _S.flush = None
    _release()
    total, world = reduce_sum(vec)
    total = total.tolist()
    ok = total[3 * n] < 0.5 and total[3 * n + 1] > world - 0.5
    _S.router = {}
    if ok:
        for i, rows in enumerate(DG_ROWS):
            ts, tk, tr = (total[j * n + i] for j in range(3))
            best, tb = (2, tr) if tr < tk else (1, tk)
            if ts >= DG_MIN_GAIN * tb:
                _S.router[rows] = best
    _S.router_ok = ok and bool(_S.router)
    row = " ".join(f"{r}:{total[i]:.1f}/{total[n + i]:.1f}/{min(total[2 * n + i], 999):.1f}"
                   for i, r in enumerate(DG_ROWS))
    _say(f"DG2 router {'ON' if _S.router_ok else 'OFF'} ({why}); summed stock/kgroup/R1 us {row} -> "
         f"{[f'{r}#{_S.router[r]}' for r in DG_ROWS if r in _S.router] or 'none'}")
    return _S.router_ok
