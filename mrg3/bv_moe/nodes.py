import torch
from bv_core import lattn
from bv_core import levlog
from bv_core import sb1
from bv_moe import ctrl as c1k
from bv_moe import epr
from bv_moe import fnv
from bv_moe import m14
from bv_moe import mdec as mdk
from bv_moe import mdg2
from bv_moe import mrt
from bv_moe import mxb
from bv_moe import mx8
from bv_moe import pfmoe as pf
from bv_moe import spx
from bv_moe import swq
from bv_moe import vcut

BLOCK_BANDS = {
    "nvfp4": ((96, 224, 16), (225, 512, 32)),
    "mxfp8": ((96, 224, 16), (225, 512, 32)),
}
GEMV_BAND = {}
MARLIN_FLAGS = {}
GEMV_CFG = {"nvfp4": ((16, 64, (1, 4)),)}
BF16_COMBINE_TOKENS = (1024, 8192)
PF_BAND = (4096, 16384)
PF_ON = False
PF_PREFETCH = False
PF_CACHE = False
PF_CACHE_MIN_VISITS = 2
PF_CACHE_RESERVE_GIB = 10.0
PF_CACHED_MIN_TOKENS = 1536
PF_FUSED_META = True
PF_FQ_SCATTER = True
OWN_PDL = True
M14_BANDS = {}
M14_TEST_TOKENS = (16, 64, 256, 512)
PF_GRAPH_PREFETCH = False
M15_RESERVE_GIB = 8.0
DEC_COMBINE_TOKENS = (1, 512)
PF_COMBINE_OP = "two_shot"
SWQ_FUSED = True
M10_TEST_ROWS = (1, 64, 520, 1100)
M9_TEST_SHAPES = ((64, 8, torch.bfloat16), (1100, 8, torch.bfloat16), (1100, 1, torch.bfloat16),
                  (64, 8, torch.float32), (1100, 1, torch.float32))
FQ_FUSED = True
FQ_MIN_ROWS = 256
FQ_WARPS = 2
SWQ_WARPS = ((1024, 8), (1 << 62, 4))
C1_CONTROLLER = True
C1_SELF_TEST_TOL = 0.0
C1_WARM_TOKENS = (1, 8, 16, 40, 64, 72, 128, 136, 256, 264, 512, 520, 1024, 1100, 4096, 4100, 4112)
C1_MIN_TOKENS = 64
A1_MIN_TOKENS = 1024
A2_ATTN_AR = True
SB1_ON = False
SB1_EAGER_CHECKS = 4
SB1_LOCAL_ONLY = True
SELF_TEST_TOL = 1e-2


class _State:
    tested = {}
    served = {}
    combine_warm = None
    pf = None
    pf_ok = {}
    pfx = None
    dec_combine = None
    pf_combine_op = "multimem"
    c1 = None
    a1 = None
    a2 = None
    sb1 = None
    sb1_checks = 0
    m9 = None
    m10 = None
    c1_pdl = False
    cache = {}
    cache_learn = None
    pdl = None
    m14 = None
    m15 = None


class _Prefetch:
    def __init__(self, device, slot0):
        self.w13 = [slot0[0], None]
        self.w2 = [slot0[1], None]
        self.owner = [None, None]
        self.ready = [None, None]
        from bv_core import gbench as _gb  # r4st: a registered side stream
        self.stream = _gb.side(device, "PFX")
        self.seq = []
        self.learned = False
        self.dead = False
        self.pos = -1
        self.hits = 0
        self.misses = 0

    def invalidate(self):
        self.stream.synchronize()
        self.owner = [None, None]
        self.ready = [None, None]

    def advance(self, key):
        if self.dead:
            return
        if not self.learned:
            if self.seq and key is self.seq[0]:
                self.learned, self.pos = True, 0
                _say(f"M5 prefill prefetch: learnt a {len(self.seq)}-visit prefill order")
            else:
                self.seq.append(key)
                self.pos = len(self.seq) - 1
                if len(self.seq) > 256:
                    self.dead = True
                    _say("M5 prefill prefetch OFF: no repeating visit order in 256 prefill visits")
            return
        if key is self.seq[0]:
            self.pos = 0
        elif 0 <= self.pos < len(self.seq) - 1 and self.seq[self.pos + 1] is key:
            self.pos += 1
        else:
            self.pos = -1

    def ensure_slot1(self):
        if self.w13[1] is not None or self.dead:
            return not self.dead
        try:
            self.w13[1] = torch.empty_like(self.w13[0])
            self.w2[1] = torch.empty_like(self.w2[0])
            gb = (self.w13[0].numel() + self.w2[0].numel()) * 2 / 2 ** 30
            _say(f"M5 prefill prefetch ON: second {gb:.2f} GiB BF16 weight slot allocated")
            return True
        except Exception as e:
            self.w13[1] = self.w2[1] = None
            self.dead = True
            _say(f"M5 prefill prefetch OFF: second slot: {type(e).__name__}: {str(e)[:120]}")
            return False

    def predict(self):
        if self.dead or not self.learned or self.pos < 0:
            return None
        return self.seq[(self.pos + 1) % len(self.seq)]


def _capturing():
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _say(msg):
    print(f"[bv_moev] {msg}", flush=True)


def _stock_module():
    from sglang.srt.models.inkling_common import inkling2_moe
    return inkling2_moe


def _agree(module, ok):
    group = _stock_module().get_parallel().moe_ep_group
    if group.world_size == 1:
        return ok
    flag = torch.ones(1, dtype=torch.float32, device=module._marlin["w13"][0].device) * (1.0 if ok else 0.0)
    total = group.all_reduce(flag)
    return bool(total.item() >= group.world_size - 0.5)


def _band(bands, fmt, tokens):
    lo_hi = bands.get(fmt)
    return lo_hi is not None and lo_hi[0] <= tokens <= lo_hi[1]


def _block_for(fmt, tokens):
    block = mx8.block(fmt, tokens)
    if block is not None:
        return block
    block = mxb.size(fmt, tokens, count=False)
    if block is not None:
        return block
    for lo, hi, block in BLOCK_BANDS.get(fmt, ()):
        if lo <= tokens <= hi:
            return block
    return None


def _fmt(module):
    marlin = getattr(module, "_marlin", None)
    if not marlin or "w13" not in marlin or "w2" not in marlin:
        return None
    return "nvfp4" if marlin["w13"][2] is not None else "mxfp8"


def _m14_serves(fmt, name, tokens):
    band = M14_BANDS.get(name)
    return fmt == "nvfp4" and band is not None and band[0] <= tokens <= band[1] and bool(_State.m14)


def _matmul(module, fmt, name, xq, top_k, counts, offsets, dst2src, tokens, kind):
    if isinstance(module, vcut.Proxy):
        return vcut.gemm(module, name, xq, kind[1], top_k)
    m90 = _stock_module().marlin_sm90
    n = module.output_sizes[name]
    if not isinstance(kind, str) and len(kind) > 2 and name in kind[2]:
        return mdk.matmul(module, name, xq, top_k, counts, offsets, dst2src, tokens, _stock_module(), _capturing,
                          _say)
    if kind != "gemv" and _m14_serves(fmt, name, tokens):
        return m14.gemm(xq, module._marlin[name], n, dst2src, offsets, top_k, pdl=_pdl())
    if kind == "gemv":
        splits = warps = None
        for lo, hi, cfg in GEMV_CFG.get(fmt, ()):
            if lo <= tokens <= hi:
                splits, warps = cfg
        return m90.gemv(xq, module._marlin[name], n, (counts, offsets, dst2src), top_k, tokens, splits, warps)
    routing = kind[1]
    if name == "w13":
        levlog.count("MDG2", mdg2.serves(module, fmt, tokens, routing) and not isinstance(module, epr._Proxy))
    if mdg2.serves(module, fmt, tokens, routing) and not isinstance(module, epr._Proxy):
        return mdg2.gemm(module, name, xq, routing, top_k)
    if fmt == "mxfp8":
        got = mx8.gemm(module, name, xq, routing, top_k, tokens)
        if got is not None:
            return got
    flags = MARLIN_FLAGS.get((fmt, routing[3]))
    if not flags:
        return m90.gemm(xq, module._marlin[name], n, routing, top_k)
    return _marlin_gemm(m90, xq, module._marlin[name], n, routing, top_k, flags)


def _marlin_gemm(m90, xq, marlin, out_size, routing, top_k, flags):
    from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
    weight, scales, global_scale = marlin
    rows, width = xq.shape
    out = torch.empty((rows * top_k, out_size), dtype=torch.bfloat16, device=xq.device)
    if rows:
        sorted_ids, expert_ids, num_padded, size = routing
        workspace, topk_weights = m90._workspace(xq.device, torch.cuda.current_stream(xq.device).cuda_stream)
        moe_wna16_marlin_gemm(
            xq, out, weight, None, scales, global_scale, None, None, None, workspace, sorted_ids, expert_ids,
            num_padded, topk_weights, moe_block_size=size, top_k=top_k, mul_topk_weights=False, is_ep=False,
            b_q_type=(m90._scalar_types.float4_e2m1f if global_scale is not None
                      else m90._scalar_types.float8_e4m3fn),
            size_m=rows, size_n=out_size, size_k=width, is_k_full=True,
            **dict({"use_atomic_add": False, "use_fp32_reduce": True}, **flags))
    return out


def prepare_experts(module):
    if type(module).__name__ != "Inkling2Experts":
        raise TypeError(f"bv_moev serves Inkling2Experts, got {type(module).__name__}")
    fmt = _fmt(module)
    if fmt is None or getattr(module, "native_sm120", False):
        return module
    if fmt not in _State.tested:
        sm90 = torch.cuda.get_device_capability(module._marlin["w13"][0].device) == (9, 0)
        _State.tested[fmt] = (sm90, "stock Marlin plans per token band" if sm90 else "not sm90")
        _say(f"M1/M2 {fmt} route {'ON' if sm90 else 'OFF'}: {_State.tested[fmt][1]} (bands {BLOCK_BANDS.get(fmt)}, "
             f"gemv {GEMV_BAND.get(fmt)} {GEMV_CFG.get(fmt)})")
    if _State.m9 is None and fmt == "nvfp4":
        _prepare_m9(module)
    if _State.m10 is None and fmt == "nvfp4":
        _prepare_m10(module)
    if _State.m14 is None and fmt == "nvfp4":
        _prepare_m14(module)
    if fmt == "nvfp4":
        mdk.prepare(module, _agree, _say, _capturing, _stock_module())
    if _State.combine_warm is None:
        if PF_ON:
            _warm_combine(module)
        else:
            _State.combine_warm = False
            _say("M4 BF16 prefill combine OFF: PF_ON False (the base's node serves every prefill forward)")
    if _State.dec_combine is None:
        _prepare_dec_combine(module)
    if PF_ON and fmt not in _State.pf_ok:
        _prepare_pf(module, fmt)
    if PF_ON and _State.pfx is None and _State.pf_ok.get(fmt):
        _prepare_prefetch(module)
    return module


def prepare_epr(module, order):
    fmt = _fmt(module)
    if fmt is None or getattr(module, "native_sm120", False) or not _State.tested.get(fmt, (False,))[0]:
        return False
    two_ranks = module.multicast_combine and _ep_world(module) == 2
    return epr.prepare(module, fmt, order, _agree, _say, _capturing, _stock_module(), mdk, _forward_source,
                       lambda tokens: _decode_kind(fmt, tokens, two_ranks),
                       lambda proxy, kind, tokens, n: _marlin_block(proxy, fmt, kind, tokens, n), _pdl)


def _prepare_prefetch(module):
    _State.pfx = False
    if not PF_PREFETCH:
        _say("M5 prefill prefetch OFF: PF_PREFETCH False")
        return
    try:
        st = _State.pf
        _State.pfx = _Prefetch(st["w13"].device, (st["w13"], st["w2"]))
        _say("M5 prefill prefetch armed: side stream; the second slot comes at the first learnt prefill forward")
    except Exception as e:
        _State.pfx = False
        _say(f"M5 prefill prefetch OFF: {type(e).__name__}: {e}")


def _prepare_dec_combine(module):
    _State.dec_combine = False
    if DEC_COMBINE_TOKENS[0] > DEC_COMBINE_TOKENS[1]:
        _say("M7 decode BF16 combine OFF: DEC_COMBINE_TOKENS empty")
        return
    try:
        if torch.cuda.is_current_stream_capturing():
            _say("M7 decode BF16 combine OFF: first call under CUDA-graph capture")
            return
        par = _stock_module().get_parallel()
        ep, tp = par.moe_ep_group, getattr(par, "attn_tp_group", None)
        if ep.world_size != 2:
            _say(f"M7 decode BF16 combine OFF: EP world {ep.world_size}")
            return
        ok, why = False, "the attention TP group is not the EP group"
        try:
            same = (tp is not None and tp.world_size == 2 and module.multicast_combine
                    and list(getattr(ep, "ranks", []) or []) == list(getattr(tp, "ranks", None) or [None]))
            if same:
                device = module._marlin["w13"][0].device
                worst = 0.0
                for rows in (8, 64, DEC_COMBINE_TOKENS[1]):
                    parts = []
                    for r in range(2):
                        g = torch.Generator(device="cpu").manual_seed(4100 + 7 * rows + r)
                        parts.append((torch.randn(rows, 2304, generator=g) * 3).to(torch.bfloat16))
                    want = (parts[0].float() + parts[1].float()).to(torch.bfloat16).float()
                    got = tp.all_reduce(parts[ep.rank_in_group].to(device).contiguous())
                    got = got.float().cpu()
                    if not torch.isfinite(got).all():
                        worst = float("inf")
                        break
                    worst = max(worst, ((got - want).norm(dim=1) / want.norm(dim=1).clamp_min(1e-6)).max().item())
                ok = worst <= SELF_TEST_TOL
                why = f"max row rel err {worst:.2e} vs the BF16-rounded FP32 sum"
        except Exception as e:
            ok, why = False, f"self-test raised {type(e).__name__}: {e}"
        _State.dec_combine = _agree(module, ok)
        if ok and not _State.dec_combine:
            why += " (OFF: a peer rank failed)"
        if _State.dec_combine:
            spx.prepare_ex(module, tp, _stock_module().marlin_sm90.source_partial, _pdl())
        _say(f"M7 decode BF16 combine {'ON' if _State.dec_combine else 'OFF'} for {DEC_COMBINE_TOKENS[0]}.."
             f"{DEC_COMBINE_TOKENS[1]} tokens: {why}")
    except Exception as e:
        _State.dec_combine = False
        _say(f"M7 decode BF16 combine OFF: {type(e).__name__}: {e}")


def _prepare_pf(module, fmt):
    _State.pf_ok[fmt] = False
    try:
        if torch.cuda.is_current_stream_capturing():
            _say(f"M3 {fmt} prefill MoE route OFF: first call under CUDA-graph capture")
            return
        if _ep_world(module) != 2 or not module.multicast_combine or not hasattr(torch, "_grouped_mm"):
            return
        try:
            device = module._marlin["w13"][0].device
            num_local = module.w13_weight.shape[0]
            n13, n2 = module.output_sizes["w13"], module.output_sizes["w2"]
            hidden, inter = n2, n13 // 2
            if not _State.pf:
                _State.pf = dict(
                    w13=torch.empty(num_local, n13, hidden, dtype=torch.bfloat16, device=device),
                    w2=torch.empty(num_local, n2, inter, dtype=torch.bfloat16, device=device),
                    arange=torch.arange(PF_BAND[1] * 8, dtype=torch.int64, device=device),
                    hidden=hidden, inter=inter)
            ok, why = _self_test_pf(module, fmt)
        except Exception as e:
            ok, why = False, f"self-test raised {type(e).__name__}: {e}"
        _State.pf_ok[fmt] = _agree(module, ok)
        if ok and not _State.pf_ok[fmt]:
            why += " (OFF: a peer rank failed)"
        _say(f"M3 {fmt} prefill MoE route {'ON' if _State.pf_ok[fmt] else 'OFF'}: {why}")
    except Exception as e:
        _State.pf_ok[fmt] = False
        _say(f"M3 {fmt} prefill MoE route OFF: {type(e).__name__}: {e}")


def _self_test_pf(module, fmt):
    mod = _stock_module()
    m90, x90 = mod.marlin_sm90, mod.experts_sm90
    num_local = module.w13_weight.shape[0]
    start = module.ep_rank * num_local
    device = module._marlin["w13"][0].device
    g = torch.Generator(device="cpu").manual_seed(77)
    tokens, top_k, hidden = 1024, 8, _State.pf["hidden"]
    ids = torch.rand(tokens, module.num_global_experts, generator=g).topk(top_k, dim=1).indices.to(torch.int32)
    ids = ids.to(device)
    weights = torch.rand(tokens, top_k, generator=g).to(device)
    x = (torch.randn(tokens, hidden, generator=g) * 0.7).to(torch.bfloat16).to(device)
    flat = ids.flatten()
    sorted_ids, perm = torch.sort(flat.to(torch.int16), stable=True)
    counts, offsets, _, _ = mod.compute_grouped_gemm_metadata(sorted_ids, module.num_global_experts, block_size_m=128)
    counts, offsets = counts[start: start + num_local], offsets[start: start + num_local + 1]
    dst2src = perm.to(torch.int32)
    routing = m90.route(counts, offsets, flat.numel(), tokens, dst2src)
    caps = (module.gate_cap, module.up_cap)
    if fmt == "nvfp4":
        xq, x_amax = x90.fake_quantize(x.contiguous())
        acc = m90.gemm(xq, module._marlin["w13"], module.output_sizes["w13"], routing, top_k)
        hid, hamax = m90.swiglu_fake_quantize(acc, flat, weights.flatten(),
                                              (x_amax, module.w13_amax, module.w13_outer_scale_denominator),
                                              start, num_local, top_k, caps)
        scales = (hamax, module.w2_amax, module.w2_outer_scale_denominator)
    else:
        xq = x90.fake_quantize_mxfp8(x.contiguous())
        acc = m90.gemm(xq, module._marlin["w13"], module.output_sizes["w13"], routing, top_k)
        hid = m90.swiglu_fake_quantize_mxfp8(acc, flat, weights.flatten(), start, num_local, caps)
        scales = (None, None, None)
    down = m90.gemm(hid, module._marlin["w2"], module.output_sizes["w2"], routing, 1)
    ref = m90.source_partial(down, flat, scales, start, num_local, top_k)
    if _State.pfx:
        _State.pfx.invalidate()
    impl = _pf_sums(module, fmt, x, weights, ids, torch.empty_like(ref))
    torch.cuda.synchronize(device)
    rows = ref.norm(dim=1) > 0
    if not torch.isfinite(impl[rows]).all():
        return False, "non-finite partial sums"
    err = ((impl - ref).norm(dim=1) / ref.norm(dim=1).clamp_min(1e-6))[rows].max().item()
    return err <= SELF_TEST_TOL, f"max token-row rel err {err:.3e} vs the stock Marlin path"


def _unpack_into(module, fmt, w13, w2):
    unpack = pf.unpack_nvfp4 if fmt == "nvfp4" else pf.unpack_mxfp8
    pdl = _pdl()
    unpack(module._marlin["w13"][0], module._marlin["w13"][1], w13.shape[1], w13.shape[2], w13, pdl=pdl)
    unpack(module._marlin["w2"][0], module._marlin["w2"][1], w2.shape[1], w2.shape[2], w2, pdl=pdl)


def _pdl():
    if _State.pdl is None:
        ok, why = False, "switch OWN_PDL off"
        if OWN_PDL and swq.INTERPRET:
            why = "CPU interpreter"
        elif OWN_PDL:
            try:
                from sglang.kernels.jit.utils import is_arch_support_pdl
                ok = bool(is_arch_support_pdl())
                why = "is_arch_support_pdl()" if ok else "no PDL on this device"
            except Exception as e:
                why = f"probe raised {type(e).__name__}"
        _State.pdl = ok
        _say(f"P1 own-kernel PDL {'ON' if ok else 'OFF'}: {why}")
    return _State.pdl


def _pf_weights(module, fmt):
    st, px = _State.pf, _State.pfx
    if not px or torch.cuda.is_current_stream_capturing():
        if px:
            px.owner, px.ready = [None, None], [None, None]
        _unpack_into(module, fmt, st["w13"], st["w2"])
        return st["w13"], st["w2"], 0
    px.advance(module)
    if px.learned and not px.ensure_slot1():
        _unpack_into(module, fmt, st["w13"], st["w2"])
        px.owner, px.ready = [None, None], [None, None]
        return st["w13"], st["w2"], 0
    cur = torch.cuda.current_stream()
    for s in (0, 1):
        if px.owner[s] is module:
            if px.ready[s] is not None:
                cur.wait_event(px.ready[s])
            px.hits += 1
            return px.w13[s], px.w2[s], s
    nxt = px.predict()
    s = 1 if (nxt is not None and px.owner[0] is nxt) else 0
    if px.ready[s] is not None:
        cur.wait_event(px.ready[s])
    px.owner[s], px.ready[s] = None, None
    _unpack_into(module, fmt, px.w13[s], px.w2[s])
    px.owner[s] = module
    px.misses += 1
    return px.w13[s], px.w2[s], s


def _prefetch_next(module, slot):
    px = _State.pfx
    if not px or torch.cuda.is_current_stream_capturing():
        return
    nxt = px.predict()
    if nxt is None or nxt is module or px.owner[0] is nxt or px.owner[1] is nxt:
        return
    fmt = _fmt(nxt)
    if fmt is None or not _State.pf_ok.get(fmt):
        return
    t = 1 - slot
    queued = torch.cuda.Event()
    queued.record(torch.cuda.current_stream())
    px.owner[t], px.ready[t] = None, None
    px.stream.wait_event(queued)
    with torch.cuda.stream(px.stream):
        _unpack_into(nxt, fmt, px.w13[t], px.w2[t])
        done = torch.cuda.Event()
        done.record(px.stream)
    px.owner[t], px.ready[t] = nxt, done


def _pf_sums(module, fmt, x, weights, ids, out, serve=False):
    mod = _stock_module()
    m90, x90 = mod.marlin_sm90, mod.experts_sm90
    st = _State.pf
    tokens, top_k = ids.shape
    num_local = module.w13_weight.shape[0]
    start = module.ep_rank * num_local
    flat = ids.flatten()
    gam = weights.flatten()
    n = flat.numel()
    sorted_key, perm = pf.local_first_order(flat, start, module.num_global_experts, pdl=_pdl())
    _, offsets, _, _ = mod.compute_grouped_gemm_metadata(sorted_key, module.num_global_experts, block_size_m=128)
    offs = offsets[1: num_local + 1].to(torch.int32)
    cached = _State.cache.get(module) if serve else None
    if cached is not None:
        (w13, w2), slot = cached, None
    elif serve and _State.m15:
        (w13, w2), slot = _State.m15.weights(module, fmt), None
    elif serve:
        w13, w2, slot = _pf_weights(module, fmt)
    else:
        w13, w2, slot = st["w13"], st["w2"], 0
        _unpack_into(module, fmt, w13, w2)
    caps = (module.gate_cap, module.up_cap)
    x_amax = None
    pdl = _pdl()
    scatter = (PF_FQ_SCATTER and PF_FUSED_META and fmt == "nvfp4" and _State.m10 and swq.supported(x.shape[1])
               and x.shape[0] >= FQ_MIN_ROWS)
    if scatter:
        x = x.contiguous()
        src_token, ids_s, gam_s, _, inv = pf.sorted_meta(perm, flat, gam, None, top_k, pdl=pdl)
        xs = torch.empty((n, x.shape[1]), dtype=torch.bfloat16, device=x.device)
        xamax_s = torch.empty(n, dtype=torch.float32, device=x.device)
        swq.fake_quantize_scatter(x, flat, inv, start, num_local, top_k, xs, xamax_s, num_warps=FQ_WARPS, pdl=pdl)
    else:
        if fmt == "nvfp4":
            xq, x_amax = _fake_quantize(x90)(x.contiguous())
        else:
            xq = x90.fake_quantize_mxfp8(x.contiguous())
        if PF_FUSED_META:
            src_token, ids_s, gam_s, xamax_s, inv = pf.sorted_meta(perm, flat, gam, x_amax, top_k, pdl=pdl)
        else:
            src_token = perm // top_k
            ids_s, gam_s = flat.index_select(0, perm), gam.index_select(0, perm)
            xamax_s = x_amax.index_select(0, src_token) if x_amax is not None else None
            inv = torch.empty_like(perm)
            inv.index_copy_(0, perm, st["arange"][:n])
        xs = pf.gather_local_rows(xq, src_token, offs[num_local - 1:],
                                  torch.empty((n, xq.shape[1]), dtype=xq.dtype, device=xq.device), pdl=pdl)
    a13 = torch._grouped_mm(xs, w13.transpose(1, 2), offs)
    if fmt == "nvfp4":
        hidden_s, hamax_s = _swiglu_fq(m90)(
            a13, ids_s, gam_s,
            (xamax_s, module.w13_amax, module.w13_outer_scale_denominator),
            start, num_local, 1, caps)
        scales = (hamax_s, module.w2_amax, module.w2_outer_scale_denominator)
    else:
        hidden_s = m90.swiglu_fake_quantize_mxfp8(a13, ids_s, gam_s, start, num_local, caps)
        scales = (None, None, None)
    d_s = torch._grouped_mm(hidden_s, w2.transpose(1, 2), offs)
    if serve and slot is not None:
        _prefetch_next(module, slot)
    return pf.sorted_source_partial(d_s, inv, flat, scales, start, num_local, top_k, out, pdl=pdl)


def _bf16_combine(group, tokens, hidden, device, fill):
    mod = _stock_module()
    op = _State.pf_combine_op
    if op == "multimem":
        return mod.all_reduce(fill(torch.empty((tokens, hidden), dtype=torch.bfloat16, device=device)), group,
                              multicast=True)
    buf = fill(mod.multicast_all_reduce_input(group, (tokens, hidden), torch.bfloat16))
    name = group.device_group.group_name
    if op == "one_shot":
        return torch.ops.symm_mem.one_shot_all_reduce(buf, "sum", name)
    torch.ops.symm_mem.two_shot_all_reduce_(buf, "sum", name)
    return buf.clone()


def _prepare_pf_combine_op(module, device):
    if PF_COMBINE_OP == "multimem":
        return
    mod = _stock_module()
    group = mod.get_parallel().moe_ep_group
    ok, why = False, f"unknown op {PF_COMBINE_OP!r}"
    try:
        if PF_COMBINE_OP in ("one_shot", "two_shot"):
            worst = 0.0
            for tokens in (BF16_COMBINE_TOKENS[0], BF16_COMBINE_TOKENS[1]):
                g = torch.Generator(device="cpu").manual_seed(900 + tokens + group.rank_in_group)
                x = (torch.randn(tokens, 2304, generator=g) * 2).to(torch.bfloat16).to(device)
                want = mod.all_reduce(x, group, multicast=True).float()
                _State.pf_combine_op = PF_COMBINE_OP
                got = _bf16_combine(group, tokens, 2304, device, lambda out: out.copy_(x)).float()
                _State.pf_combine_op = "multimem"
                torch.cuda.synchronize(device)
                worst = max(worst, (got - want).abs().max().item())
            ok, why = worst == 0.0, f"max abs diff {worst:.2e} vs stock's multicast reduce"
    except Exception as e:
        _State.pf_combine_op = "multimem"
        ok, why = False, f"self-test raised {type(e).__name__}: {str(e)[:120]}"
    agreed = _agree(module, ok)
    _State.pf_combine_op = PF_COMBINE_OP if agreed else "multimem"
    _say(f"M8 prefill combine op {_State.pf_combine_op} ({'ON' if agreed else 'OFF'}: {why}"
         f"{'' if agreed or not ok else '; a peer rank failed'})")


def _forward_pf(module, fmt, x, weights, ids, combine):
    mod = _stock_module()
    group = mod.get_parallel().moe_ep_group
    tokens = ids.shape[0]
    if _State.m15 and PF_BAND[0] <= tokens <= PF_BAND[1]:
        _State.m15.prefetch_next()
    hidden = module.output_sizes["w2"]
    if _State.combine_warm and BF16_COMBINE_TOKENS[0] <= tokens <= BF16_COMBINE_TOKENS[1]:
        combined = _bf16_combine(group, tokens, hidden, x.device,
                                 lambda out: _pf_sums(module, fmt, x, weights, ids, out, serve=True))
    else:
        sums = _pf_sums(module, fmt, x, weights, ids,
                        mod.multicast_all_reduce_input(group, (tokens, hidden), torch.float32), serve=True)
        combined = mod.multicast_all_reduce(sums, group)
    _State.served["pf"] = _State.served.get("pf", 0) + 1
    if not combine:
        return mod.RoutedOutput(combined, module._identity[:tokens], 1)
    return combined.to(x.dtype)


def _warm_combine(module):
    try:
        mod = _stock_module()
        group = mod.get_parallel().moe_ep_group
        if group.world_size != 2 or not module.multicast_combine:
            _State.combine_warm = False
            return
        if torch.cuda.is_current_stream_capturing():
            _State.combine_warm = False
            _say("M4 BF16 prefill combine OFF: first call under CUDA-graph capture")
            return
        device = module._marlin["w13"][0].device
        tokens = BF16_COMBINE_TOKENS[0]
        while tokens <= BF16_COMBINE_TOKENS[1]:
            mod.all_reduce(torch.zeros((tokens, 2304), dtype=torch.bfloat16, device=device), group, multicast=True)
            tokens *= 2
        torch.cuda.synchronize(device)
        _State.combine_warm = _agree(module, True)
        if _State.combine_warm:
            _prepare_pf_combine_op(module, device)
        _say(f"M4 BF16 prefill combine {'ON' if _State.combine_warm else 'OFF (a peer rank failed)'} for "
             f"{BF16_COMBINE_TOKENS[0]}..{BF16_COMBINE_TOKENS[1]} tokens (2 EP ranks)")
    except Exception as e:
        _State.combine_warm = False
        _say(f"M4 BF16 prefill combine OFF: {type(e).__name__}: {e}")


def _pf_takes(module, fmt, tokens, two_ranks):
    if not (_State.pf_ok.get(fmt) and tokens <= PF_BAND[1] and two_ranks):
        return False
    lo = PF_BAND[0]
    if _State.cache and _State.combine_warm and module in _State.cache:
        lo = min(lo, max(PF_CACHED_MIN_TOKENS, BF16_COMBINE_TOKENS[0]))
    return tokens >= lo


def fq_overlap_ok(module, x):
    fmt = _fmt(module)
    if (fmt != "nvfp4" or getattr(module, "native_sm120", False) or x.dtype != torch.bfloat16
            or not _State.tested.get(fmt, (False,))[0]):
        return False
    tokens = x.shape[0]
    two_ranks = module.multicast_combine and _ep_world(module) == 2
    return not _pf_takes(module, fmt, tokens, two_ranks) and _decode_kind(fmt, tokens, two_ranks) is not None


def forward_experts(module, x, weights, ids, combine=True, pre=None, meta=None, proxy=None):
    fmt = _fmt(module)
    tokens = x.shape[0]
    kind = None
    if _State.cache_learn is not None and fmt is not None and not _capturing():
        _learn_visit(module)
    if _State.m15:
        _State.m15.join(module)
    if (fmt is not None and not getattr(module, "native_sm120", False) and x.dtype == torch.bfloat16
            and ids.dim() == 2 and _State.tested.get(fmt, (False,))[0]):
        two_ranks = module.multicast_combine and _ep_world(module) == 2
        if _pf_takes(module, fmt, tokens, two_ranks):
            return _forward_pf(module, fmt, x, weights, ids, combine)
        kind = _decode_kind(fmt, tokens, two_ranks)
    if kind is None and proxy is not None:
        raise RuntimeError("ink VCUT: a claimed call this node does not serve")
    if kind is None:
        return module.forward(x, weights, ids, combine=combine)
    if proxy is not None:
        return _forward_source(proxy, fmt, x, weights, ids, combine, kind, meta=meta, pre=pre)
    proxy = epr.proxy_of(module)
    if proxy is not None and tokens <= epr.EPR_MAX_ROWS:
        n = module.num_global_experts
        cost = epr.cost_block(kind, tokens, proxy.mdec)
        if epr.EPRF_ON and ids.numel() <= epr.EPRF_MAX_IDS:
            ids2, meta = epr.route(ids, proxy.rank, cost, n, _marlin_block(proxy, fmt, kind, tokens, ids.numel()),
                                   _pdl())
            return _forward_source(proxy, fmt, x, weights, ids2, combine, kind, meta=meta, pre=pre)
        return _forward_source(proxy, fmt, x, weights, epr.plan(ids, proxy.rank, cost, n, _pdl()), combine, kind,
                               pre=pre)
    return _forward_source(module, fmt, x, weights, ids, combine, kind, meta=meta, pre=pre)


def _marlin_block(module, fmt, kind, tokens, n):
    m90 = _stock_module().marlin_sm90
    block = not isinstance(kind, str) and kind[0] == "block"
    if not block and (kind != "stock" or m90.uses_gemv(module._marlin["w13"], tokens, module.w13_weight.shape[0])):
        return None
    if _m14_serves(fmt, "w13", tokens) and _m14_serves(fmt, "w2", tokens):
        return None
    if (mdk.MDEC_BANDS and not mdk._S.off and fmt == "nvfp4" and mdk._S.verdict.get(module)
            and all(mdk._band_variant(name, tokens) is not None for name in ("w13", "w2"))):
        return None
    if block:
        return int(kind[1])
    return m90._block_size(min(tokens, n) / module.w13_weight.shape[0])


def _route(module, counts, offsets, n, tokens, dst2src, block_size=None):
    m90 = _stock_module().marlin_sm90
    if isinstance(module, epr._Proxy):
        return epr.marlin_route(m90, counts, offsets, n, tokens, dst2src, block_size=block_size)
    return mrt.route(m90.route, counts, offsets, n, tokens, dst2src, block_size=block_size)


def _decode_kind(fmt, tokens, two_ranks):
    block = _block_for(fmt, tokens)
    if block is not None:
        return ("block", block)
    if _band(GEMV_BAND, fmt, tokens):
        return "gemv"
    if BF16_COMBINE_TOKENS[0] <= tokens <= BF16_COMBINE_TOKENS[1] and _State.combine_warm and two_ranks:
        return "stock"
    if _State.dec_combine and DEC_COMBINE_TOKENS[0] <= tokens <= DEC_COMBINE_TOKENS[1]:
        return "stock"
    return None


def _ep_world(module):
    return _stock_module().get_parallel().moe_ep_group.world_size


class _M15:
    def __init__(self, seq, slot, bufs, stream):
        self.seq, self.slot, self.bufs, self.stream = seq, slot, bufs, stream
        self.pos = -1
        self.pending = None
        self.ready = None
        self.forks = self.hits = self.inline = 0

    def _advance(self, module):
        seq = self.seq
        if module is seq[0]:
            self.pos = 0
        elif 0 <= self.pos < len(seq) - 1 and seq[self.pos + 1] is module:
            self.pos += 1
        else:
            self.pos = -1

    def join(self, module):
        self._advance(module)
        self.ready = None
        if self.pending is not None:
            pos, mod, slot, done = self.pending
            self.pending = None
            torch.cuda.current_stream().wait_event(done)
            if mod is module and pos == self.pos:
                self.ready = slot

    def prefetch_next(self):
        nxt = self.pos + 1
        if self.pos < 0 or nxt >= len(self.seq) or self.slot[nxt] is None or self.pending is not None:
            return
        module = self.seq[nxt]
        fmt = _fmt(module)
        if fmt is None or not _State.pf_ok.get(fmt):
            return
        s = self.slot[nxt]
        queued = torch.cuda.Event()
        queued.record(torch.cuda.current_stream())
        self.stream.wait_event(queued)
        with torch.cuda.stream(self.stream):
            _unpack_into(module, fmt, self.bufs[s][0], self.bufs[s][1])
            done = torch.cuda.Event()
            done.record(self.stream)
        self.pending = (nxt, module, s, done)
        self.forks += 1

    def weights(self, module, fmt):
        if self.ready is not None:
            s, self.ready = self.ready, None
            self.hits += 1
            return self.bufs[s]
        s = self.slot[self.pos] if 0 <= self.pos < len(self.slot) and self.slot[self.pos] is not None else 0
        if self.pending is not None and self.pending[2] == s:
            torch.cuda.current_stream().wait_event(self.pending[3])
        _unpack_into(module, fmt, self.bufs[s][0], self.bufs[s][1])
        self.inline += 1
        return self.bufs[s]


def _build_m15(seq):
    try:
        _build_m15_inner(seq)
    except Exception as e:
        _State.m15 = False
        _say(f"M15 in-graph prefetch OFF: {type(e).__name__}: {str(e)[:120]}")


def _build_m15_inner(seq):
    _State.m15 = False
    st = _State.pf
    if not PF_GRAPH_PREFETCH:
        _say("M15 in-graph prefetch OFF: PF_GRAPH_PREFETCH False")
        return
    if not st or _capturing():
        _say("M15 in-graph prefetch OFF: no M3 buffers" if not st else "M15 in-graph prefetch OFF: under capture")
        return
    slot, k = [None] * len(seq), 0
    for i, m in enumerate(seq):
        fmt = _fmt(m)
        if m in _State.cache or fmt is None or not _State.pf_ok.get(fmt):
            continue
        sizes = getattr(m, "output_sizes", None)
        if not sizes or (st["w13"].shape[:2], st["w2"].shape[:2]) != (
                (m.w13_weight.shape[0], sizes["w13"]), (m.w13_weight.shape[0], sizes["w2"])):
            continue
        slot[i], k = k % 2, k + 1
    if k < 2:
        _say(f"M15 in-graph prefetch OFF: {k} uncached M3 visit(s) a forward")
        return
    try:
        device = st["w13"].device
        need = (st["w13"].numel() + st["w2"].numel()) * 2
        free, _ = torch.cuda.mem_get_info(device)
        if free - need < M15_RESERVE_GIB * 2 ** 30:
            _say(f"M15 in-graph prefetch OFF: {free / 2 ** 30:.1f} GiB free, second slot {need / 2 ** 30:.2f} GiB, "
                 f"reserve {M15_RESERVE_GIB} GiB")
            return
        bufs = ((st["w13"], st["w2"]), (torch.empty_like(st["w13"]), torch.empty_like(st["w2"])))
        from bv_core import gbench as _gb  # r4st: a registered side stream
        _State.m15 = _M15(list(seq), slot, bufs, _gb.side(device, "M15"))
    except Exception as e:
        _State.m15 = False
        _say(f"M15 in-graph prefetch OFF: {type(e).__name__}: {str(e)[:120]}")
        return
    _say(f"M15 in-graph prefetch ON: {k} uncached M3 visits of {len(seq)} on a two-slot schedule "
         f"(+{need / 2 ** 30:.2f} GiB)")


def _learn_visit(module):
    seq = _State.cache_learn
    if seq and module is seq[0]:
        _State.cache_learn = None
        _fill_cache(seq)
        _build_m15(seq)
        return
    seq.append(module)
    if len(seq) > 512:
        _State.cache_learn = None
        _say("M11 BF16 experts cache OFF: no repeating visit order in 512 eager visits")


def _fill_cache(seq):
    counts, order = {}, []
    for m in seq:
        if m not in counts:
            counts[m] = 0
            order.append(m)
        counts[m] += 1
    st = _State.pf
    why = ""
    cands = []
    if not PF_CACHE:
        why = "; switch PF_CACHE off"
    elif not st:
        why = "; no M3 scratch (M3 off)"
    else:
        least, most = min(counts.values()), max(counts.values())
        thresh = max(PF_CACHE_MIN_VISITS * least, (most + 1) // 2)
        cands = [m for m in order if counts[m] >= thresh and _fmt(m) is not None
                 and _State.pf_ok.get(_fmt(m)) and m.w13_weight.shape[0] == st["w13"].shape[0]]
        cands.sort(key=lambda m: -counts[m])
    device = st["w13"].device if st else order[0]._marlin["w13"][0].device
    need = (st["w13"].numel() + st["w2"].numel()) * st["w13"].element_size() if st else 0
    got = []
    for m in cands:
        try:
            free, _ = torch.cuda.mem_get_info(device)
            if free - need < PF_CACHE_RESERVE_GIB * 2 ** 30:
                why = f"; stopped at {free / 2 ** 30:.1f} GiB free (reserve {PF_CACHE_RESERVE_GIB} GiB)"
                break
            w13, w2 = torch.empty_like(st["w13"]), torch.empty_like(st["w2"])
            _unpack_into(m, _fmt(m), w13, w2)
            got.append((m, w13, w2))
        except Exception as e:
            why = f"; stopped: {type(e).__name__}: {str(e)[:100]}"
            break
    keep = {m for m, _, _ in got}
    try:
        group = _stock_module().get_parallel().moe_ep_group
        if group.world_size > 1:
            index = {m: i for i, m in enumerate(order)}
            flags = torch.zeros(len(order), dtype=torch.float32, device=device)
            for m in keep:
                flags[index[m]] = 1.0
            total = group.all_reduce(flags).cpu()
            keep = {m for m in keep if total[index[m]].item() >= group.world_size - 0.5}
    except Exception as e:
        keep, why = set(), why + f"; agreement raised {type(e).__name__}"
    torch.cuda.synchronize(device)
    _State.cache = {m: (w13, w2) for m, w13, w2 in got if m in keep}
    del got
    kept = len(_State.cache)
    visits = sum(counts[m] for m in _State.cache)
    _say(f"M11 BF16 experts cache {'ON' if kept else 'OFF'}: {kept} of {len(cands)} multi-visit layers "
         f"({kept * need / 2 ** 30:.1f} GiB), {visits} of {len(seq)} visits a forward skip the unpack; M11b band "
         f"{max(PF_CACHED_MIN_TOKENS, BF16_COMBINE_TOKENS[0])}..{PF_BAND[1]} tokens on them{why}")


def _forward_source(module, fmt, x, weights, ids, combine, kind, partial_only=False, meta=None, pre=None):
    mod = _stock_module()
    marlin_sm90, experts_sm90 = mod.marlin_sm90, mod.experts_sm90
    tokens, top_k = ids.shape
    num_local = module.w13_weight.shape[0]
    nvfp4 = fmt == "nvfp4"
    start = module.first_expert if isinstance(module, vcut.Proxy) else module.ep_rank * num_local
    flat = ids.flatten()
    n = flat.numel()
    mroute = None
    if meta is not None:
        dst2src, counts, offsets, mroute = meta
    elif n <= mod.ROUTE_MAX_IDS:
        _, dst2src, _, counts, offsets, *_ = mod.route_metadata(
            flat, weights.flatten(), start, num_local, module.num_global_experts)
    else:
        sorted_ids, permutation = torch.sort(flat.to(torch.int16), stable=True)
        counts, offsets, _, _ = mod.compute_grouped_gemm_metadata(
            sorted_ids, module.num_global_experts, block_size_m=128)
        counts = counts[start: start + num_local]
        offsets = offsets[start: start + num_local + 1]
        dst2src = permutation.to(torch.int32)
    both_m14 = _m14_serves(fmt, "w13", tokens) and _m14_serves(fmt, "w2", tokens)
    own = (mdk.serves(module, fmt, tokens, counts, offsets, dst2src)
           if kind == "stock" or (not isinstance(kind, str) and kind[0] == "block") else ())
    both_m14 = both_m14 or len(own) == 2
    if kind == "stock":
        if marlin_sm90.uses_gemv(module._marlin["w13"], tokens, num_local):
            kind = "gemv"
        elif both_m14:
            kind = ("gemm", None)
        else:
            kind = ("gemm", mroute if mroute is not None else _route(module, counts, offsets, n, tokens, dst2src))
    elif not isinstance(kind, str) and kind[0] == "block":
        kind = ("gemm", None if both_m14 else (mroute if mroute is not None else _route(
            module, counts, offsets, n, tokens, dst2src, block_size=kind[1])))
    if own and not isinstance(kind, str):
        kind = (kind[0], kind[1], own)
    caps = (module.gate_cap, module.up_cap)
    if nvfp4:
        xq, x_amax = pre.take() if pre is not None else _fake_quantize(experts_sm90)(x.contiguous())
    else:
        xq = experts_sm90.fake_quantize_mxfp8(x.contiguous())
    acc = _matmul(module, fmt, "w13", xq, top_k, counts, offsets, dst2src, tokens, kind)
    if nvfp4:
        hidden, hidden_amax = _swiglu_fq(marlin_sm90)(
            acc, flat, weights.flatten(),
            (x_amax, module.w13_amax, module.w13_outer_scale_denominator),
            start, num_local, top_k, caps)
        scales = (hidden_amax, module.w2_amax, module.w2_outer_scale_denominator)
    else:
        hidden = marlin_sm90.swiglu_fake_quantize_mxfp8(acc, flat, weights.flatten(), start, num_local, caps)
        scales = (None, None, None)
    down = _matmul(module, fmt, "w2", hidden, 1, counts, offsets, dst2src, tokens, kind)
    if partial_only:
        return marlin_sm90.source_partial(down, flat, scales, start, num_local, top_k)
    group = mod.get_parallel().moe_ep_group
    if _State.dec_combine and DEC_COMBINE_TOKENS[0] <= tokens <= DEC_COMBINE_TOKENS[1]:
        if spx.claims(tokens, down, flat, top_k):
            combined = spx.combine(module, down, flat, scales, start, num_local, _pdl())
        else:
            sp_out = torch.empty((tokens, down.shape[1]), dtype=torch.bfloat16, device=down.device)
            sp_cfg = spx.serves(down, flat, scales, top_k, sp_out, _pdl())
            sums = (spx.source_partial(down, flat, scales, start, num_local, top_k, sp_out, sp_cfg, _pdl())
                    if sp_cfg is not None else
                    marlin_sm90.source_partial(down, flat, scales, start, num_local, top_k, out=sp_out))
            combined = mod.get_parallel().attn_tp_group.all_reduce(sums)
    elif (module.multicast_combine and group.world_size == 2 and _State.combine_warm
            and BF16_COMBINE_TOKENS[0] <= tokens <= BF16_COMBINE_TOKENS[1]):
        combined = _bf16_combine(group, tokens, down.shape[1], down.device,
                                 lambda out: marlin_sm90.source_partial(down, flat, scales, start, num_local, top_k,
                                                                        out=out))
    elif module.multicast_combine:
        bf16 = tokens > mod.BF16_COMBINE_MIN_TOKENS
        out = mod.oneshot_all_reduce_input(
            group, tokens, down.shape[1], torch.bfloat16 if bf16 else torch.float32,
            tag="moe" if bf16 else "moe_f32")
        sums = marlin_sm90.source_partial(
            down, flat, scales, start, num_local, top_k,
            out=(out if out is not None
                 else mod.multicast_all_reduce_input(group, (tokens, down.shape[1]), torch.float32)))
        if out is not None:
            combined = mod.oneshot_all_reduce(sums, group, acc_f32=bf16, tag="moe" if bf16 else "moe_f32")
        else:
            combined = mod.multicast_all_reduce(sums, group)
    else:
        combined = group.all_reduce(marlin_sm90.source_partial(down, flat, scales, start, num_local, top_k))
    tag = kind if isinstance(kind, str) else kind[0]
    _State.served[tag] = _State.served.get(tag, 0) + 1
    if not combine:
        return mod.RoutedOutput(combined, module._identity[:tokens], 1)
    return combined.to(x.dtype)


def _model_module():
    from sglang.srt.models import inkling2
    return inkling2


def _loop_module():
    from sglang.srt.models.inkling_common import inkling2_loop
    return inkling2_loop


def _agree_on(device, ok):
    group = _stock_module().get_parallel().moe_ep_group
    if group.world_size == 1:
        return ok
    flag = torch.ones(1, dtype=torch.float32, device=device) * (1.0 if ok else 0.0)
    total = group.all_reduce(flag)
    return bool(total.item() >= group.world_size - 0.5)


def prepare_layer(layer):
    if type(layer).__name__ != "Inkling2DecoderLayer":
        raise TypeError(f"bv_moev C1 serves Inkling2DecoderLayer, got {type(layer).__name__}")
    prepare_experts(layer.mlp.experts)
    if _State.c1 is None:
        _prepare_c1(layer)
    if _State.a1 is None:
        _prepare_a1(layer)
    if _State.a2 is None:
        _prepare_a2(layer)
    if lattn._State.ok is None:
        lattn.ensure(layer.mlp.gate.weight.device, pdl=_pdl())
    return layer


def _prepare_a2(layer):
    _State.a2 = False
    device = layer.mlp.gate.weight.device
    if _capturing():
        _say("A2 extend attention all-reduce OFF: first call under CUDA-graph capture")
        return
    ok, why = False, "switch A2_ATTN_AR off"
    if A2_ATTN_AR and _State.pf_combine_op == "multimem":
        ok, why = False, "follows M8, whose op is multimem (stock)"
    elif A2_ATTN_AR:
        try:
            mod = _stock_module()
            group = mod.get_parallel().attn_tp_group
            if group.world_size != 2:
                raise ValueError(f"attention group world {group.world_size}")
            worst = 0.0
            for tokens in (BF16_COMBINE_TOKENS[0], BF16_COMBINE_TOKENS[1]):
                g = torch.Generator(device="cpu").manual_seed(700 + tokens + group.rank_in_group)
                x = (torch.randn(tokens, layer.attn.hidden_size, generator=g) * 2).to(torch.bfloat16).to(device)
                want = mod.all_reduce(x, group, multicast=True).float()
                buf = mod.multicast_all_reduce_input(group, (tokens, layer.attn.hidden_size), torch.bfloat16)
                buf.copy_(x)
                got = _symm_reduce(group, buf).float()
                torch.cuda.synchronize(device)
                worst = max(worst, (got - want).abs().max().item())
            ok, why = worst == 0.0, f"{_State.pf_combine_op} on the attention group, max abs diff {worst:.2e} vs stock"
        except Exception as e:
            ok, why = False, f"self-test raised {type(e).__name__}: {str(e)[:160]}"
    ok = _agree_on(device, ok)
    _State.a2 = ok
    _say(f"A2 extend attention all-reduce {'ON' if ok else 'OFF'}: {why}")


def _prepare_a1(layer):
    _State.a1 = False
    ok, why = False, "switch A1_MIN_TOKENS = 0"
    device = layer.mlp.gate.weight.device
    if _capturing():
        _say("A1 per-source qkvr projection OFF: first call under CUDA-graph capture")
        return
    if A1_MIN_TOKENS:
        try:
            attn_mod = layer.attn
            weight = attn_mod.qkvr.weight
            if attn_mod.qkvr.bias is not None or weight.dtype != torch.bfloat16:
                raise ValueError(f"qkvr bias {attn_mod.qkvr.bias is not None}, dtype {weight.dtype}")
            gen = torch.Generator(device=device).manual_seed(20261125)
            src = torch.randn((3, A1_MIN_TOKENS, weight.shape[1]), generator=gen, device=device).bfloat16()
            sources = _model_module().AttentionSources(src[0], src[1], src[2])
            got = _a1_project(attn_mod, sources)
            full = torch.nn.functional.linear(src.reshape(-1, weight.shape[1]), weight).chunk(3)
            sizes = attn_mod.split_sizes
            parts = full[0].split(sizes, dim=-1)
            want = (parts[0], full[1].split(sizes, dim=-1)[1], full[2].split(sizes, dim=-1)[2],
                    parts[3], parts[4], parts[5])
            worst = max(((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12)).item()
                        for a, b in zip(got, want))
            ok = worst <= SELF_TEST_TOL and all(a.stride() == b.stride() for a, b in zip(got, want))
            why = (f"per-source qkvr GEMMs on extend batches >= {A1_MIN_TOKENS} tokens with 3 distinct sources; "
                   f"self-test vs stacked GEMM rel err {worst:.1e}, stock strides kept")
        except Exception as e:
            ok, why = False, f"self-test raised {type(e).__name__}: {str(e)[:160]}"
    ok = _agree_on(device, ok)
    _State.a1 = ok
    _say(f"A1 per-source qkvr projection {'ON' if ok else 'OFF'}: {why}")


def _prepare_c1(layer):
    _State.c1 = False
    ok, why = False, "switch C1_CONTROLLER off"
    device = layer.mlp.gate.weight.device
    if _capturing():
        _say("C1 loop controller OFF: first call under CUDA-graph capture")
        return
    if C1_CONTROLLER:
        try:
            from sglang.kernels.jit.utils import is_arch_support_pdl
            _State.c1_pdl = bool(is_arch_support_pdl())
            ok, why = _self_test_c1(layer)
        except Exception as e:
            ok, why = False, f"self-test raised {type(e).__name__}: {str(e)[:160]}"
    ok = _agree_on(device, ok)
    _State.c1 = ok
    _say(f"C1 loop controller {'ON' if ok else 'OFF'}: {why}")


def _self_test_c1(layer):
    weights = layer.controller_weights
    if weights is None:
        return False, "the layer has no stacked controller weights"
    down = weights[0]
    width, rank = down.shape[2] // 2, down.shape[1]
    if not c1k.supported(width, rank):
        return False, f"width {width} / rank {rank} not supported"
    loop = _loop_module()
    rows_of = loop._SIDE_ROWS
    device = down.device
    gen = torch.Generator(device=device).manual_seed(20261124)
    worst = 0.0
    exact = True
    for tokens in C1_WARM_TOKENS:
        for side, shared in (("attn", True), ("attn", False), ("mlp", False)):
            rows = rows_of[side]
            num = rows.stop - rows.start
            d = torch.randn((1 if shared else num, tokens, width), generator=gen, device=device) * 2.0
            dests = (d[0],) * num if shared else tuple(d.unbind(0))
            msgs = tuple((torch.randn((num, tokens, width), generator=gen, device=device) * 0.5).unbind(0))
            w = tuple(x[rows] for x in weights)
            want = loop.message_controllers(dests, msgs, *w)
            got = c1k.controllers(dests, msgs, *w, pdl=_State.c1_pdl)
            if not bool(torch.isfinite(got).all()):
                return False, f"non-finite output at {tokens} tokens ({side})"
            err = ((got - want).norm(dim=-1) / want.norm(dim=-1).clamp_min(1e-12)).max().item()
            worst = max(worst, err)
            exact = exact and torch.equal(got, want)
    if C1_SELF_TEST_TOL == 0 and not exact:
        return False, f"self-test not bit-identical to stock (worst row rel err {worst:.2e})"
    if worst > C1_SELF_TEST_TOL:
        return False, f"self-test row rel err {worst:.2e} > {C1_SELF_TEST_TOL:g}"
    return True, (f"2-kernel controllers (pdl {_State.c1_pdl}); self-test vs stock worst row rel err {worst:.2e} "
                  f"at {len(C1_WARM_TOKENS)} sizes 1-{max(C1_WARM_TOKENS)} tokens, 3 shared / 3 / 1 controllers")


def _c1_mix(layer, bank, destinations, side):
    index = layer.layer_id - layer.config.loop_core_layers.start
    if not _State.c1 or destinations[0].shape[0] < C1_MIN_TOKENS:
        return bank.mix(index, destinations, layer.controller_weights, side)
    from sglang.kernels.ops.attention.inkling2_attn_res import attn_res
    rows = _loop_module()._SIDE_ROWS[side]
    messages = attn_res(bank.blocks, None, bank.scaled_queries[index, rows], normalize_values=True)
    return c1k.controllers(tuple(d.float() for d in destinations), messages,
                           *(w[rows] for w in layer.controller_weights), pdl=_State.c1_pdl)


def _c1_attention_input(layer, streams, bank):
    model = _model_module()
    mixed = _c1_mix(layer, bank, streams * 3 if layer.is_local else streams, "attn")
    if layer.is_local:
        return model.AttentionSources(*layer.attn_norm(mixed).unbind(0))
    streams = mixed.unbind(0)
    norms = (layer.q_input_norm, layer.k_input_norm, layer.v_input_norm)
    stacked = streams[0].new_empty((3, *streams[0].shape), dtype=norms[0].output_dtype or streams[0].dtype)
    return model.AttentionSources(*(norm(stream, out=out) for norm, stream, out in zip(norms, streams, stacked)))


def _moe_forward(moe, x, combine=True):
    if x.shape[0] == 0:
        return x
    weights, ids = moe.gate(x)
    mod = _stock_module()
    par = mod.get_parallel()
    if not combine and par.moe_tp_size == 1:
        return forward_experts(moe.experts, x, weights, ids, combine=False)
    out = forward_experts(moe.experts, x, weights, ids)
    if par.moe_tp_size > 1:
        out = mod.all_reduce(out, par.moe_tp_group)
    return out


def forward_layer(layer, state, positions, forward_batch, *, pass_idx=0, messages=None):
    conv_layer_id = layer.config.conv_layer_id(layer.layer_id, pass_idx)
    with layer.attn_sconv.state_layer_override(conv_layer_id), layer.mlp_sconv.state_layer_override(conv_layer_id):
        _layer_body(layer, state, positions, forward_batch, pass_idx, messages)


def _layer_body(layer, state, positions, forward_batch, pass_idx, messages):
    model = _model_module()
    mode = forward_batch.forward_mode
    streams = state.attention_input(layer.layer_id)
    if messages is not None and _State.c1:
        attn_input = _c1_attention_input(layer, streams, messages)
    else:
        attn_input = layer._attention_input(streams, messages)
    attention = _attention(layer, attn_input, positions, forward_batch, pass_idx)
    attention = layer.attn_sconv(attention, positions, forward_batch)
    mlp_input = state.mlp_input(layer.layer_id, attention)
    if messages is not None:
        mlp_input = _c1_mix(layer, messages, (mlp_input,), "mlp")[0]
    mlp_input = layer.mlp_norm(mlp_input)
    routed = mode.is_decode() or (
        mode.is_target_verify() and attention.shape[0] <= model.VERIFY_ROUTED_EPILOGUE_MAX_TOKENS)
    mlp = _moe_forward(layer.mlp, mlp_input, combine=not routed)
    if isinstance(mlp, torch.Tensor) and (mode.is_decode() or mode.is_target_verify()):
        mlp = model.RoutedOutput(mlp, None, 0)
    if isinstance(mlp, model.RoutedOutput):
        state.finalize_layer_with(
            layer.layer_id,
            lambda partial: layer.mlp_sconv.routed_decode_epilogue(mlp, attention, partial, forward_batch))
        return
    mlp = layer.mlp_sconv(mlp, positions, forward_batch)
    state.finalize_layer(layer.layer_id, attention, mlp)


def _attn_module():
    from sglang.srt.models.inkling_common import inkling2_attn
    return inkling2_attn


def _a1_applies(attn_mod, sources):
    if not (A1_MIN_TOKENS and _State.a1):
        return False
    if len({id(sources.q), id(sources.k), id(sources.v)}) != 3 or sources.q.shape[0] < A1_MIN_TOKENS:
        return False
    qkvr = attn_mod.qkvr
    weight = getattr(qkvr, "weight", None)
    if weight is None or qkvr.bias is not None or weight.dtype != torch.bfloat16 or weight.dim() != 2:
        return False
    return all(x.dtype == torch.bfloat16 and x.dim() == 2 and x.is_contiguous() for x in sources)


def _a2_applies(attn_mod, tokens):
    return (_State.a2 is True and not attn_mod.group_all_reduce
            and BF16_COMBINE_TOKENS[0] <= tokens <= BF16_COMBINE_TOKENS[1])


def _a1_project(attn_mod, sources):
    weight = attn_mod.qkvr.weight
    sizes = attn_mod.split_sizes
    k0 = sizes[0]
    v0 = k0 + sizes[1]
    rest = v0 + sizes[2]
    tokens = sources.q.shape[0]
    buf = torch.empty((3, tokens, weight.shape[0]), dtype=weight.dtype, device=weight.device)
    torch.mm(sources.q, weight[:k0].t(), out=buf[0][:, :k0])
    torch.mm(sources.q, weight[rest:].t(), out=buf[0][:, rest:])
    torch.mm(sources.k, weight[k0:v0].t(), out=buf[1][:, k0:v0])
    torch.mm(sources.v, weight[v0:rest].t(), out=buf[2][:, v0:rest])
    q, _, _, r, gate, sinks = buf[0].split(sizes, dim=-1)[:6]
    return q, buf[1].split(sizes, dim=-1)[1], buf[2].split(sizes, dim=-1)[2], r, gate, sinks


def _symm_reduce(group, buf):
    name = group.device_group.group_name
    if _State.pf_combine_op == "one_shot":
        return torch.ops.symm_mem.one_shot_all_reduce(buf, "sum", name)
    torch.ops.symm_mem.two_shot_all_reduce_(buf, "sum", name)
    return buf.clone()


def _extend_attention(attn_mod, sources, positions, forward_batch, pass_idx, a1, a2, s1=False):
    am = _attn_module()
    index = attn_mod.pass_attn_index[pass_idx]
    attn = attn_mod.attn[index] if isinstance(attn_mod.attn, torch.nn.ModuleList) else attn_mod.attn
    conv_layer_id = attn_mod.conv_layer_ids[pass_idx]
    with attn_mod.k_sconv.state_layer_override(conv_layer_id), attn_mod.v_sconv.state_layer_override(conv_layer_id):
        if am.serving_attention_backend(forward_batch) != "fa4":
            raise RuntimeError("Inkling2 requires FA4 attention")
        q, k, v, r, gate, sinks = _a1_project(attn_mod, sources) if a1 else attn_mod._project_sources(sources)
        tokens = q.shape[0]
        q, k, v, r = attn_mod._prologue(q, k, v, r, sources, positions, forward_batch)
        output_dtype = q.dtype
        output, lse = _sb1_attend(attn_mod, attn, q, k, v, r, forward_batch) if s1 else (None, None)
        if output is None:
            rel_bias = attn_mod.rel_logits_proj(r)
            output, lse = attn(q, k, v, forward_batch, return_lse=True, rel_bias=rel_bias)
        output = am.gate_sink(output.reshape(tokens, -1), gate, lse, sinks, output_dtype=output_dtype,
                              head_groups=None)
        parallel = am.get_parallel()
        multicast = parallel.moe_ep_size > 1
        if attn_mod.group_all_reduce:
            output, _ = attn_mod.wo_ud(output)
            return parallel.attn_tp_group.all_reduce(output)
        if a2:
            group = parallel.attn_tp_group
            buf = _stock_module().multicast_all_reduce_input(group, (tokens, attn_mod.hidden_size), output.dtype)
            attn_mod.wo_ud(output, output_tensor=buf)
            return _symm_reduce(group, buf)
        buffer = (am.oneshot_all_reduce_input(parallel.attn_tp_group, tokens, attn_mod.hidden_size, output.dtype)
                  if multicast else None)
        if buffer is not None:
            attn_mod.wo_ud(output, output_tensor=buffer)
            return am.oneshot_all_reduce(buffer, parallel.attn_tp_group)
        output, _ = attn_mod.wo_ud(output)
        return am.all_reduce(output, parallel.attn_tp_group, multicast=multicast)


def _sb1_applies(attn_mod):
    if not SB1_ON or _State.sb1 is False:
        return False
    rp = getattr(attn_mod, "rel_logits_proj", None)
    proj = getattr(rp, "proj", None)
    return (proj is not None and proj.dim() == 2 and proj.shape[0] == 16 and proj.shape[1] % 128 == 0
            and proj.dtype == torch.bfloat16 and type(rp).forward is _rel_proj_forward())


def _rel_proj_forward():
    from sglang.srt.models.inkling_common import attn as inkling_attn
    return inkling_attn.RelLogitsProj.forward


def _sb1_meta(attn, forward_batch):
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from bv_core.nodes import _full_backend
    fa = _full_backend(get_attn_backend())
    meta = getattr(fa, "forward_metadata", None)
    cu = getattr(meta, "cu_seqlens_q", None)
    seqk = getattr(meta, "cache_seqlens_int32", None)
    if cu is None or seqk is None or getattr(meta, "swa_spec_metadata", None) is not None:
        return None
    if getattr(meta, "image_token_ranges", None) is not None or getattr(forward_batch, "dcp_kv_mask", None) is not None:
        return None
    if cu.dtype != torch.int32 or seqk.dtype != torch.int32 or cu.shape[0] != seqk.shape[0] + 1:
        return None
    return cu, seqk


def _sb1_attend(attn_mod, attn, q, k, v, r, forward_batch):
    meta = _sb1_meta(attn, forward_batch)
    if meta is None or r.dim() != 3 or r.shape[2] != 16 or r.stride(2) != 1 or r.dtype != torch.bfloat16:
        return None, None
    window = getattr(attn, "sliding_window_size", -1)
    local = window is not None and window > -1
    if SB1_LOCAL_ONLY and not local:
        return None, None
    proj = attn_mod.rel_logits_proj.proj
    if local and window + 1 != proj.shape[1]:
        return None, None
    capturing = _capturing()
    if _State.sb1 is None and capturing:
        return None, None
    sheared = sb1.proj_sheared(r, proj, meta[0], meta[1], local)
    out, lse = attn(q, k, v, forward_batch, return_lse=True, rel_bias=sheared, rel_bias_presheared=True)
    if _State.sb1 is None:
        rel_bias = attn_mod.rel_logits_proj(r)
        ref_out, ref_lse = attn(q, k, v, forward_batch, return_lse=True, rel_bias=rel_bias)
        if not (torch.equal(out, ref_out) and torch.equal(lse, ref_lse)):
            _State.sb1 = False
            _say(f"SB1 OFF: eager dual-run differs from stock (layer {attn_mod.layer_id}, "
                 f"{'local' if local else 'global'}, {q.shape[0]} tokens)")
            return ref_out, ref_lse
        _State.sb1_checks += 1
        if _State.sb1_checks >= SB1_EAGER_CHECKS:
            _State.sb1 = True
            _say(f"SB1 presheared prefill rel bias ON: {SB1_EAGER_CHECKS} eager extend calls bitwise equal to stock")
    return out, lse


def _attention(layer, attn_input, positions, forward_batch, pass_idx):
    mode = forward_batch.forward_mode
    if lattn._State.ok and mode.is_target_verify() and getattr(layer.attn, "is_local", False):
        return lattn.attention_forward(layer.attn, attn_input, positions, forward_batch, pass_idx)
    if (_State.a1 or _State.a2 or SB1_ON) and not (mode.is_decode() or mode.is_target_verify()):
        sources = (_model_module().AttentionSources(attn_input, attn_input, attn_input)
                   if isinstance(attn_input, torch.Tensor) else attn_input)
        a1 = _a1_applies(layer.attn, sources)
        a2 = _a2_applies(layer.attn, sources.q.shape[0])
        s1 = _sb1_applies(layer.attn)
        if (a1 or a2 or s1) and _attn_module().get_model().kv_cache_dtype != "mxfp8":
            key = "a1" if a1 else "a2" if a2 else "sb1"
            _State.served[key] = _State.served.get(key, 0) + 1
            return _extend_attention(layer.attn, sources, positions, forward_batch, pass_idx, a1, a2, s1)
    return layer.attn(attn_input, positions, forward_batch, pass_idx=pass_idx)


def _swiglu_fq(m90):
    return _swq_tuned if (_State.m9 or fnv._S.choice) else m90.swiglu_fake_quantize


def _swq_tuned(acc, ids, gammas, scales, start, num_local, top_k, caps):
    rows = acc.shape[0]
    fw = fnv.warps("swq", acc, top_k=top_k, pdl=_pdl(), gammas=gammas, ids=ids, caps=caps)
    if fw is not None:
        return fnv.swiglu_fake_quantize(acc, ids, gammas, scales, start, num_local, top_k, caps, num_warps=fw,
                                        pdl=_pdl())
    if not _State.m9:
        return _stock_module().marlin_sm90.swiglu_fake_quantize(acc, ids, gammas, scales, start, num_local, top_k,
                                                                caps)
    warps = next(w for top, w in SWQ_WARPS if rows <= top)
    return swq.swiglu_fake_quantize(acc, ids, gammas, scales, start, num_local, top_k, caps, num_warps=warps,
                                    pdl=_pdl())


def _prepare_m9(module):
    _State.m9 = False
    ok, why = False, "switch SWQ_FUSED off"
    device = module._marlin["w13"][0].device
    if _capturing():
        _say("M9 one-pass SwiGLU fake quantization OFF: first call under CUDA-graph capture")
        return
    if SWQ_FUSED:
        try:
            m90 = _stock_module().marlin_sm90
            num_local = module.w13_weight.shape[0]
            start = module.ep_rank * num_local
            width = None
            gen = torch.Generator(device=device).manual_seed(20261126)
            checked = 0
            for rows, top_k, dtype in M9_TEST_SHAPES:
                width = module.output_sizes["w13"] if width is None else width
                acc = (torch.randn((rows, width), generator=gen, device=device) * 3).to(dtype)
                ids = torch.randint(0, module.num_global_experts, (rows,), generator=gen, device=device,
                                    dtype=torch.int32)
                gam = torch.rand(rows, generator=gen, device=device)
                x_amax = torch.rand(rows // top_k + 1, generator=gen, device=device) * 5 + 0.5
                scales = (x_amax, module.w13_amax, module.w13_outer_scale_denominator)
                caps = (module.gate_cap, module.up_cap)
                if not swq.supported(width // 2):
                    raise ValueError(f"width {width // 2} not supported")
                want_y, want_a = m90.swiglu_fake_quantize(acc, ids, gam, scales, start, num_local, top_k, caps)
                got_y, got_a = swq.swiglu_fake_quantize(acc, ids, gam, scales, start, num_local, top_k, caps,
                                                        pdl=_pdl())
                local = ((ids - start) >= 0) & ((ids - start) < num_local)
                if not (torch.equal(got_y[local].view(torch.int16), want_y[local].view(torch.int16))
                        and torch.equal(got_a[local].view(torch.int32), want_a[local].view(torch.int32))):
                    raise ValueError(f"differs from stock at {rows} rows, top_k {top_k}, {dtype}")
                checked += int(local.sum())
            ok, why = True, f"bit-equal to stock on {checked} routed rows ({len(M9_TEST_SHAPES)} shapes, both stock kernels)"
        except Exception as e:
            ok, why = False, f"self-test: {type(e).__name__}: {str(e)[:160]}"
    ok = _agree(module, ok)
    _State.m9 = ok
    _say(f"M9 one-pass SwiGLU fake quantization {'ON' if ok else 'OFF'}: {why}")


def _prepare_m14(module):
    _State.m14 = False
    if not M14_BANDS:
        _say("M14 own NVFP4 expert GEMM OFF: M14_BANDS empty")
        return
    if _capturing():
        _say("M14 own NVFP4 expert GEMM OFF: first call under CUDA-graph capture")
        return
    ok, why = False, ""
    try:
        mod = _stock_module()
        m90, x90 = mod.marlin_sm90, mod.experts_sm90
        device = module._marlin["w13"][0].device
        num_local = module.w13_weight.shape[0]
        start = module.ep_rank * num_local
        if not (m14.supported(module._marlin["w13"], module.output_sizes["w13"], module.output_sizes["w2"])
                and m14.supported(module._marlin["w2"], module.output_sizes["w2"], module.output_sizes["w13"] // 2)):
            raise ValueError("shape not supported")
        g = torch.Generator(device="cpu").manual_seed(1414)
        rows_checked = 0
        for tokens in M14_TEST_TOKENS:
            ids = torch.rand(tokens, module.num_global_experts, generator=g).topk(8, dim=1).indices.to(torch.int32)
            flat = ids.flatten().to(device)
            sorted_ids, perm = torch.sort(flat.to(torch.int16), stable=True)
            counts, offsets, _, _ = mod.compute_grouped_gemm_metadata(sorted_ids, module.num_global_experts,
                                                                      block_size_m=128)
            counts, offsets = counts[start: start + num_local], offsets[start: start + num_local + 1]
            dst2src = perm.to(torch.int32)
            local = ((flat >= start) & (flat < start + num_local))
            routing = m90.route(counts, offsets, flat.numel(), tokens, dst2src)
            for name, rows_in, top_k in (("w13", tokens, 8), ("w2", tokens * 8, 1)):
                width = module.output_sizes["w2"] if name == "w13" else module.output_sizes["w13"] // 2
                x = (torch.randn(rows_in, width, generator=g) * 2).to(torch.bfloat16).to(device)
                xq, _ = x90.fake_quantize(x.contiguous())
                n = module.output_sizes[name]
                want = m90.gemm(xq, module._marlin[name], n, routing, top_k)
                got = m14.gemm(xq, module._marlin[name], n, dst2src, offsets, top_k, pdl=_pdl())
                torch.cuda.synchronize(device)
                if not torch.equal(got[local], want[local]):
                    d = (got[local].float() - want[local].float()).abs().max().item()
                    raise ValueError(f"{name} at {tokens} tokens differs (max abs {d:.3e})")
                rows_checked += int(local.sum())
        ok, why = True, f"bitwise equal to Marlin on {rows_checked} routed rows (w13 + w2, {M14_TEST_TOKENS} tokens)"
    except Exception as e:
        ok, why = False, f"self-test: {type(e).__name__}: {str(e)[:160]}"
    _State.m14 = ok
    _say(f"M14 own NVFP4 expert GEMM {'ON' if ok else 'OFF'} for {M14_BANDS}: {why}")


def _fake_quantize(x90):
    return _fq_tuned if (_State.m10 or fnv._S.choice) else x90.fake_quantize


def _fq_tuned(x):
    fw = fnv.warps("fq", x, pdl=_pdl())
    if fw is not None:
        return fnv.fake_quantize(x, num_warps=fw, pdl=_pdl())
    if not _State.m10 or x.shape[0] < FQ_MIN_ROWS:
        return _stock_module().experts_sm90.fake_quantize(x)
    return swq.fake_quantize(x, num_warps=FQ_WARPS, pdl=_pdl())


def _prepare_m10(module):
    _State.m10 = False
    ok, why = False, "switch FQ_FUSED off"
    device = module._marlin["w13"][0].device
    if _capturing():
        _say("M10 one-pass input fake quantization OFF: first call under CUDA-graph capture")
        return
    if FQ_FUSED:
        try:
            x90 = _stock_module().experts_sm90
            width = module.output_sizes["w2"]
            if not swq.supported(width):
                raise ValueError(f"width {width} not supported")
            gen = torch.Generator(device=device).manual_seed(20261127)
            for rows in M10_TEST_ROWS:
                x = (torch.randn((rows, width), generator=gen, device=device) * 4).bfloat16()
                want_y, want_a = x90.fake_quantize(x)
                got_y, got_a = swq.fake_quantize(x, pdl=_pdl())
                if not (torch.equal(got_y.view(torch.int16), want_y.view(torch.int16))
                        and torch.equal(got_a.view(torch.int32), want_a.view(torch.int32))):
                    raise ValueError(f"differs from stock at {rows} rows")
            ok, why = True, f"bit-equal to stock at {M10_TEST_ROWS} rows x {width}"
        except Exception as e:
            ok, why = False, f"self-test: {type(e).__name__}: {str(e)[:160]}"
    ok = _agree(module, ok)
    _State.m10 = ok
    _say(f"M10 one-pass input fake quantization {'ON' if ok else 'OFF'}: {why}")
