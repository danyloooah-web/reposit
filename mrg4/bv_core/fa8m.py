"""FA8M (w11_c, 2026-12-08): LOSSY, declared; FA8G's precision class. Replaces FA8G (r4sub1l's FP8 far-attention
module and kernel) for the split global attention of the cold prefill (bv_base/fa4_split.split_kvcache):
  far call  - FA8G's FP8 e4m3 kernel with a softmax that has no running max (MXF): tile 0 sets the reference from its
              exact row max, every later tile is exponentiated against it; a tile whose packed P codes reach e4m3's
              top code (P >= 432) moves the reference by an exact power of two (P, O and the sums scaled by 2^-k); a P
              too large for that has its tile recomputed and taken the exact way. Tile order: the oldest tile, then
              from the newest far keys down.
  near call - the same split's near call (RIK near's job: causal, relative bias of distances 0..1023 made in the
              kernel) on FA8G's e4m3 Q and on K / V^T converted by the same prep, extended to the deepest block's
              near keys. Bias tiles: R (rows x 16) times RIK's projection table in bf16 on the tensor cores, rounded
              to bf16 (the values the presheared path stores), added in fp32.
Nothing is decided on the host at serve time. fa4_split calls begin() before its side stream forks: a one-thread plan
kernel decides on the device whether the far call is FA8M's (FA8G's rule: one request, its query blocks in order, the
deepest block between MIN_KEYS and CAP_KEYS far keys) and whether the near call is too (the far is, and every block
of the request starts on a 128-key tile); FA4's far call and RIK's near call then get no query rows, else they serve
as today, bit for bit. The near kernel runs on the near call's stream after that stream waited for the far call's
stream (the operands it reads). Buffers: three persistent ones a rank (Q e4m3 50 MiB, K and V^T e4m3 69 MiB each),
made by settle() after the decode far-KV shadow sized its arena. Every index the kernels take from engine tensors is
clamped on the device.
Checks (every rank, group-agreed; any failure leaves today's path for that call kind): prepare() (first global layer):
the far kernel against FA4 on served cases, among them one whose row maxima are met late (the reference moves) and
one with a logit far above the first tile's (the recompute path), row error mean <= TOL_MEAN, max <= TOL_MAX, LSE <=
TOL_LSE; graph replays bit-equal to the eager run; a two-request call bit-equal to today's far call. prepare_near()
(after RIK's near check): the near kernel against RIK near on served cases (same tolerances; graph replays bit-equal)
and RIK near bit-equal where the plan declines (two requests; a block start off the key tiles). No stream or thread of
its own (checks on gbench.stream); a fixed rule, nothing decided on a timing."""
from __future__ import annotations
import math
import os
import types
import torch
from sglang.kernels.jit.utils import load_jit
from bv_core import gbench, levlog

FA8M_ON = True
NEAR_ON = True
MIN_KEYS, CAP_KEYS = 16384, 131072          # device-side: far keys of the deepest block (FA8G's rule)
NEAR_PAD = 10240                             # the near keys past the deepest far key: 1,280..1,407 + one 8,192-row block
FPAD = CAP_KEYS + NEAR_PAD                   # keys of the K / V^T buffers
MAX_ROWS, DEV_MIN_ROWS = 32768, 8193        # rows of a served call (static) / of the one request (device-side)
HEADS, KV_HEADS, D, PAGE = 12, 4, 128, 128
DREL, TAB_ROWS = 16, 1792                   # RIK's rel-logit width and projection table rows
ST, SET, ORDER = 3, 7, 1                    # K / V stages; P <= 2^SET at the reference (emulation: SET 5-8 same error, slow tiles 7 < 8); far tile order
TOL_MEAN, TOL_MAX, TOL_LSE = 0.06, 0.12, 0.05
REPEATS = 3
_CUH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fa8m.cuh")


class _S:
    mod = None
    passed = None        # far checks passed on every rank (prepare)
    near_passed = None   # near checks passed on every rank (prepare_near)
    ok = None            # far serving: passed and the buffers made on every rank (settle)
    near_ok = None       # near serving
    dev = None
    why = ""
    near_why = ""
    served = 0
    near_served = 0
    eager = [0, 0]
    near_eager = [0, 0]
    noted = None
    cur = None           # the split in flight (begin .. end)
    buf = {}
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_fa8m] {msg}", flush=True)


def _load():
    try:
        _S.mod = load_jit("bv_fa8m", f"{ST}x{SET}x{ORDER}", cuda_files=[_CUH],
                          cuda_wrappers=[("run", f"bv_fa8m::run<{ST}, {SET}, {ORDER}>"), ("run_near", f"bv_fa8m::run_near<{ST}, {SET}>"),
                                         ("prep", "bv_fa8m::prep"), ("qprep", "bv_fa8m::qprep"), ("plan", "bv_fa8m::plan")])
    except Exception as exc:
        _S.mod = exc


def prebuild():
    """The kernel build, on the caller's own thread (k2nodes' _prebuild_all, FA8G's place)."""
    if FA8M_ON and _S.mod is None and torch.cuda.is_available():
        _load()


def _module():
    if _S.mod is None:
        _load()
    if isinstance(_S.mod, Exception):
        raise _S.mod
    return _S.mod


def _buffers(device, make=False):
    b = _S.buf.get(device)
    if b is None and make:
        b = _S.buf[device] = types.SimpleNamespace(
            q8=torch.zeros((MAX_ROWS, HEADS, D), dtype=torch.uint8, device=device),
            k8=torch.zeros(KV_HEADS * FPAD * D, dtype=torch.uint8, device=device),
            vt8=torch.zeros(KV_HEADS * D * FPAD, dtype=torch.uint8, device=device),
            amax=torch.zeros(24, dtype=torch.int32, device=device),
            ds=torch.zeros(20, dtype=torch.float32, device=device),   # Q descales 0..11, K 12..15, V 16..19
            plan=torch.zeros(16, dtype=torch.int32, device=device),   # [0..5] the plan, [6..9] event counters
            cu4=torch.zeros(1024, dtype=torch.int32, device=device),
            cu4n=torch.zeros(1024, dtype=torch.int32, device=device))
    return b


def note(kw):
    """prefill_split, before it blocks a split kvcache call: the call's own query tensor and request rows."""
    q, cu = kw.get("q"), kw.get("cu_seqlens_q")
    ok = isinstance(q, torch.Tensor) and isinstance(cu, torch.Tensor) and cu.dtype == torch.int32 and cu.dim() == 1 and cu.is_contiguous() and cu.shape[0] >= 2
    _S.noted = (q.data_ptr(), q.shape[0], cu) if ok else None


def fits(kw, cu0):
    """FA8G's host-side shape rule of a far call."""
    q, kc, vc, table, lens, cu = (kw.get(n) for n in ("q", "k_cache", "v_cache", "page_table", "cache_seqlens", "cu_seqlens_q"))
    out = kw.get("out")
    if not all(isinstance(t, torch.Tensor) for t in (q, kc, vc, table, lens, cu, out)):
        return False
    return (q.dim() == 3 and tuple(q.shape[1:]) == (HEADS, D) and q.dtype == torch.bfloat16 and q.is_contiguous() and q.shape[0] <= MAX_ROWS
            and kc.dim() == 4 and tuple(kc.shape[1:]) == (PAGE, KV_HEADS, D) and kc.dtype == vc.dtype == torch.bfloat16 and kc.shape[0] >= 1
            and kc.shape == vc.shape and kc.stride() == vc.stride() and kc.stride(3) == 1 and kc.stride(2) % 8 == 0 and kc.stride(1) % 8 == 0
            and table.dtype == lens.dtype == cu.dtype == torch.int32 and table.dim() == 2 and table.stride(1) == 1 and table.shape[1] >= 1
            and lens.dim() == 1 and lens.is_contiguous() and cu.dim() == 1 and cu.is_contiguous() and lens.shape[0] == table.shape[0] and cu.shape[0] == lens.shape[0] + 1
            and lens.shape[0] > cu0.shape[0] - 1 and lens.shape[0] + 1 <= 1024      # query blocks: the split blocked this call
            and kw.get("causal") is False and tuple(kw.get("window_size") or (-1, -1)) == (-1, -1) and kw.get("rel_bias") is None
            and kw.get("score_mod") is None and kw.get("mask_mod") is None and not kw.get("softcap") and kw.get("sinks") is None
            and kw.get("k") is None and kw.get("v") is None and kw.get("qv") is None and kw.get("q_descale") is None
            and kw.get("num_splits") == 1 and kw.get("pack_gqa") is False
            and out.dtype == torch.float32 and tuple(out.shape) == tuple(q.shape) and out.is_contiguous()
            and kw.get("return_softmax_lse") is True and isinstance(kw.get("max_seqlen_q"), int) and 0 < kw["max_seqlen_q"] < q.shape[0])


def near_fits(kw, far_kw, r, tab):
    """the near call of the split whose far call is far_kw, with RIK's operands r (rel-logit inputs) and tab."""
    q, out, cu, lens = kw.get("q"), kw.get("out"), kw.get("cu_seqlens_q"), kw.get("cache_seqlens")
    return (isinstance(q, torch.Tensor) and q is far_kw.get("q") and cu is far_kw.get("cu_seqlens_q") and isinstance(lens, torch.Tensor)
            and lens.dtype == torch.int32 and lens.dim() == 1 and lens.is_contiguous() and tuple(lens.shape) == tuple(far_kw["cache_seqlens"].shape)
            and isinstance(out, torch.Tensor) and out.dtype == torch.float32 and tuple(out.shape) == tuple(q.shape) and out.is_contiguous()
            and (getattr(out, "_base", None) is None or out._base.numel() == out.numel())
            and kw.get("causal") is True and tuple(kw.get("window_size") or (-1, -1)) == (-1, -1) and kw.get("return_softmax_lse") is True
            and kw.get("softmax_scale") == far_kw.get("softmax_scale") and kw.get("max_seqlen_q") == far_kw.get("max_seqlen_q")
            and not kw.get("pack_gqa") and not kw.get("softcap") and kw.get("num_splits") == 1
            and all(kw.get(n) is None for n in ("score_mod", "mask_mod", "aux_tensors", "qv", "k", "v", "sinks", "q_descale", "k_descale", "v_descale"))
            and isinstance(r, torch.Tensor) and r.dtype == torch.bfloat16 and tuple(r.shape) == (q.shape[0], HEADS, DREL) and r.is_contiguous() and r.device == q.device
            and isinstance(tab, torch.Tensor) and tab.dtype == torch.int64 and tuple(tab.shape) == (TAB_ROWS, 4) and tab.is_contiguous() and tab.device == q.device)


def _plan(kw, cu0, near_lens, min_keys):
    m = _module()
    b = _buffers(kw["q"].device)
    q, table, far, cu = kw["q"], kw["page_table"], kw["cache_seqlens"], kw["cu_seqlens_q"]
    tokens, nb, pages, max_rows = q.shape[0], far.shape[0], table.shape[1], int(kw["max_seqlen_q"])
    nb_run = min(nb, -(-tokens // max_rows))
    nl = near_lens if near_lens is not None else far
    m.plan(cu0, cu.data_ptr(), far.data_ptr(), nl.data_ptr(), b.plan.data_ptr(), b.cu4.data_ptr(), b.cu4n.data_ptr(), nb, nb_run, tokens,
           max_rows, int(min_keys), CAP_KEYS, DEV_MIN_ROWS, pages * PAGE, 1 if near_lens is not None else 0, FPAD)
    return nb_run


def _call(far4, fa, kw, nb_run):
    """FA4's far call on the rows the plan leaves it -> Q / K / V^T to e4m3 -> the far kernel. Returns FA4's result tuple
    (out, lse, ...), or None when FA4's result is not the layout the kernel writes (the caller then runs today's call)."""
    m = _module()
    q, kc, vc, table, far, cu = kw["q"], kw["k_cache"], kw["v_cache"], kw["page_table"], kw["cache_seqlens"], kw["cu_seqlens_q"]
    b = _buffers(q.device)
    tokens, nb, pages, max_rows = q.shape[0], far.shape[0], table.shape[1], int(kw["max_seqlen_q"])
    res = far4(fa, **dict(kw, cu_seqlens_q=b.cu4[: nb + 1]))
    out, lse = res[0], res[1]
    if not (isinstance(lse, torch.Tensor) and out.data_ptr() == kw["out"].data_ptr() and tuple(lse.shape) == (HEADS, tokens) and lse.dtype == torch.float32 and lse.is_contiguous()):
        return None
    scale = kw.get("softmax_scale") or D ** -0.5
    ds, plan = b.ds.data_ptr(), b.plan.data_ptr()
    b.amax.zero_()
    m.qprep(q, b.q8.data_ptr(), b.amax.data_ptr(), ds, plan)
    m.prep(kc, vc.data_ptr(), table.data_ptr(), b.k8.data_ptr(), b.vt8.data_ptr(), b.amax.data_ptr(), ds + 4 * HEADS, ds + 4 * (HEADS + KV_HEADS),
           kc.stride(0), kc.stride(1), kc.stride(2), KV_HEADS, FPAD, plan, pages)
    m.run(b.q8[:tokens], b.k8.data_ptr(), b.vt8.data_ptr(), out.data_ptr(), lse.data_ptr(), cu.data_ptr(), far.data_ptr(), ds, ds + 4 * HEADS, ds + 4 * (HEADS + KV_HEADS),
          nb_run, max_rows, KV_HEADS, FPAD, float(scale * math.log2(math.e)), plan)
    return res


def _near_call(call, kw, cur, r, tab):
    """RIK near on the rows the plan leaves it, the wait for the far call's stream, the near kernel. Returns RIK's
    result tuple, or None when RIK's result is not the layout the kernel writes."""
    m = _module()
    q = kw["q"]
    b = _buffers(q.device)
    nb = cur.nlen.shape[0]
    res = call(dict(kw, cu_seqlens_q=b.cu4n[: nb + 1]))
    out, lse = res[0], res[1]
    if not (isinstance(lse, torch.Tensor) and out.data_ptr() == kw["out"].data_ptr() and tuple(lse.shape) == (HEADS, q.shape[0]) and lse.dtype == torch.float32 and lse.is_contiguous()):
        return None
    torch.cuda.current_stream(q.device).wait_stream(cur.main)
    scale = kw.get("softmax_scale") or D ** -0.5
    ds = b.ds.data_ptr()
    m.run_near(b.q8[: q.shape[0]], b.k8.data_ptr(), b.vt8.data_ptr(), out.data_ptr(), lse.data_ptr(), kw["cu_seqlens_q"].data_ptr(),
               cur.far.data_ptr(), cur.nlen.data_ptr(), ds, ds + 4 * HEADS, ds + 4 * (HEADS + KV_HEADS), r.data_ptr(), tab.data_ptr(),
               cur.nb_run, int(kw["max_seqlen_q"]), KV_HEADS, FPAD, float(scale * math.log2(math.e)), b.plan.data_ptr())
    return res


def begin(kw, near_lens):
    """fa4_split.split_kvcache, before its side stream forks: the device-side plan of this split's far and near calls.
    kw = the far call's arguments, near_lens = the near call's key counts. Returns whether FA8M is armed for the split."""
    noted, _S.noted = _S.noted, None
    _S.cur = None
    q = kw.get("q")
    arm = levlog.arm("FA8M")
    on = (FA8M_ON and _S.ok is True and arm is not False and noted is not None and isinstance(q, torch.Tensor) and noted[:2] == (q.data_ptr(), q.shape[0])
          and _buffers(q.device) is not None and fits(kw, noted[2]))
    if isinstance(q, torch.Tensor) and q.shape[0] >= DEV_MIN_ROWS:
        levlog.count("FA8M", on)
    if not on:
        return False
    narm = levlog.arm("FA8N")
    near = (NEAR_ON and _S.near_ok is True and narm is not False and isinstance(near_lens, torch.Tensor) and near_lens.dtype == torch.int32
            and near_lens.dim() == 1 and near_lens.is_contiguous() and tuple(near_lens.shape) == tuple(kw["cache_seqlens"].shape))
    nb_run = _plan(kw, noted[2], near_lens if near else None, MIN_KEYS)
    _S.cur = types.SimpleNamespace(kw=kw, far=kw["cache_seqlens"], nlen=near_lens if near else None, near=near, nb_run=nb_run,
                                   main=torch.cuda.current_stream(q.device), far_done=False, failed=False)
    return True


def end():
    """fa4_split.split_kvcache, last: the split is over."""
    _S.cur = None


def serve(far4, fa, kw):
    """gfa.far: the far call with FA8M where the device-side plan takes it, or None (today's far call serves)."""
    cur = _S.cur
    if cur is None or cur.far_done or kw.get("q") is not cur.kw.get("q") or kw.get("out") is not cur.kw.get("out"):
        return None
    cur.far_done = True
    res = _call(far4, fa, kw, cur.nb_run)
    if res is None:
        cur.failed = True
        _S.ok, _S.why = False, "FA4's far call did not return the fp32 out and a (heads, rows) LSE"
        say(f"FA8M OFF at serve time: {_S.why}")
        return None
    _S.served += 1
    _tell(kw["q"], 0)
    return res


def near(call, kw, r, tab):
    """rik's near branch: the split's near call with FA8M where the device-side plan takes it, else call(kw) (RIK)."""
    cur = _S.cur
    q = kw.get("q")
    on = (cur is not None and cur.near and cur.far_done and not cur.failed and kw.get("cache_seqlens") is cur.nlen and near_fits(kw, cur.kw, r, tab))
    if isinstance(q, torch.Tensor) and q.shape[0] >= DEV_MIN_ROWS:
        levlog.count("FA8N", on)
    if not on:
        return call(kw)
    cur.near = False
    res = _near_call(call, kw, cur, r, tab)
    if res is None:
        _S.near_ok, _S.near_why = False, "RIK's near call did not return the fp32 out and a (heads, rows) LSE"
        say(f"FA8M near OFF at serve time: {_S.near_why}")
        return call(kw)
    _S.near_served += 1
    _tell(q, 4)
    return res


def _tell(q, word):
    """Eager calls only (logging; the kernels are the same either way): what the device decided, at the 1st, 8th, 64th
    and 512th call of each kind, with the call's slow / recomputed tiles."""
    try:
        if torch.cuda.is_current_stream_capturing():
            return
        plan = _buffers(q.device).plan.tolist()
        took = 1 if plan[word] else 0
        seen = _S.eager if word == 0 else _S.near_eager
        seen[took] += 1
        if seen[took] in (1, 8, 64, 512):
            kind = "far" if word == 0 else "near"
            what = (f"served on FP8 ({plan[1]} far keys, {plan[5]} keys converted; slow / recomputed tiles far {plan[6]} / {plan[7]}, near {plan[8]} / {plan[9]})"
                    if took else "left to the BF16 kernel by the device-side plan")
            print(f"[bv_fa8m] eager {kind} call of {q.shape[0]} rows {what}; eager calls so far: FP8 {seen[1]}, BF16 {seen[0]}", flush=True)
    except Exception:
        pass


# ------------------------------------------------------------------------------------------------------------- checks
def _case(rows, prefix, device, seed, slot=0, extra=None, slots=64, spike=None, late=False):
    """The split of one request's chunk (rows at a prefix) as fa4_split builds it from a 64-slot batch; `extra` adds a
    second request (rows, prefix). spike = a key index whose K row is made huge along the request's Q (recompute
    path); late = the keys in the middle third get a 3x larger K (the row maxima are met late). Returns (far call
    kwargs, near call kwargs without the bias, the unblocked cu)."""
    from bv_base import prefill_split
    from bv_core import fsp
    g = torch.Generator(device=device).manual_seed(seed)
    rand = lambda *s: torch.randn(s, generator=g, device=device)
    reqs = {slot: (rows, prefix)}
    if extra is not None:
        reqs[slot + 1] = extra
    pages = max(-(-(p + r) // PAGE) for r, p in reqs.values())
    total = sum(r for r, _ in reqs.values())
    pt = torch.zeros((slots, pages + 8), dtype=torch.int32)
    ql, sl, used = [0] * slots, [0] * slots, 1
    for s, (r, p) in reqs.items():
        n = -(-(p + r) // PAGE)
        pt[s, :n] = torch.randperm(n, generator=torch.Generator().manual_seed(seed + s)).to(torch.int32) + used
        used += n
        ql[s], sl[s] = r, p + r
    i32 = lambda v: torch.tensor(v, dtype=torch.int32, device=device)
    kc = rand(used + 1, PAGE, KV_HEADS, D)
    kc = kc * (16.0 / kc.norm(dim=-1, keepdim=True))
    q = rand(total, HEADS, D)
    q = q / q.norm(dim=-1, keepdim=True)
    if late or spike is not None:
        # every row of the request leans on one direction u a kv head (q . u ~ 3.8 at |q| = 4), so a key's logit can be
        # moved for all rows at once: late = the middle third of the keys + 8 u (every logit there ~2.7 nats = ~3.9
        # binades higher: the rows' maxima are met after the first tiles, the reference must move at any SET in 6..8,
        # rows no peakier); spike = one key 400 u (logit ~130 nats, ~190 binades over the first tile's maxima: P
        # would not fit an fp32 against that reference, the tile is recomputed)
        u = rand(KV_HEADS, D)
        u = u / u.norm(dim=-1, keepdim=True)
        q[:rows] = 0.3 * q[:rows] + u.repeat_interleave(HEADS // KV_HEADS, 0)[None]
        q = q / q.norm(dim=-1, keepdim=True)
        own = pt[slot, : -(-(prefix + rows) // PAGE)].long().to(device)
        flat = kc[own].reshape(-1, KV_HEADS, D)
        n_keys = flat.shape[0]
        if late:
            flat[n_keys // 3: 2 * n_keys // 3] += 8.0 * u
        if spike is not None:
            flat[spike] = u * 400.0
        kc[own] = flat.reshape(-1, PAGE, KV_HEADS, D)
    q = q * 4.0
    kc = kc.to(torch.bfloat16)
    q = q.to(torch.bfloat16)
    cu0 = i32([0] + torch.tensor(ql).cumsum(0).tolist())
    kw = dict(q=q, k_cache=kc, v_cache=rand(used + 1, PAGE, KV_HEADS, D).to(torch.bfloat16), page_table=pt.to(device), cache_seqlens=i32(sl), cu_seqlens_q=cu0,
              max_seqlen_q=max(r for r, _ in reqs.values()), softmax_scale=D ** -0.5, pack_gqa=False, num_splits=1, window_size=(-1, -1))
    kb = prefill_split.blocked(dict(kw))
    far, table_near, near_lens = fsp.by_ops(kb["page_table"], kb["cache_seqlens"], kb["cu_seqlens_q"], 1280)
    base = {k: v for k, v in kb.items() if k not in ("page_table", "cache_seqlens", "cu_seqlens_k_new", "rel_bias_prep_cache", "causal")}
    far_kw = dict(base, page_table=kb["page_table"], cache_seqlens=far, causal=False, return_softmax_lse=True,
                  out=torch.empty((total, HEADS, D), dtype=torch.float32, device=device))
    near_kw = dict(base, page_table=table_near, cache_seqlens=near_lens, causal=True, return_softmax_lse=True,
                   out=torch.empty((total, HEADS, D), dtype=torch.float32, device=device))
    return far_kw, near_kw, cu0


def _bits(t):
    return t.contiguous().view(torch.int32)


def _err(got, want):
    """row error (relative L2 over a row's heads) mean / max and LSE max abs over the rows `want` has finite LSEs for."""
    live = torch.isfinite(want[1]).all(0)
    a, w = got[0][live].flatten(1), want[0][live].flatten(1)
    e = (a - w).norm(dim=1) / w.norm(dim=1).clamp_min(1e-12)
    dl = float((got[1][:, live] - want[1][:, live]).abs().max())
    return float(e.mean()), float(e.max()), dl, live, bool(torch.isfinite(a).all())


def _replayed(fn, kws, device):
    """fn(kws) captured in a CUDA graph on gbench's stream and replayed twice into noise-filled outs / NaN LSEs;
    yields the clones of fn's results of each replay. No stream is made here (gbench.stream)."""
    stream = gbench.stream(device)
    held = [dict(k, out=torch.empty_like(k["out"])) for k in kws]
    stream.wait_stream(torch.cuda.current_stream(device))
    graph, got = torch.cuda.CUDAGraph(), []
    with torch.cuda.stream(stream):
        fn(held)
        stream.synchronize()
        graph.capture_begin(capture_error_mode="thread_local")
        try:
            res = fn(held)
        finally:
            graph.capture_end()
        for _ in range(2):
            for k in held:
                k["out"].normal_()
            for x in res:
                x[1].fill_(float("nan"))
            graph.replay()
            stream.synchronize()
            got.append([(x[0].clone(), x[1].clone()) for x in res])
    torch.cuda.current_stream(device).wait_stream(stream)
    graph.reset()
    return got


def _agree(ok, why, agree, device):
    agreed, world = False, 0
    try:
        if agree is not None:
            vec, world = agree(torch.tensor([1.0 if ok else 0.0], dtype=torch.float32, device=device))
            agreed = float(vec[0]) == float(world)
            if ok and not agreed:
                why += "; another rank's check failed"
        elif ok:
            why += "; no group to agree with"
    except Exception as exc:
        why += f"; agreement failed: {type(exc).__name__}: {str(exc)[:120]}"
    if ok and agreed:
        why += f"; {int(world)} rank(s) agreed"
    return bool(ok and agreed), why


def prepare(device, far4, agree=None):
    """The far checks (every rank, group-agreed); gfa.prepare calls this once, at the first global layer, with no
    graph being recorded. Leaves no memory behind: settle() makes the serving buffers."""
    if _S.passed is not None:
        return
    ok, why, b = False, "", None
    try:
        if not FA8M_ON:
            raise ValueError("off")
        from sglang.kernels.ops.attention.flash_attention_v4 import flash_attn_with_kvcache as fa
        _module()
        b = _buffers(device, make=True)
        today = lambda kw: far4(fa, **kw)
        def mine(kw, cu0):
            nb_run = _plan(kw, cu0, None, 0)
            res = _call(far4, fa, kw, nb_run)
            if res is None:
                raise ValueError("FA4's far call did not return the fp32 out and a (heads, rows) LSE")
            return res
        worst, events = [], []
        # served: one request (a block without far keys, a partial last block; another slot; a deep prefix; the row
        # maxima met late; one logit far above the first tile's)
        for rows, prefix, slot, seed, spike, late in ((17384, 0, 0, 891, None, False), (12192, 24448, 5, 892, None, False),
                                                      (12192, 24448, 2, 894, None, True), (12192, 24448, 3, 895, 9000, False)):
            kw, _, cu0 = _case(rows, prefix, device, seed, slot, spike=spike, late=late)
            want = [x.clone() for x in today(dict(kw, out=torch.empty_like(kw["out"])))[:2]]
            got = mine(dict(kw, out=torch.full_like(kw["out"], float("nan"))), cu0)
            plan = b.plan.tolist()
            if plan[0] != 1:
                raise ValueError(f"{rows} rows at prefix {prefix}: the plan declined a one-request call")
            events.append((plan[6], plan[7]))
            go, gl = got[0].clone(), got[1].clone()
            live = torch.isfinite(want[1]).all(0)
            if not bool(live.all()):
                dead = ~live
                if not (bool(torch.all(go[dead] == 0)) and bool(torch.all(torch.isneginf(gl[:, dead])))):
                    raise ValueError("a block without far keys is not zero / -inf")
            mean, mx, dl, _, finite = _err((go, gl), want)
            worst.append((mean, mx, dl))
            # the late and spike cases lean every Q row on one direction (large logits): FP8 rounds a logit by a relative
            # amount, so their LSE is held to 1 % (late) or 5 % (spike: one ~130-nat logit, q parallel to k, the 128
            # products round coherently) of its size, never under TOL_LSE
            tol_lse = max(TOL_LSE, (0.05 if spike is not None else 0.01 if late else 0.0) * float(want[1][:, live].abs().max()))
            if not (finite and mean <= TOL_MEAN and mx <= TOL_MAX and dl <= tol_lse):
                raise ValueError(f"{rows} rows at prefix {prefix}: row error mean {mean:.4f} max {mx:.4f}, lse {dl:.4f}")
            if late and plan[6] + plan[7] == 0:
                raise ValueError("the late-maxima case took no slow tile")
            if spike is not None and plan[7] == 0:
                raise ValueError("the large-logit case took no recomputed tile")
            for i, reps in enumerate(_replayed(lambda ks: [mine(ks[0], cu0)], [kw], device)):
                ro, rl = reps[0]
                if not (torch.equal(_bits(ro[live]), _bits(go[live])) and torch.equal(_bits(rl), _bits(gl))):
                    raise ValueError(f"{rows} rows at prefix {prefix}: graph replay {i} differs from the eager run")
            del kw, want, got, go, gl
        # declined: two requests -> today's far call, bit for bit (eager, repeated, graph replay)
        kw, _, cu0 = _case(9000, 20000, device, 893, 3, extra=(8500, 30000))
        want = [x.clone() for x in today(dict(kw, out=torch.empty_like(kw["out"])))[:2]]
        live = torch.isfinite(want[1]).all(0)
        same = lambda o, l: bool(torch.equal(_bits(o[live]), _bits(want[0][live])) and torch.equal(_bits(l), _bits(want[1])))
        for i in range(REPEATS):
            got = mine(dict(kw, out=torch.empty_like(kw["out"]).normal_()), cu0)
            if int(b.plan[0]) != 0 or not same(got[0], got[1]):
                raise ValueError(f"two requests, eager run {i}: not today's far call")
        for i, reps in enumerate(_replayed(lambda ks: [mine(ks[0], cu0)], [kw], device)):
            if not same(*reps[0]):
                raise ValueError(f"two requests, graph replay {i}: not today's far call")
        del kw, want, got
        gbench._empty()
        ok = True
        why = ("far: served calls' row error mean / max / lse " + ", ".join(f"{w[0]:.4f} / {w[1]:.4f} / {w[2]:.4f}" for w in worst)
               + "; slow / recomputed tiles " + ", ".join(f"{e[0]} / {e[1]}" for e in events)
               + f"; graph replays equal to the eager runs; a two-request call bit-equal to today's far call (eager x{REPEATS}, graph x2)")
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:240]}"
    _S.passed, why = _agree(ok, why, agree, device)
    _S.why, _S.dev = why, device
    b = None
    _S.buf.pop(device, None)
    gbench._empty()
    if not _S.passed:
        _S.ok = _S.near_ok = False
        levlog.line("FA8M", "verdict", ok=False, bits=False, why=why)
        say(f"FA8M OFF (FA4 BF16 far, RIK near): {why}")


def prepare_near(module, make, capturing, agree=None):
    """The near checks (every rank, group-agreed), from k2nodes' prepare_attn right after rik.prepare: once, at the
    first global layer whose RIK near check passed, with no graph being recorded. Compares the near kernel with RIK
    near (bit-equal to the presheared stock near call by RIK's own check). Leaves no memory behind."""
    from bv_core import rik
    if _S.near_passed is not None or capturing() or getattr(module, "is_local", True) or _S.passed is None:
        return
    tab = getattr(module, "_bv_rik_table", None)
    if tab is None or rik._S.nb is None:
        return
    ok, why, b = False, "", None
    try:
        if not (NEAR_ON and _S.passed is True):
            raise ValueError("off" if not NEAR_ON else "the far checks did not pass")
        if rik._S.nb is not True:
            raise ValueError("RIK near is off")
        if not (isinstance(tab, torch.Tensor) and tab.is_cuda and tab.dtype == torch.int64 and tuple(tab.shape) == (TAB_ROWS, 4) and tab.is_contiguous()):
            raise ValueError("RIK projection table is not (1792, 4) int64")
        from sglang.kernels.ops.attention.flash_attention_v4 import flash_attn_with_kvcache as fa
        from bv_core import gfa
        device = tab.device
        b = _buffers(device, make=True)
        rik_call = lambda r: (lambda k: rik.call(fa, k, r, tab, near=True))
        def mine(kws, cu0, r):
            far_kw, near_kw = kws
            nb_run = _plan(far_kw, cu0, near_kw["cache_seqlens"], 0)
            cur = types.SimpleNamespace(kw=far_kw, far=far_kw["cache_seqlens"], nlen=near_kw["cache_seqlens"], near=True, nb_run=nb_run,
                                        main=torch.cuda.current_stream(device), far_done=True, failed=False)
            fres = _call(gfa._far4, fa, far_kw, nb_run)
            if fres is None:
                raise ValueError("FA4's far call did not return the fp32 out and a (heads, rows) LSE")
            if not near_fits(near_kw, far_kw, r, tab):
                raise ValueError("the check's near call does not fit")
            nres = _near_call(rik_call(r), near_kw, cur, r, tab)
            if nres is None:
                raise ValueError("RIK's near call did not return the fp32 out and a (heads, rows) LSE")
            return [fres, nres]
        worst, events = [], []
        # served: a block at prefix 0 (near keys from key 0), a partial last block, another slot, a deep prefix
        for rows, prefix, slot, seed in ((17384, 0, 0, 896), (12192, 24448, 5, 897)):
            far_kw, near_kw, cu0 = _case(rows, prefix, device, seed, slot)
            r = (torch.randn((rows, HEADS, DREL), generator=torch.Generator(device=device).manual_seed(seed), device=device) * 0.5).to(torch.bfloat16)
            want = [x.clone() for x in rik_call(r)(dict(near_kw, out=torch.empty_like(near_kw["out"])))[:2]]
            got = mine([dict(far_kw, out=torch.empty_like(far_kw["out"])), dict(near_kw, out=torch.full_like(near_kw["out"], float("nan")))], cu0, r)[1]
            plan = b.plan.tolist()
            if plan[4] != 1:
                raise ValueError(f"{rows} rows at prefix {prefix}: the plan declined the near call")
            events.append((plan[8], plan[9]))
            go, gl = got[0].clone(), got[1].clone()
            mean, mx, dl, live, finite = _err((go, gl), want)
            worst.append((mean, mx, dl))
            if not (bool(live.all()) and finite and mean <= TOL_MEAN and mx <= TOL_MAX and dl <= TOL_LSE):
                raise ValueError(f"near, {rows} rows at prefix {prefix}: row error mean {mean:.4f} max {mx:.4f}, lse {dl:.4f}")
            for i, reps in enumerate(_replayed(lambda ks: mine(ks, cu0, r), [far_kw, near_kw], device)):
                ro, rl = reps[1]
                if not (torch.equal(_bits(ro), _bits(go)) and torch.equal(_bits(rl), _bits(gl))):
                    raise ValueError(f"near, {rows} rows at prefix {prefix}: graph replay {i} differs from the eager run")
            del far_kw, near_kw, want, got, go, gl, r
        # declined: two requests, and one request whose block starts off the key tiles -> RIK near, bit for bit
        for rows, prefix, seed, extra in ((9000, 20000, 898, (8500, 30000)), (12192, 24448 + 77, 899, None)):
            far_kw, near_kw, cu0 = _case(rows, prefix, device, seed, 3, extra=extra)
            r = (torch.randn((near_kw["q"].shape[0], HEADS, DREL), generator=torch.Generator(device=device).manual_seed(seed), device=device) * 0.5).to(torch.bfloat16)
            want = [x.clone() for x in rik_call(r)(dict(near_kw, out=torch.empty_like(near_kw["out"])))[:2]]
            live = torch.isfinite(want[1]).all(0)
            same = lambda o, l: bool(torch.equal(_bits(o[live]), _bits(want[0][live])) and torch.equal(_bits(l[:, live]), _bits(want[1][:, live])))
            for i in range(REPEATS):
                got = mine([dict(far_kw, out=torch.empty_like(far_kw["out"])), dict(near_kw, out=torch.empty_like(near_kw["out"]).normal_())], cu0, r)[1]
                if int(b.plan[4]) != 0 or not same(got[0], got[1]):
                    raise ValueError(f"declined near call ({rows} rows at prefix {prefix}), eager run {i}: not RIK near")
            for i, reps in enumerate(_replayed(lambda ks: mine(ks, cu0, r), [far_kw, near_kw], device)):
                if not same(*reps[1]):
                    raise ValueError(f"declined near call ({rows} rows at prefix {prefix}), graph replay {i}: not RIK near")
            del far_kw, near_kw, want, got, r
        gbench._empty()
        ok = True
        why = ("near: served calls' row error against RIK near mean / max / lse " + ", ".join(f"{w[0]:.4f} / {w[1]:.4f} / {w[2]:.4f}" for w in worst)
               + "; slow / recomputed tiles " + ", ".join(f"{e[0]} / {e[1]}" for e in events)
               + f"; graph replays equal to the eager runs; declined calls (two requests, a block off the key tiles) bit-equal to RIK near (eager x{REPEATS}, graph x2)")
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:240]}"
    _S.near_passed, why = _agree(ok, why, agree, _S.dev if _S.dev is not None else tab.device)
    _S.near_why = why
    b = None
    _S.buf.pop(tab.device, None)
    gbench._empty()
    if not _S.near_passed:
        _S.near_ok = False
        levlog.line("FA8N", "verdict", ok=False, bits=False, why=why)
        say(f"FA8M near OFF (RIK near): {why}")


def settle(agree=None):
    """The layer's prepare calls this right after the decode far-KV shadow's prepare (every attention module; it acts
    once, at the first global one): the three persistent buffers are made now, so that the shadow sized its arena on
    the same free memory as without this lever. Every rank must get its buffers (group sum), else none serves."""
    if _S.passed is not True or _S.ok is not None:
        return
    made, why = False, _S.why
    try:
        b = _buffers(_S.dev, make=True)
        made = True
        why += f"; buffers {(b.q8.numel() + b.k8.numel() + b.vt8.numel()) / 2 ** 20:.0f} MiB a rank, made after the decode shadow sized its arena"
    except Exception as exc:
        why += f"; buffers: {type(exc).__name__}: {str(exc)[:160]}"
    _S.ok, why = _agree(made, why, agree, _S.dev)
    _S.near_ok = bool(_S.ok and _S.near_passed is True)
    if not _S.ok:
        _S.buf.pop(_S.dev, None)
        gbench._empty()
    levlog.line("FA8M", "verdict", ok=_S.ok, bits=False, why=why)
    levlog.line("FA8N", "verdict", ok=_S.near_ok, bits=False, why=_S.near_why or "the near checks did not run")
    say(f"FA8M {'ON (LOSSY: far attention on FP8 e4m3, softmax without the running max; FA8G precision class)' if _S.ok else 'OFF (FA4 BF16)'}: {why}")
    say(f"FA8M near {'ON (LOSSY: near attention on FP8 e4m3 with the relative bias in the kernel)' if _S.near_ok else 'OFF (RIK near)'}: {_S.near_why or 'the near checks did not run'}")
