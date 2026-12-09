import os
import threading
import time
import torch
from bv_core import levlog

try:
    from bv_core import kvf
except ImportError:
    kvf = None
WV_ON = True
RING, MAX_SPLITS, QLEN, GROUP, D = 3, 16, 8, 3, 128
MIN_GAIN, ROUNDS = 1.03, 4
WVS, WVS_SMS, WVS_TOL, WVS_MEAN = {3: 7, 4: 6, 5: 5, 6: 4, 7: 4, 8: 7}, 132, 6e-3, 4e-3
_CUH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wv.cuh")
WVES = {3: 9, 4: 7, 5: 7, 6: 6, 7: 7, 8: 7}
WVE, _CUHE = 3, os.path.join(os.path.dirname(os.path.abspath(__file__)), "wve.cuh")
WVC, _CUHC = 2, os.path.join(os.path.dirname(os.path.abspath(__file__)), "wvc.cuh")


class _S:
    mod = None
    failed = False
    verdict = {}
    alt = {}
    early = {}
    emod = None
    ethread = None
    eserved = 0
    cearly = {}
    cmod = None
    cthread = None
    cserved = 0
    cases = []
    ok = None
    why = ""
    served = 0
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_wv] {msg}", flush=True)


def _module():
    if _S.mod is None:
        from sglang.kernels.jit.utils import load_jit
        _S.mod = load_jit("bv_wv", f"{RING}", cuda_files=[_CUH], cuda_wrappers=[("run", f"bv_wv::run<{RING}>"), ("clusters", f"bv_wv::clusters<{RING}>")])
    return _S.mod


def _eload():
    from sglang.kernels.jit.utils import load_jit
    try:
        _S.emod = load_jit("bv_wve", f"{RING}x{WVE}", cuda_files=[_CUHE], cuda_wrappers=[("run", f"bv_wve::run<{RING}, {WVE}>"), ("clusters", f"bv_wve::clusters<{RING}, {WVE}>")])
    except Exception as exc:
        _S.emod = exc


def prebuild():
    if WVE > 0 and WV_ON and _S.ethread is None and _S.emod is None and torch.cuda.is_available():
        _S.ethread = threading.Thread(target=_eload, daemon=True, name="bv_wve_build")
        _S.ethread.start()


def _emodule():
    if _S.ethread is not None:
        _S.ethread.join()
    elif _S.emod is None:
        _eload()
    if isinstance(_S.emod, Exception):
        raise _S.emod
    return _S.emod


def _cload():
    from sglang.kernels.jit.utils import load_jit
    try:
        _S.cmod = load_jit("bv_wvc", f"{RING}x6x{WVC}", cuda_files=[_CUHC], cuda_wrappers=[("run", f"bv_wvc::run<{RING}, 6, {WVC}>"), ("clusters", f"bv_wvc::clusters<{RING}, 6, {WVC}>")])
    except Exception as exc:
        _S.cmod = exc


def cprebuild():
    if WVC > 0 and WVE > 0 and WV_ON and _S.cthread is None and _S.cmod is None and torch.cuda.is_available():
        _S.cthread = threading.Thread(target=_cload, daemon=True, name="bv_wvc_build")
        _S.cthread.start()


def _cmodule():
    if _S.cthread is not None:
        _S.cthread.join()
    elif _S.cmod is None:
        _cload()
    if isinstance(_S.cmod, Exception):
        raise _S.cmod
    return _S.cmod


def _cgate(key, x, gate, sinks, scale, window, n, want):
    t0 = time.monotonic()
    try:
        if WVC <= 0:
            return ""
        from bv_core import lcf
        cmod = _cmodule()
        if int(cmod.clusters(n)) < 1:
            raise ValueError(f"no co-resident cluster at {n} splits")
        for rep in range(6):
            q = x[0] + 0
            got = launch(gate, sinks, q, x[1], x[2], x[3], x[4], x[5], scale, window, n, out=torch.full_like(want, float("nan")), pdl=rep % 2 == 0, wvc=True)
            if not torch.equal(lcf._bits(got), lcf._bits(want)):
                raise ValueError(f"{n} splits, launch {rep}: outputs differ from WV's")
        _S.cearly[key] = n
        levlog.line("WVC", "verdict", ok=True, bits=True, why=f"{int(x[0].shape[0])} rows, {n} splits: WV's outputs, 6 launches, gate {time.monotonic() - t0:.2f} s; serves where WVE serves")
        return f"; WVC at {n} splits ({time.monotonic() - t0:.2f} s)"
    except Exception as exc:
        levlog.line("WVC", "verdict", ok=False, bits=False, why=f"{type(exc).__name__}: {str(exc)[:160]}")
        return f"; WVC off: {type(exc).__name__}: {str(exc)[:120]}"


def _early(key, mod, x, gate, sinks, scale, window, splits, batch):
    try:
        if WVE <= 0 or kvf is None or not kvf.KVF_ON:
            return ""
        from bv_core import lcf
        emod = _emodule()
        base = launch(gate, sinks, x[0], x[1], x[2], x[3], x[4], x[5], scale, window, splits)
        table = WVES.get(batch) if torch.cuda.get_device_properties(x[0].device).multi_processor_count == WVS_SMS else None
        why = ""
        for n in dict.fromkeys(c for c in (table, _S.alt.get(key), splits) if c):
            if not 1 <= n <= MAX_SPLITS or int(emod.clusters(n)) < 1 or int(mod.clusters(n)) < 1:
                why = f"no co-resident cluster at {n} splits"
                continue
            want = launch(gate, sinks, x[0], x[1], x[2], x[3], x[4], x[5], scale, window, n)
            rel = (want.float() - base.float()).norm(dim=-1) / base.float().norm(dim=-1).clamp_min(1e-12)
            worst, mean = float(rel.max()), float(rel.mean())
            if not (worst <= WVS_TOL and mean <= WVS_MEAN):
                why = f"{n} splits: row error worst {worst:.1e}, mean {mean:.1e}"
                continue
            good = True
            for rep in range(6):
                q = x[0] + 0
                got = launch(gate, sinks, q, x[1], x[2], x[3], x[4], x[5], scale, window, n, out=torch.full_like(want, float("nan")), pdl=rep % 2 == 0, early=True)
                good = good and torch.equal(lcf._bits(got), lcf._bits(want))
            if not good:
                why = f"{n} splits: outputs differ from WV's"
                continue
            _S.early[key] = n
            levlog.line("WVE", "verdict", ok=True, bits=n == splits, why=f"{int(x[0].shape[0])} rows, {n} splits (stock {splits}): WV's outputs at this count, 6 launches, row error worst {worst:.1e}, mean {mean:.1e}; serves behind a fused prologue only")
            return f"; WVE at {n} splits" + _cgate(key, x, gate, sinks, scale, window, n, want)
        levlog.line("WVE", "verdict", ok=False, bits=False, why=why)
        return f"; WVE off: {why}"
    except Exception as exc:
        return f"; WVE: {type(exc).__name__}: {str(exc)[:120]}"


def _aligned(t, *strides):
    return t.data_ptr() % 16 == 0 and t.stride(-1) == 1 and all(s % 8 == 0 for s in strides)


def fits(gate, sinks, q, k_cache, v_cache, page_table, seqused_k, rel_bias, window, splits):
    tokens, heads_q, d = q.shape
    batch = seqused_k.shape[0]
    _, page, heads_k, kd = k_cache.shape
    return (window is not None and window >= 0 and batch > 0 and tokens == batch * QLEN and d == kd == D and heads_q == heads_k * GROUP and page % 32 == 0 and page >= 64 and 1 <= splits <= MAX_SPLITS
            and q.dtype == k_cache.dtype == v_cache.dtype == rel_bias.dtype == gate.dtype == sinks.dtype == torch.bfloat16 and v_cache.shape == k_cache.shape and v_cache.stride() == k_cache.stride()
            and page_table.dtype == seqused_k.dtype == torch.int32 and seqused_k.is_contiguous() and page_table.stride(-1) == 1 and rel_bias.shape[0] == tokens and rel_bias.shape[1] == heads_q and rel_bias.shape[-1] % 8 == 0
            and _aligned(q, q.stride(0), q.stride(1)) and _aligned(k_cache, *k_cache.stride()[:3]) and _aligned(v_cache, *v_cache.stride()[:3]) and _aligned(rel_bias, rel_bias.stride(0), rel_bias.stride(1))
            and tuple(gate.shape) == (tokens, heads_q * D) and tuple(sinks.shape) == (tokens, heads_q) and sinks.stride(-1) == 1 and _aligned(gate, gate.stride(0)))


def launch(gate, sinks, q, k_cache, v_cache, page_table, seqused_k, rel_bias, scale, window, splits, out=None, pdl=True, early=False, wvc=False):
    tokens, heads_q, _ = q.shape
    if out is None:
        out = torch.empty((tokens, heads_q * D), dtype=gate.dtype, device=q.device)
    (_cmodule() if wvc else _emodule() if early else _S.mod).run(q, k_cache.data_ptr(), v_cache.data_ptr(), page_table.data_ptr(), seqused_k.data_ptr(), rel_bias.data_ptr(), gate.data_ptr(), sinks.data_ptr(), out.data_ptr(), 0, 0, 0, q.stride(0), q.stride(1), k_cache.stride(0), k_cache.stride(1),
               k_cache.stride(2), rel_bias.stride(0), rel_bias.stride(1), gate.stride(0), sinks.stride(0), out.stride(0), page_table.stride(0), int(seqused_k.shape[0]), int(splits), int(window), int(rel_bias.shape[-1]), int(k_cache.shape[1]),
               int(k_cache.shape[2]), int(tokens), float(scale), int(bool(pdl)))
    return out


def _key(ctx, q, k_cache, page_table, rel_bias, window, splits):
    return (q.shape, k_cache.shape[1:], window, splits, q.stride(), k_cache.stride(), page_table.stride(0), rel_bias.stride(), rel_bias.shape[-1], ctx.gate.stride(), ctx.sinks.stride())


def fused(ctx, q, k_cache, v_cache, page_table, seqused_k, rel_bias, scale, window, splits, serving, stock_partials, capturing):
    try:
        if not WV_ON or _S.failed or not fits(ctx.gate, ctx.sinks, q, k_cache, v_cache, page_table, seqused_k, rel_bias, window, splits):
            return None
        key = _key(ctx, q, k_cache, page_table, rel_bias, window, splits)
        v = _S.verdict.get(key)
        if v is None:
            if capturing():
                return None
            v = _S.verdict[key] = _gate(ctx, q, k_cache, page_table, rel_bias, scale, window, splits, int(seqused_k.shape[0]), serving, stock_partials)
        arm = levlog.arm("WV")
        on = arm is not False and v[0] and (v[1] or arm is True)
        levlog.count("WV", on)
        if not on:
            return None
        alt = _S.alt.get(key)
        use = alt if alt and levlog.arm("WVS") is not False else splits
        levlog.count("WVS", use != splits)
        early = bool(_S.early.get(key)) and kvf is not None and kvf.stored(k_cache) and levlog.arm("WVE") is not False
        use = _S.early[key] if early else use
        levlog.count("WVE", early)
        _S.eserved += early
        c = early and _S.cearly.get(key) == use and levlog.arm("WVC") is not False
        levlog.count("WVC", c)
        _S.cserved += c
        ctx.result = launch(ctx.gate, ctx.sinks, q, k_cache, v_cache, page_table, seqused_k, rel_bias, scale, window, use, early=early, wvc=c)
        _S.served += 1
        return (ctx,)
    except Exception as exc:
        _S.failed = True
        say(f"WV OFF: {type(exc).__name__}: {str(exc)[:200]}")
        return None


def _alt(key, mod, x, gate, sinks, scale, window, splits, batch, us):
    from bv_core import lcf
    s = WVS.get(batch)
    try:
        if not s or s == splits or torch.cuda.get_device_properties(x[0].device).multi_processor_count != WVS_SMS or int(mod.clusters(s)) < 1:
            return ""
        call = lambda n, out=None: launch(gate, sinks, x[0], x[1], x[2], x[3], x[4], x[5], scale, window, n, out=out)
        base = call(splits)
        outs = [call(s, torch.full_like(base, float("nan"))) for _ in range(3)]
        if not all(torch.equal(lcf._bits(o), lcf._bits(outs[0])) for o in outs[1:]):
            return f"; WVS {s} splits: repeats differ"
        rel = (outs[0].float() - base.float()).norm(dim=-1) / base.float().norm(dim=-1).clamp_min(1e-12)
        worst, mean = float(rel.max()), float(rel.mean())
        if not (worst <= WVS_TOL and mean <= WVS_MEAN):
            return f"; WVS {s} splits: row error worst {worst:.1e}, mean {mean:.1e}"
        c = lcf._graph_us(lambda: call(s), x[0].device)
        if c < us:
            _S.alt[key] = s
        levlog.line("WVS", "timing", cases=[[[batch, splits, s], round(us, 2), round(c, 2), c < us]], failed="")
        levlog.line("WVS", "verdict", ok=c < us, bits=False, why=f"batch {batch}: {splits} -> {s} splits, row error worst {worst:.1e}, mean {mean:.1e}")
        return f"; WVS {s} splits: {c:.2f} us{' (taken)' if c < us else ''}, row error worst {worst:.1e}, mean {mean:.1e}"
    except Exception as exc:
        return f"; WVS: {type(exc).__name__}: {str(exc)[:120]}"


def _gate(ctx, q, k_cache, page_table, rel_bias, scale, window, splits, batch, serving, stock_partials):
    from bv_core import lcf, ws1
    t0, eq, faster, why, a, b = time.monotonic(), False, False, "", 0.0, 0.0
    try:
        mod = _module()
        n_cl = int(mod.clusters(splits))
        if n_cl < 1:
            raise ValueError(f"{splits} splits: no co-resident cluster ({n_cl})")
        inputs = None
        for rnd in range(ROUNDS):
            gen = torch.Generator(device=q.device).manual_seed(720 + rnd)
            x = ws1._inputs(batch, (q, k_cache, rel_bias, page_table), QLEN, gen)
            gate, sinks = ws1._like(ctx.gate, tuple(ctx.gate.shape), gen, 2.0), ws1._like(ctx.sinks, tuple(ctx.sinks.shape), gen, 2.0)
            if not fits(gate, sinks, x[0], x[1], x[2], x[3], x[4], x[5], window, splits):
                raise ValueError("the synthetic call is not laid out as the real one")
            want = ctx.stock_combine(*stock_partials(x, scale, window), gate=gate, sinks=sinks)
            for pdl in (False, True):
                src = x[0] + 0
                got = launch(gate, sinks, src, x[1], x[2], x[3], x[4], x[5], scale, window, splits, out=torch.full_like(want, float("nan")).contiguous(), pdl=pdl)
                if not torch.equal(lcf._bits(got), lcf._bits(want)):
                    raise ValueError(f"round {rnd}, pdl {pdl}: {int((lcf._bits(got) != lcf._bits(want)).sum())} of {got.numel()} words differ from stock's partials + combine")
            inputs = (x, gate, sinks)
        eq = True
        x, gate, sinks = inputs
        a = lcf._graph_us(lambda: serving(x, scale, window, gate, sinks), q.device)
        b = lcf._graph_us(lambda: launch(gate, sinks, x[0], x[1], x[2], x[3], x[4], x[5], scale, window, splits), q.device)
        faster = a >= MIN_GAIN * b
        why = f"equal to stock's partials + combine, {ROUNDS} windows; today {a:.2f} us, one launch {b:.2f} us"
        if faster:
            why += _alt(_key(ctx, q, k_cache, page_table, rel_bias, window, splits), mod, x, gate, sinks, scale, window, splits, batch, b)
            why += _early(_key(ctx, q, k_cache, page_table, rel_bias, window, splits), mod, x, gate, sinks, scale, window, splits, batch)
    except Exception as exc:
        why = f"{type(exc).__name__}: {str(exc)[:220]}"
    _S.cases.append([[int(q.shape[0])], round(a, 2), round(b, 2), bool(eq and faster)])
    _S.ok = bool(_S.ok) or (eq and faster)
    _S.why = why
    levlog.line("WV", "timing", cases=list(_S.cases), failed="" if eq else why)
    levlog.line("WV", "verdict", ok=bool(eq and faster), bits=eq, why=f"{int(q.shape[0])} rows, {splits} splits: {why}")
    say(f"WV {int(q.shape[0])} rows, {splits} splits: {'ON' if eq and faster else 'today'}: {why}, {time.monotonic() - t0:.1f} s")
    return eq, bool(eq and faster)
