from __future__ import annotations
import contextlib
import math
import torch
import triton
import triton.language as tl
from bv_core import gbench, levlog

FT_ON = MG_ON = True
FT_MIN_ROWS, FT_MAX_ROWS, HEADS = 4096, 32768, 12
CTA_RATIO = 1.395
FT_SIZES = (4096, 8192, 16384, 25344, 31744)
MG_SIZES = (1024, 4096, 16384, 31744)
MIN_GAIN, REPEATS = 1.01, 3
FT_PIN = (4096, 8192, 16384, 25344)   # r4fin3: the good boot's serve sizes (FT is bit-exact either way)
FTW_ON, FTW_SIZE = True, 31744   # r4x09: the full chunk's class too, checked at its own shape (_prepare_wide)
FTW_BLOCKS = ((8192, 0), (8192, 6912), (8192, 31488), (8192, 39680))   # (rows, far keys) of the check's query blocks


class _S:
    ft = None
    ft_eq = False
    ft_wins = ()
    ft_why = ""
    ft_served = 0
    ftw = False
    ftw_why = ""
    mg = None
    mg_eq = False
    mg_why = ""
    mg_served = 0
    sms = 0
    active = False
    held = None
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_gfa] {msg}", flush=True)


def waves(rows, tile, sms):
    return -(-HEADS * -(-rows // tile) // sms)


def saves(rows, sms):
    return waves(rows, 192, sms) * CTA_RATIO < waves(rows, 128, sms)


@contextlib.contextmanager
def _tiles():
    from sglang.kernels.ops.attention.flash_attn.cute import interface as fa4
    stock = fa4._tile_size_fwd_sm90
    def config(head_dim, head_dim_v, is_causal, is_local, sparse_block_size_q=None, sparse_block_size_kv=None):
        if not (head_dim == head_dim_v == 128) or is_causal or is_local or sparse_block_size_q is not None or sparse_block_size_kv is not None:
            raise RuntimeError("FT: a call that is not the far call's shape reached its config")
        return fa4.FwdConfig(192, 128, False, True)
    fa4._tile_size_fwd_sm90 = config
    try:
        yield
    finally:
        fa4._tile_size_fwd_sm90 = stock


def far(fa, **kw):
    from bv_core import fa8m
    got = fa8m.serve(_far4, fa, kw)
    return got if got is not None else _far4(fa, **kw)


def _far4(fa, **kw):
    q = kw["q"]
    rows = q.shape[0]
    arm = levlog.arm("FT")
    can = (FT_ON and FT_MIN_ROWS <= rows <= FT_MAX_ROWS and _S.sms and q.shape[1] == HEADS and q.shape[2] == 128 and q.dtype == torch.bfloat16 and kw.get("causal") is False and tuple(kw.get("window_size") or (-1, -1)) == (-1, -1) and kw.get("num_splits") == 1 and kw.get("pack_gqa") is False
           and kw.get("rel_bias") is None and kw.get("score_mod") is None and kw.get("mask_mod") is None and saves(rows, _S.sms))
    size = min(FT_SIZES, key=lambda s: abs(s - rows))
    on = can and arm is not False and ((_S.ft is True and (size in _S.ft_wins or (size == FTW_SIZE and _S.ftw is True))) or (arm is True and _S.ft_eq))
    if FT_MIN_ROWS <= rows:
        levlog.count("FT", on)
    if not on:
        return fa(**kw)
    _S.ft_served += 1
    with _tiles():
        return fa(**kw)


@triton.jit
def _sigmoid_rn(x):
    return tl.inline_asm_elementwise("{\n\t.reg .f32 t, e, s;\n\tmul.rn.f32 t, $1, 0fBFB8AA3B;\n\tex2.approx.f32 e, t;\n\tadd.rn.f32 s, e, 0f3F800000;\n\trcp.approx.f32 $0, s;\n\t}", "=f,f", [x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _mul_rn(a, b):
    return tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _sub_rn(a, b):
    return tl.inline_asm_elementwise("sub.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _merge_gated(OF, LF, ON, LN, Gate, Sink, Y, H: tl.constexpr, HP: tl.constexpr, D: tl.constexpr, LSE_S0, LSE_S1, G_S0, S_S0):
    t = tl.program_id(0).to(tl.int64)
    h = tl.arange(0, HP)
    hm = h < H
    d = tl.arange(0, D)
    lf = tl.load(LF + h * LSE_S0 + t * LSE_S1, hm, other=float("-inf"))
    ln = tl.load(LN + h * LSE_S0 + t * LSE_S1, hm, other=0.0)
    ok = (lf == lf) & (lf > float("-inf")) & (lf < float("inf"))
    m = tl.where(ok, tl.maximum(lf, ln), ln)
    wf = tl.where(ok, tl.exp(lf - m), 0.0)
    wn = tl.exp(ln - m)
    s = wf + wn
    rows = (t * H + h[:, None]) * D + d[None, :]
    of = tl.load(OF + rows, hm[:, None], other=0.0)
    on = tl.load(ON + rows, hm[:, None], other=0.0)
    out = (tl.where(ok[:, None], of * wf[:, None], 0.0) + on * wn[:, None]) / s[:, None]
    lse = m + tl.log(s)
    sink = tl.load(Sink + t * S_S0 + h, hm, other=0.0).to(tl.float32)
    scale = _sigmoid_rn(_sub_rn(lse, sink))
    g = tl.load(Gate + t * G_S0 + h[:, None] * D + d[None, :], hm[:, None], other=0.0).to(tl.float32)
    y = _mul_rn(_mul_rn(out, _sigmoid_rn(g)), scale[:, None])
    tl.store(Y + t * (H * D) + h[:, None] * D + d[None, :], y.to(Y.dtype.element_ty), hm[:, None])


def merge_gated(o_f, l_f, o_n, l_n, gate, sinks):
    tokens, heads, dim = o_n.shape
    y = torch.empty((tokens, heads * dim), dtype=torch.bfloat16, device=o_n.device)
    s0, s1 = (l_n.stride(0), l_n.stride(1)) if l_n.shape[0] == heads else (l_n.stride(1), l_n.stride(0))
    _merge_gated[(tokens,)](o_f, l_f, o_n, l_n, gate, sinks, y, heads, triton.next_power_of_2(heads), dim, s0, s1, gate.stride(0), sinks.stride(0), num_warps=4)
    return y


def split(split_kvcache, kvcache, kw):
    out, q = kw.get("out"), kw["q"]
    arm = levlog.arm("MG")
    on = (_S.active and _S.held is None and arm is not False and (_S.mg is True or (arm is True and _S.mg_eq)) and isinstance(out, torch.Tensor) and out.dtype == torch.float32 and bool(kw.get("return_softmax_lse")) and q.shape[1] == HEADS and out.shape[0] == q.shape[0]
          and (getattr(out, "_base", None) is None or out._base.numel() == out.numel()))
    levlog.count("MG", on)
    if not on:
        return split_kvcache(kvcache, **kw)
    lse = torch.empty((HEADS, q.shape[0]), dtype=torch.float32, device=q.device)
    _S.held = (lambda gated: split_kvcache(kvcache, gated=gated, **kw), out, q.shape[0])
    return out, lse


def _gate_sink(stock, output, gate, lse, sinks, output_dtype, head_groups):
    held, _S.held = _S.held, None
    if held is None:
        return stock(output, gate, lse, sinks, output_dtype=output_dtype, head_groups=head_groups)
    run, out, rows = held
    if output.untyped_storage().data_ptr() != out.untyped_storage().data_ptr() or output.shape[0] != rows:
        raise RuntimeError("MG: gate_sink did not get the recorded attention's output")
    from bv_core import rik
    if head_groups is not None or output_dtype != torch.bfloat16 or not rik.gate_fits(gate, sinks, rows):
        res = run(None)
        return stock(output, gate, res[1].T, sinks, output_dtype=output_dtype, head_groups=head_groups)
    _S.mg_served += 1
    return run((gate, sinks))


@contextlib.contextmanager
def routed(module, forward_batch):
    if (not MG_ON or not (_S.mg is True or (levlog.AB_ON and _S.mg_eq)) or getattr(module, "is_local", True) or forward_batch is None or getattr(getattr(forward_batch, "forward_mode", None), "name", None) != "EXTEND" or _S.active):
        yield
        return
    from sglang.srt.models.inkling_common import inkling2_attn
    stock = inkling2_attn.gate_sink
    def gate_sink(output, gate, lse, sinks, *, output_dtype, head_groups=None):
        return _gate_sink(stock, output, gate, lse, sinks, output_dtype, head_groups)
    inkling2_attn.gate_sink = gate_sink
    _S.active, _S.held = True, None
    try:
        yield
        if _S.held is not None:
            raise RuntimeError("MG: a recorded attention never reached its gate_sink")
    finally:
        inkling2_attn.gate_sink = stock
        _S.active, _S.held = False, None


def _far_case(rows, keys, device):
    g = torch.Generator(device=device).manual_seed(671 + rows)
    rand = lambda *s: torch.randn(s, generator=g, device=device)
    n = keys // 128
    pt = torch.zeros((64, n + 8), dtype=torch.int32, device=device)
    pt[0, :n] = torch.arange(1, n + 1, dtype=torch.int32, device=device)
    i32 = lambda v: torch.tensor(v, dtype=torch.int32, device=device)
    return dict(q=(rand(rows, HEADS, 128) * 0.5).to(torch.bfloat16), k_cache=(rand(n + 1, 128, 4, 128) * 0.5).to(torch.bfloat16), v_cache=rand(n + 1, 128, 4, 128).to(torch.bfloat16), page_table=pt, cache_seqlens=i32([keys] + [0] * 63), cu_seqlens_q=i32([0] + [rows] * 64),
                max_seqlen_q=rows, softmax_scale=128 ** -0.5, causal=False, return_softmax_lse=True, pack_gqa=False, num_splits=1, out=torch.empty((rows, HEADS, 128), dtype=torch.float32, device=device))


def _wide_case(device):
    g = torch.Generator(device=device).manual_seed(673)
    rand = lambda *s: torch.randn(s, generator=g, device=device)
    slots, rows = 64 + len(FTW_BLOCKS), sum(r for r, _ in FTW_BLOCKS)
    pages = max(f for _, f in FTW_BLOCKS) // 128
    pt = torch.zeros((slots, pages + 8), dtype=torch.int32, device=device)
    pt[: len(FTW_BLOCKS), :pages] = torch.arange(1, pages + 1, dtype=torch.int32, device=device)
    i32 = lambda v: torch.tensor(v, dtype=torch.int32, device=device)
    ends, at = [0], 0
    for r, _ in FTW_BLOCKS:
        at += r
        ends.append(at)
    return dict(q=(rand(rows, HEADS, 128) * 0.5).to(torch.bfloat16), k_cache=(rand(pages + 1, 128, 4, 128) * 0.5).to(torch.bfloat16), v_cache=rand(pages + 1, 128, 4, 128).to(torch.bfloat16), page_table=pt,
                cache_seqlens=i32([f for _, f in FTW_BLOCKS] + [0] * 64), cu_seqlens_q=i32(ends + [rows] * 64), max_seqlen_q=max(r for r, _ in FTW_BLOCKS), softmax_scale=128 ** -0.5, causal=False,
                return_softmax_lse=True, pack_gqa=False, num_splits=1, out=torch.empty((rows, HEADS, 128), dtype=torch.float32, device=device))


def _prepare_wide(device, agree):
    ok, why, cases = False, "off", []
    try:
        if not FTW_ON:
            raise ValueError("off")
        if not (_S.ft is True and _S.ft_eq):
            raise ValueError("the 192-row tiles are off")
        from sglang.kernels.ops.attention.flash_attention_v4 import flash_attn_with_kvcache as fa
        kw = _wide_case(device)
        rows = kw["q"].shape[0]
        if min(FT_SIZES, key=lambda s: abs(s - rows)) != FTW_SIZE or not saves(rows, _S.sms):
            raise ValueError(f"{rows} rows are not the full chunk's class on {_S.sms} SMs")
        want = [x.clone() for x in fa(**kw)[:2]]
        heads_first = want[1].shape[0] == HEADS
        live = torch.isfinite(want[1]).all(0 if heads_first else 1)
        if int(live.sum()) != sum(r for r, f in FTW_BLOCKS if f) or bool(torch.isfinite(want[1][:, ~live] if heads_first else want[1][~live]).any()):
            raise ValueError("the check's blocks without far keys are not the dead rows")
        bits = lambda t: t.contiguous().view(torch.int32)
        def same(got):
            return bool(torch.equal(bits(got[0][live]), bits(want[0][live])) and torch.equal(bits(got[1]), bits(want[1])))
        def wide(k):
            with _tiles():
                return fa(**k)
        for i in range(REPEATS):
            if not same(wide(dict(kw, out=torch.empty_like(kw["out"]).normal_()))):
                raise ValueError(f"eager run {i}: differs from the 128-row tiles")
        stream = gbench.stream(device)  # r4st: the device's one check stream
        held = dict(kw, out=torch.empty_like(kw["out"]))
        stream.wait_stream(torch.cuda.current_stream(device))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream):
            wide(held)
            stream.synchronize()
            graph.capture_begin(capture_error_mode="thread_local")
            try:
                res = wide(held)
            finally:
                graph.capture_end()
            for i in range(2):
                held["out"].normal_()
                res[1].fill_(float("nan"))
                graph.replay()
                stream.synchronize()
                if not same(res):
                    raise ValueError(f"graph replay {i}: differs from the 128-row tiles")
        torch.cuda.current_stream(device).wait_stream(stream)
        graph.reset()
        del graph, res, held
        a, b = gbench.graph_us(lambda: fa(**kw), device), gbench.graph_us(lambda: wide(kw), device)
        cases.append([[rows], round(a, 1), round(b, 1), True])
        ok, why = True, f"{rows} rows in {len(FTW_BLOCKS)} query blocks equal to the 128-row tiles (eager x{REPEATS}, graph replay x2); 128 / 192 us {a:.1f} / {b:.1f} (logged only)"
        del kw, want
        gbench._empty()
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:240]}"
    agreed = False
    try:
        if agree is not None:
            total, world = agree(torch.tensor([1.0 if ok else 0.0], dtype=torch.float32, device=device))
            agreed = float(total[0]) == float(world)
            if ok and not agreed:
                why += "; another rank's check failed"
        elif ok:
            why += "; no group to agree with"
    except Exception as exc:
        why += f"; agreement failed: {type(exc).__name__}: {str(exc)[:120]}"
    _S.ftw, _S.ftw_why = bool(ok and agreed), why
    levlog.line("FTW", "timing", cases=cases, failed="")
    levlog.line("FTW", "verdict", ok=_S.ftw, bits=bool(ok), why=why)
    say(f"FTW {'ON' if _S.ftw else 'OFF (128-row tiles at the full chunk)'}: {why}")


def prepare(module, capturing, agree=None):
    if _S.ft is not None or capturing() or getattr(module, "is_local", True) or module.num_tp_heads != HEADS:
        return
    device = module.rel_logits_proj.proj.device
    from bv_core import fsp
    fsp.prepare(device, capturing)
    from bv_core import fso
    fso.prepare(device, capturing)
    from bv_base import prefill_split
    prefill_split.warm(device)
    ok, why, cases = False, "", []
    try:
        if not FT_ON:
            raise ValueError("off")
        from sglang.kernels.ops.attention.flash_attention_v4 import flash_attn_with_kvcache as fa
        _S.sms = torch.cuda.get_device_properties(device).multi_processor_count
        def impl(kw):
            with _tiles():
                return fa(**kw)
        for rows, keys in ((4097, 9600), (8192, 3200)):
            kw = _far_case(rows, keys, device)
            want = [x.clone() for x in fa(**kw)[:2]]
            for _ in range(REPEATS):
                got = impl(dict(kw, out=torch.empty_like(kw["out"]).normal_()))
                if not (torch.equal(want[0], got[0]) and torch.equal(want[1], got[1])):
                    raise ValueError(f"{rows} rows over {keys} keys: differs from the 128-row tiles")
            del kw, want, got
        _S.ft_eq = True
        wins = []
        for rows in FT_SIZES:
            if not saves(rows, _S.sms):
                cases.append([[rows], 0.0, 0.0, False])
                continue
            kw = _far_case(rows, 12800, device)
            a, b = gbench.graph_us(lambda: fa(**kw), device), gbench.graph_us(lambda: impl(kw), device)
            wins += [rows] if a >= MIN_GAIN * b else []
            cases.append([[rows], round(a, 1), round(b, 1), rows in wins])
            del kw
            gbench._empty()
        _S.ft_wins, ok = tuple(wins), bool(wins)
        if FT_PIN is not None:
            _S.ft_wins, ok = tuple(FT_PIN), True
        why = "equal to the 128-row tiles; rows: 128 / 192 us over 12,800 keys " + ", ".join(f"{c[0][0]}: {c[1]} / {c[2]}" for c in cases) + f"; serves near {_S.ft_wins}"
        levlog.line("FT", "timing", cases=cases, failed="")
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:240]}"
    _S.ft, _S.ft_why = ok, why
    levlog.line("FT", "verdict", ok=bool(ok), bits=_S.ft_eq, why=why)
    say(f"FT {'ON' if ok else 'OFF (128-row tiles)'}: {why}")
    _prepare_wide(device, agree)
    from bv_core import fa8m
    fa8m.prepare(device, _far4, agree)
    ok, why, cases = False, "", []
    try:
        if not MG_ON:
            raise ValueError("off")
        from bv_base import fa4_split
        from sglang.kernels.ops.attention.inkling2_attn import gate_sink as stock_gate
        wins = 0
        for rows in MG_SIZES:
            g = torch.Generator(device=device).manual_seed(672 + rows)
            rand = lambda *s: torch.randn(s, generator=g, device=device)
            of, on, lf, ln = rand(rows, HEADS, 128), rand(rows, HEADS, 128), rand(HEADS, rows) * 3, rand(HEADS, rows) * 3
            lf[:, : rows // 7] = -math.inf
            packed = (rand(rows, HEADS * 128 + HEADS + 20) * 2).to(torch.bfloat16)
            gate, sinks = packed[:, : HEADS * 128], packed[:, HEADS * 128: HEADS * 128 + HEADS]
            def stock():
                out, lse = torch.empty_like(on), torch.empty_like(ln)
                fa4_split._merge[(rows,)](of, lf, on, ln, out, lse, HEADS, 16, 128, ln.stride(0), ln.stride(1), num_warps=4)
                return stock_gate(out.reshape(rows, -1), gate, lse.T, sinks, output_dtype=torch.bfloat16)
            want = stock()
            for _ in range(REPEATS):
                if not torch.equal(merge_gated(of, lf, on, ln, gate, sinks).view(torch.int16), want.view(torch.int16)):
                    raise ValueError(f"{rows} rows: the gated merge differs")
            a, b = gbench.graph_us(stock, device), gbench.graph_us(lambda: merge_gated(of, lf, on, ln, gate, sinks), device)
            wins += a >= MIN_GAIN * b
            cases.append([[rows], round(a, 1), round(b, 1), a >= MIN_GAIN * b])
            del of, on, lf, ln, packed, gate, sinks, want
            gbench._empty()
        _S.mg_eq, ok = True, wins == len(MG_SIZES)
        why = "equal to the merge and stock's gate_sink; rows: both / gated merge us " + ", ".join(f"{c[0][0]}: {c[1]} / {c[2]}" for c in cases)
        levlog.line("MG", "timing", cases=cases, failed="")
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:240]}"
    _S.mg, _S.mg_why = ok, why
    levlog.line("MG", "verdict", ok=bool(ok), bits=_S.mg_eq, why=why)
    say(f"MG {'ON' if ok else 'OFF (merge, then stock gate_sink)'}: {why}")
