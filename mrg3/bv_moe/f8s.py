import torch
import triton
import triton.language as tl
from sglang.kernels.ops.moe.inkling2_experts_sm90 import _ue8m0
from sglang.kernels.ops.moe.inkling2_moe import _capped_swiglu, _mxfp8_block

F8S_ON = True
BLOCK = 128
WARPS = (1, 2, 4)


class _S:
    ok = None
    why = ""
    warps = 1
    served = 0


def say(msg):
    print(f"[bv_f8s] {msg}", flush=True)


@triton.jit
def _swiglu_mxfp8_sorted(X, Dst2src, Offsets, Gammas, Y, num_local, N: tl.constexpr, BLOCK: tl.constexpr, GATE_CAP: tl.constexpr,
                         UP_CAP: tl.constexpr):
    i = tl.program_id(0).to(tl.int64)
    lo = tl.load(Offsets)
    if lo + i >= tl.load(Offsets + num_local):
        return
    gamma = tl.load(Gammas + tl.load(Dst2src + lo + i).to(tl.int64))
    for c in range(0, N, BLOCK):
        cols = c + tl.arange(0, BLOCK)
        gate = tl.load(X + i * 2 * N + 2 * cols).to(tl.float32)
        up = tl.load(X + i * 2 * N + 2 * cols + 1).to(tl.float32)
        y = _capped_swiglu(gate, up, gamma, GATE_CAP, UP_CAP)
        y = y.to(tl.bfloat16).to(tl.float32)
        values, exponent = _mxfp8_block(tl.reshape(y, (BLOCK // 32, 32)))
        q = values.to(tl.float32) * _ue8m0(exponent)[:, None]
        tl.store(Y + i * N + cols, tl.reshape(q, (BLOCK,)).to(tl.bfloat16))


def swiglu(acc, plan, gammas, num_local, caps, warps=None):
    total, width = acc.shape[0], acc.shape[1] // 2
    y = torch.empty((total, width), dtype=torch.bfloat16, device=acc.device)
    if total:
        _swiglu_mxfp8_sorted[(total,)](acc, plan.dst2src, plan.offsets, gammas, y, num_local, width, BLOCK, *caps,
                                       num_warps=_S.warps if warps is None else warps, enable_fp_fusion=False)
    return y


def serves(marlin, plan, out_size):
    return F8S_ON and _S.ok is True and marlin[2] is None and getattr(plan, "ext", None) is None and out_size % BLOCK == 0


def _rows(xs, marlin, out_size, plan, scratch):
    from bv_base import fp8_grouped
    words, scales, _ = marlin
    experts, width = words.shape[0], xs.shape[1]
    weights = fp8_grouped.weights8(words, scales, experts, out_size, width, scratch)
    offs = (plan.offsets[1:] - plan.offsets[:1]).to(torch.int32)
    return torch._grouped_mm(xs, weights.transpose(-2, -1), offs=offs, out_dtype=torch.bfloat16)


def w13(xq, marlin, out_size, plan, top_k, scratch):
    from bv_base import grouped
    rows, width = xq.shape
    total = rows * top_k
    xs = torch.empty((total, width), dtype=torch.bfloat16, device=xq.device)
    grouped._gather[(total,)](xq, plan.dst2src, plan.offsets, xs, top_k, marlin[0].shape[0], width, 512, num_warps=4)
    _S.served += 1
    return _rows(xs, marlin, out_size, plan, scratch)


def w2(hidden, marlin, out_size, plan, scratch):
    return _rows(hidden, marlin, out_size, plan, scratch)


def check(block):
    if _S.ok is not None or not F8S_ON or torch.cuda.is_current_stream_capturing():
        return
    try:
        from sglang.kernels.ops.gemm import inkling2_marlin_sm90 as m
        experts = block.experts
        width, caps = experts.output_sizes["w13"] // 2, (experts.gate_cap, experts.up_cap)
        device, e = experts._marlin["w13"][0].device, experts._marlin["w13"][0].shape[0]
        if width % BLOCK:
            raise ValueError(f"width {width}")
        n, live = 4096, 3000
        gen = torch.Generator(device=device).manual_seed(36)
        rnd = lambda *s: torch.randn(s, generator=gen, device=device)
        dst2src = torch.randperm(n, generator=gen, device=device).to(torch.int32)
        offsets = torch.sort(torch.randint(0, live, (e + 1,), generator=gen, device=device)).values.to(torch.int32) + 500
        offsets[0], offsets[-1] = 500, 500 + live
        ids = torch.full((n,), e + 1, dtype=torch.int32, device=device)
        ids[dst2src[500: 500 + live].long()] = 0
        gammas = torch.rand(n, generator=gen, device=device)
        acc = (rnd(n, 2 * width) * torch.exp(rnd(n, 1) * 2)).to(torch.bfloat16)
        acc[3, :40] = 0
        plan = type("P", (), {"dst2src": dst2src, "offsets": offsets})
        want = m.swiglu_fake_quantize_mxfp8(_scattered(acc, dst2src, 500, live), ids, gammas, 0, e, caps)
        live_src = dst2src[500: 500 + live].long()
        times = {}
        for w in WARPS:
            got = swiglu(acc, plan, gammas, e, caps, w)
            if not torch.equal(got[:live].view(torch.int16), want[live_src].view(torch.int16)):
                raise ValueError(f"{w} warps: rows differ from stock's")
            torch.cuda.synchronize(device)
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(20):
                swiglu(acc, plan, gammas, e, caps, w)
            b.record()
            b.synchronize()
            times[w] = a.elapsed_time(b) * 50
        _S.warps = min(times, key=times.get)
        _S.ok, _S.why = True, "equal to stock's; " + ", ".join(f"{w}w {t:.1f} us" for w, t in times.items())
    except Exception as exc:
        _S.ok, _S.why = False, f"{type(exc).__name__}: {str(exc)[:200]}"
    say(f"F8S {'ON' if _S.ok else 'OFF (source order)'}: {_S.why}")


def _scattered(acc, dst2src, first, live):
    out = torch.zeros_like(acc)
    out[dst2src[first: first + live].long()] = acc[:live]
    return out
