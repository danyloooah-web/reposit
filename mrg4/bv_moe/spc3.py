import torch
import triton
import triton.language as tl
from sglang.kernels.ops.gemm.inkling2_marlin_sm90 import _row_scale
from bv_core import gbench, levlog

SPC3_ON = True
WIDTH, TILE_A, TILE_B, WARPS, MIN_GAIN, REPEATS = 2304, 2048, 256, 2, 1.03, 6


class _S:
    ok = None
    eq = False
    why = ""
    served = 0
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_spc3] {msg}", flush=True)


@triton.jit(do_not_specialize=["t0"])
def _spc3(Res, Src2dst, Offsets, Ids, XAmax, WAmax, WDenominator, Y, start, num, t0, TOP_K: tl.constexpr, N: tl.constexpr, BA: tl.constexpr, BB: tl.constexpr):
    token = tl.program_id(0).to(tl.int64) + t0
    ca = tl.arange(0, BA)
    cb = BA + tl.arange(0, BB)
    first = tl.load(Offsets).to(tl.int64)
    last = tl.load(Offsets + num).to(tl.int64)
    ta = tl.zeros((BA,), tl.float32)
    tb = tl.zeros((BB,), tl.float32)
    for k in tl.static_range(TOP_K):
        row = token * TOP_K + k
        pos = tl.load(Src2dst + row).to(tl.int64)
        if (pos >= first) & (pos < last):
            expert = tl.load(Ids + row) - start
            scale = _row_scale(XAmax, WAmax, WDenominator, expert, row)
            xa = (tl.load(Res + (pos - first) * N + ca) * scale).to(tl.bfloat16)
            xb = (tl.load(Res + (pos - first) * N + cb) * scale).to(tl.bfloat16)
            ta += xa.to(tl.float32)
            tb += xb.to(tl.float32)
    tl.store(Y + token * N + ca, ta)
    tl.store(Y + token * N + cb, tb)


def launch(res, src2dst, offsets, ids, amax, w_amax, den, out, start, num, top_k, t0=0, n=None):
    _spc3[(ids.numel() // top_k if n is None else n,)](res, src2dst, offsets, ids, amax, w_amax, den, out, start, num, t0, top_k, WIDTH, TILE_A, TILE_B, num_warps=WARPS, enable_fp_fusion=False)


def takes(out):
    if not SPC3_ON or out.dim() != 2 or out.shape[1] != WIDTH or not out.is_contiguous() or out.dtype != torch.bfloat16 or _S.ok is None:
        return False
    arm = levlog.arm("SPC3")
    on = arm is not False and (_S.ok is True or (arm is True and _S.eq))
    levlog.count("SPC3", on)
    _S.served += on
    return on


def prepare(experts, capturing, top_k=8):
    if _S.ok is not None or not SPC3_ON or capturing():
        return
    ok, why, times = False, "", []
    try:
        from bv_moe.cut import _sorted_partial_cut
        device = experts.w13_amax.device
        g = torch.Generator(device=device).manual_seed(503)
        for tokens, rank1 in ((4096, False), (4103, True), (16384, False)):
            ids = torch.rand((tokens, 128), generator=g, device=device).topk(top_k, dim=1).indices.to(torch.int32).reshape(-1)
            order = torch.sort(ids.long(), stable=True).indices
            src2dst = torch.empty_like(ids)
            src2dst[order] = torch.arange(ids.numel(), device=device, dtype=torch.int32)
            off = torch.searchsorted(ids[order].contiguous(), torch.arange(129, device=device, dtype=torch.int32)).to(torch.int32)
            half = torch.tensor(ids.numel() // 2, device=device, dtype=torch.int32)
            offsets = (torch.maximum(off[56:129], half) if rank1 else torch.minimum(off[:73], half)).contiguous()
            start, n = (56, 72) if rank1 else (0, 72)
            count = int(offsets[-1] - offsets[0])
            res = (torch.randn((count, WIDTH), generator=g, device=device) * 0.4).to(torch.bfloat16)
            amax, w_amax, den = torch.rand(ids.numel(), generator=g, device=device) * 3 + 0.5, torch.rand(n, generator=g, device=device) + 0.5, torch.tensor([1.7], device=device)
            def old(out):
                _sorted_partial_cut[(tokens, triton.cdiv(WIDTH, 1024))](res, src2dst, offsets, ids, amax, w_amax, den, out, start, n, top_k, WIDTH, 1024, enable_fp_fusion=False)
            def new(out, x=res):
                launch(x, src2dst, offsets, ids, amax, w_amax, den, out, start, n, top_k)
            want = torch.empty((tokens, WIDTH), dtype=torch.bfloat16, device=device)
            old(want)
            torch.cuda.synchronize(device)
            for _ in range(REPEATS):
                got = torch.empty((tokens, WIDTH), dtype=torch.bfloat16, device=device).normal_()
                new(got, res + 0.0)
                if not torch.equal(got, want):
                    raise ValueError(f"{tokens} tokens, rank {int(rank1)}: differs from CUT's kernel")
            if not rank1:
                buf = torch.empty_like(want)
                times.append((tokens, gbench.graph_us(lambda: old(buf), device), gbench.graph_us(lambda: new(buf), device)))
            del res, want
            torch.cuda.empty_cache()
        _S.eq = True
        ok = all(a >= (MIN_GAIN if t > 8192 else 0.95) * b for t, a, b in times)
        why = "equal to CUT's kernel; tokens: CUT's / own us " + ", ".join(f"{t}: {a:.1f} / {b:.1f}" for t, a, b in times)
        levlog.line("SPC3", "timing", cases=[[[t], round(a, 1), round(b, 1), a >= MIN_GAIN * b] for t, a, b in times], failed="")
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:200]}"
    _S.ok, _S.why = ok, why
    levlog.line("SPC3", "verdict", ok=bool(ok), bits=_S.eq, why=why)
    say(f"SPC3 {'ON' if ok else 'OFF (CUT serves its own)'}: {why}")
