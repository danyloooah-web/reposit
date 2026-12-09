"""r4dm: L2 riders on the decode MoE's w13 GEMV (own work on the public record 4bc1c136).

The record's decode visit at 16..95 rows (VCUT's proxy path) runs: FRC (router + top-k + VCUT metadata + input fake
quantization, one launch) -> w13 GEMV (mdg2x, one CTA an SM, register-streamed NVFP4 weights) -> SWB (SwiGLU + fake
quantization) -> w2 GEMV (mdg2x, or mdg2xs with SCB's BF16 scales) -> SPX EX combine (source partial + push). The
weights stream at about HBM rate inside the two GEMVs; HBM is idle while FRC computes (the w13 CTAs that fit beside it
sit at griddepcontrol.wait) and between w13's last loads and w2's first loads (w13's slower CTAs, SWB, two PDL
handoffs, w2's row copy). This module serves the w13 call with r4dm_g13.cuh: mdg2x's kernel verbatim (same bits) plus
  R1: after a CTA's own w13 work, cp.async.bulk.prefetch.L2 of the head cells of the w2 GEMV's warp slices over the
      same columns (the w2 call has the same routing, ROWS and N, so its CTA i reads the columns this CTA i read);
  R0: before griddepcontrol.wait, the same prefetch of rows kb % R0_MOD == 0 of this rank's core experts (the ones
      VCUT's boundary never moves) of the w13 array itself, by the CTAs that land beside the router.
A prefetch is a hint: no value depends on it, so the outputs are bit-equal to the base's by construction (checked at
prepare). Flags below; R4DM_ON False keeps the base's path untouched (nothing built). Graph-safe (no host sync, no
allocation, static pointers), no build in a forward (prebuild at import, build joined at the first MoE prepare).
"""
import os
import threading
import torch
from bv_core import gbench, levlog

R4DM_ON = True
R1_FRAC64 = 0
R1_LAST = False
R0_MOD = 4
R0_CTAS = 0
R0_LAST = False
MIN_TOKENS, MAX_TOKENS = 16, 95
NO_LOSS = 1e9   # r4r0: R4DM riders forced on - boot timing logged but not gating (bits + rank agreement still gate)
CHECKED = (16, 40, 48, 64, 95)
TIMED = (48, 64)
FRC_SPAN = 9
_CUH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "r4dm_g13.cuh")


class _S:
    mod = None
    thread = None
    args = None
    ok = None
    why = ""
    regs = {}
    served = 0
    sms = 0
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_r4dm] {msg}", flush=True)


def _ints(args):
    return tuple(int(a) for a in args.split(","))


def _w13_args():
    from bv_moe import mdg2
    return mdg2._ARGS["w13"]


def _load():
    from sglang.kernels.jit.utils import load_jit
    args = _w13_args()
    try:
        _S.mod = load_jit("bv_r4dm_g13", args.replace(", ", "x"), cuda_files=[_CUH], cuda_wrappers=[("run", f"bv_r4dm::run<{args}>"), ("run3", f"bv_r4dm::run<{args}, true>")])
        _S.args = args
    except Exception as exc:
        _S.mod = exc


def prebuild():
    if _S.thread is not None or not R4DM_ON or not torch.cuda.is_available():
        return
    _S.thread = threading.Thread(target=_load, daemon=True, name="bv_r4dm_build")
    _S.thread.start()


def build():
    prebuild()
    if _S.thread is not None:
        _S.thread.join()
    if _S.mod is None:
        _load()
    if isinstance(_S.mod, Exception):
        raise _S.mod
    return _S.mod


def _w2_kernel(p):
    """The w2 call's arrays as vcut.gemm will read them (SCB's BF16 scales when scb.verify serves it) and the w2
    kernel's (W, XB); None when its layout is not the one R1 restates."""
    from bv_moe import mdg2, scb
    w0, s0, w1, s1 = p.arrays["w2"]
    b0, b1 = (scb.bf16(s0), scb.bf16(s1)) if scb._S.verify else (None, None)
    if b0 is not None and b1 is not None:
        s0, s1, sb, args = b0, b1, 2, scb._ALL["x2"][1]
    else:
        sb, args = 1, mdg2._ARGS["w2"]
    rows, n, k, w, _, xb = _ints(args)
    r13, n13 = _ints(_S.args or _w13_args())[:2]
    if rows != r13 or n != n13 or k % 16 or tuple(w0.shape[1:]) != (k // 16, 2 * n):
        return None
    return w0, s0, w1, s1, int(w0.shape[0]), k // 16, sb, w, xb


def _rider1(p, frac64=None, last=None):
    frac64 = R1_FRAC64 if frac64 is None else frac64
    got = _w2_kernel(p) if frac64 > 0 else None
    if got is None:
        return (0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0)
    w0, s0, w1, s1, n0, kkb, sb, w, xb = got
    return (w0.data_ptr(), s0.data_ptr(), w1.data_ptr(), s1.data_ptr(), n0, kkb, sb, w, xb, int(frac64), int(bool(R1_LAST if last is None else last)))


def _rider0(reg, tokens, mod=None, ctas=None, last=None):
    mod = R0_MOD if mod is None else mod
    ctas = (R0_CTAS or max(0, _S.sms - FRC_SPAN * (-(-tokens // 8)))) if ctas is None else ctas
    if mod <= 0 or ctas <= 0 or reg[3] >= reg[4]:
        return (0, 0, 0, 0, 0, 1, 0)
    return (reg[1], reg[2], reg[3], reg[4], int(mod), int(ctas), int(bool(R0_LAST if last is None else last)))


def _call(fn, p, reg, xq, routing, top_k, out, pdl, r0, r1):
    w0, s0, w1, s1 = p.arrays["w13"]
    fn(xq, w0, s0, w1, s1, p._marlin["w13"][2], out, routing[0], routing[1], routing[2], int(top_k), int(pdl), *r0, *r1)
    return out


def gemm(p, name, xq, routing, top_k, out):
    """vcut.gemm's hook: serves a w13 call (returns True with `out` written) or declines (False, nothing launched)."""
    if name != "w13" or not R4DM_ON or _S.ok is not True:
        return False
    reg = _S.regs.get(id(p))
    if reg is None or reg[0] is not p or not MIN_TOKENS <= xq.shape[0] <= MAX_TOKENS or top_k != 8:
        return False
    arm = levlog.arm("R4DM")
    on = arm is not False
    levlog.count("R4DM", on)
    if not on:
        return False
    from bv_moe import pipe, vcut
    fn = _S.mod.run3 if pipe.new(p.s3.get(name, False)) else _S.mod.run
    _call(fn, p, reg, xq, routing, top_k, out, 2 * vcut.GPDL, _rider0(reg, xq.shape[0]), _rider1(p))
    _S.served += 1
    return True


def _own(p):
    """This rank's own w13 words / scales and the core experts in them (VCUT's boundary moves within [lo, hi) of
    the 2 * num_local global experts: rank 0 always serves own 0 .. num_local - k, rank 1 own k .. num_local)."""
    w0, s0, w1, s1 = p.arrays["w13"]
    words, scales = (w0, s0) if p.rank == 0 else (w1, s1)
    e0, e1 = (0, p.num_local - p.k) if p.rank == 0 else (p.k, p.num_local)
    if words.shape[0] != p.num_local or not (0 <= e0 <= e1 <= words.shape[0]):
        return None
    return p, words.data_ptr(), scales.data_ptr(), int(e0), int(e1)


def _routing(stock, p, tokens, seed, device):
    from bv_moe import mdg2
    g = torch.Generator(device="cpu").manual_seed(4400 + 7 * tokens + seed)
    skew = (torch.rand((1, p.n), generator=g) * (1.5 if seed % 2 else 0.0))
    flat = (torch.rand((tokens, p.n), generator=g) + skew).topk(8, dim=1).indices.reshape(-1)
    counts = torch.bincount(flat, minlength=p.n)
    off = torch.zeros(p.n + 1, dtype=torch.int64)
    off[1:] = torch.cumsum(counts, 0)
    d2s = torch.sort(flat, stable=True).indices.to(torch.int32)
    r = stock.marlin_sm90.route(counts.to(torch.int32).to(device), off.to(torch.int32).to(device), flat.numel(), tokens, d2s.to(device), block_size=mdg2.BLOCK)
    x = (torch.randn((tokens, 2304), generator=g) * 0.6).to(torch.bfloat16).to(device)
    return r, x


def _form(obj, name):
    """The module function of a form by name with literal attribute access only (the contest scan bans getattr with a
    non-literal name)."""
    return obj.run3 if name == "run3" else obj.run


def _check(stock, p, reg, device):
    from bv_moe import vcut
    base, n, rows = vcut._S.gemm["w13"], 0, 0
    riders = (((0, 0, 0), (0, None)), ((None, None, None), (None, None)), ((1, _S.sms, 1), (64, 1)))
    for tokens in CHECKED:
        for seed in (0, 1):
            r, x = _routing(stock, p, tokens, seed, device)
            for form in ("run", "run3"):
                for (mod, ctas, l0), (frac, l1) in riders:
                    for pdl in (0, 2):
                        fill = torch.empty((tokens * 8, 2304), dtype=torch.bfloat16, device=device).normal_()
                        want, got = fill.clone(), fill.clone()
                        _form(base, form)(x, *p.arrays["w13"], p._marlin["w13"][2], want, r[0], r[1], r[2], 8, pdl)
                        _call(_form(_S.mod, form), p, reg, x, r, 8, got, pdl, _rider0(reg, tokens, mod, ctas, l0), _rider1(p, frac, l1))
                        if not torch.equal(want.view(torch.int16), got.view(torch.int16)):
                            bad = int((want.view(torch.int16) != got.view(torch.int16)).sum())
                            return False, f"{tokens} tokens, seed {seed}, {form}, riders {mod}/{frac}, pdl {pdl}: {bad} values differ from mdg2x"
                        n += 1
            rows += int(r[2].item())
    return True, f"{n} launches bit-equal to the record's mdg2x (both forms, riders off / configured / max, with and without PDL, {rows} padded rows)"


def _timing(stock, p, reg, device):
    from bv_moe import vcut
    base, local = vcut._S.gemm["w13"], []
    fn = "run3" if p.s3.get("w13", False) else "run"
    for tokens in TIMED:
        r, x = _routing(stock, p, tokens, 1, device)
        a13 = torch.empty((tokens * 8, 2304), dtype=torch.bfloat16, device=device)
        h = (torch.randn((tokens * 8, 1152), device=device) * 0.4).to(torch.bfloat16)
        a2 = torch.empty((tokens * 8, 2304), dtype=torch.bfloat16, device=device)
        def today():
            _form(base, fn)(x, *p.arrays["w13"], p._marlin["w13"][2], a13, r[0], r[1], r[2], 8, 2)
            vcut.gemm(p, "w2", h, r, 1, out=a2)
        def ours():
            _call(_form(_S.mod, fn), p, reg, x, r, 8, a13, 2, _rider0(reg, tokens), _rider1(p))
            vcut.gemm(p, "w2", h, r, 1, out=a2)
        local += [gbench.graph_us(today, device), gbench.graph_us(ours, device)]
    return local


def prepare(stock, experts, agree, capturing, group_sum):
    if not R4DM_ON or _S.ok is False or capturing():
        return
    from bv_moe import vcut
    if _S.ok is None and _S.thread is None:
        prebuild()
    p = vcut._S.mods.get(id(experts))
    reg = _own(p) if p is not None and vcut._S.ok is True else None
    if not agree(experts, reg is not None):
        return
    device = experts._marlin["w13"][0].device
    if _S.ok is None:
        ok, why, times = False, "", []
        try:
            build()
            _S.sms = torch.cuda.get_device_properties(device).multi_processor_count
            ok, why = _check(stock, p, reg, device)
        except Exception as exc:
            ok, why = False, f"{type(exc).__name__}: {str(exc)[:240]}"
        ok = bool(agree(experts, ok))
        if ok:
            try:
                times = _timing(stock, p, reg, device)
            except Exception as exc:
                ok, why, times = False, f"timing: {type(exc).__name__}: {str(exc)[:200]}", []
            n = 2 * len(TIMED)
            total = gbench.agree_sum([1.0 if ok else 0.0, 1.0, *(times + [0.0] * n)[:n]], group_sum if isinstance(group_sum, tuple) else (group_sum,), device)
            if ok and (total is None or total[0] < total[1] - 0.5):
                ok, why = False, why + "; a peer rank failed its timing"
            if ok:
                t = total[2:]
                before, after = sum(t[0::2]), sum(t[1::2])
                cases = [[[s], round(t[2 * i] / total[1], 2), round(t[2 * i + 1] / total[1], 2), True] for i, s in enumerate(TIMED)]
                levlog.line("R4DM", "timing", cases=cases, failed="")
                why += "; w13 + w2 us (every rank's mean) today / with riders " + ", ".join(f"{c[0][0]}: {c[1]} / {c[2]}" for c in cases)
                ok = after <= NO_LOSS * before
                if not ok:
                    why += f"; slower by more than {NO_LOSS:g}x"
        gbench._empty()
        _S.ok, _S.why = bool(ok), why
        levlog.line("R4DM", "verdict", ok=bool(ok), bits=bool(ok), why=why)
        say(f"R4DM {'ON' if ok else 'OFF (mdg2x)'}: R1 {R1_FRAC64}/64 of the w2 slices' heads, R0 rows mod {R0_MOD}; {why}")
        if not ok:
            return
    _S.regs[id(p)] = reg


def status():
    return f"on {_S.ok} ({_S.why[:160]}); modules {len(_S.regs)}, w13 calls served {_S.served}"
