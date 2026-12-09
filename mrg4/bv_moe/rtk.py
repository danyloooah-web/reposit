import contextlib
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
from bv_core import gbench, levlog

RTK_ON = True
MIN_ROWS, TOP_K, MIN_GAIN, REPEATS = 1024, 8, 1.05, 6
SHAPES = ((8, 4),)
INTERPRET = False


class _S:
    ok = None
    eq = False
    why = ""
    shape = SHAPES[0]
    served = 0
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_rtk] {msg}", flush=True)


@triton.jit
def _key(x):
    return tl.where(x.to(tl.int32, bitcast=True) > -1, x ^ 0x80000000, ~x)


@triton.jit
def _pick2(values, slots, i: tl.constexpr):
    return tl.sum(tl.where(slots[None, :] == i, values, 0.0), 1)


@triton.jit
def _route_topk_rows(P, Bias, Logits, Ids, Weights, GlobalScale, route_scale, M, N: tl.constexpr, GROUPS: tl.constexpr, HAS_BIAS: tl.constexpr, TOPK: tl.constexpr, BM: tl.constexpr, USE_PDL: tl.constexpr):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.arange(0, N)
    ok = rows[:, None] < M
    at = rows[:, None].to(tl.int64) * N + cols[None, :]
    logits = tl.load(P + at, ok, other=0.0)
    for group in tl.static_range(1, GROUPS):
        logits = logits + tl.load(P + group * M.to(tl.int64) * N + at, ok, other=0.0)
    tl.store(Logits + at, logits, ok)
    selection = tl.div_rn(1.0, 1.0 + libdevice.exp(-logits))
    if HAS_BIAS:
        selection = selection + tl.load(Bias + cols)[None, :]
    keys = _key(selection.to(tl.uint32, bitcast=True)).to(tl.uint64) << 16
    keys = keys | (N - cols)[None, :].to(tl.uint64)
    top = tl.sort(tl.topk(keys, TOPK, dim=1), dim=1, descending=True)
    slots = tl.arange(0, TOPK)
    ids = (N - (top & 0xFFFF)).to(tl.int32)
    tl.store(Ids + rows[:, None].to(tl.int64) * TOPK + slots[None, :], ids, ok)
    tl.debug_barrier()
    sel = tl.load(Logits + rows[:, None].to(tl.int64) * N + ids, ok, other=0.0)
    log_probs = tl.minimum(sel, 0.0) - libdevice.log1p(libdevice.exp(-tl.abs(sel)))
    max_lp = tl.max(log_probs, 1)
    shifted = libdevice.exp(log_probs - max_lp[:, None])
    total = ((_pick2(shifted, slots, 0) + _pick2(shifted, slots, 2)) + (_pick2(shifted, slots, 1) + _pick2(shifted, slots, 3))) + (
        (_pick2(shifted, slots, 4) + _pick2(shifted, slots, 6)) + (_pick2(shifted, slots, 5) + _pick2(shifted, slots, 7)))
    weights = libdevice.exp(log_probs - (max_lp + libdevice.log(total))[:, None])
    weights *= route_scale
    weights *= tl.load(GlobalScale)
    tl.store(Weights + rows[:, None].to(tl.int64) * TOPK + slots[None, :], weights, ok)


def _pdl():
    if INTERPRET:
        return False
    from sglang.kernels.jit.utils import is_arch_support_pdl
    return bool(is_arch_support_pdl())


def launch(partials, bias, route_scale, global_scale, shape=None):
    groups, m, n = partials.shape
    bm, warps = shape or _S.shape
    dev, pdl = partials.device, _pdl()
    logits = torch.empty((m, n), device=dev, dtype=torch.float32)
    ids = torch.empty((m, TOP_K), device=dev, dtype=torch.int32)
    weights = torch.empty((m, TOP_K), device=dev, dtype=torch.float32)
    _route_topk_rows[(triton.cdiv(m, bm),)](partials, logits if bias is None else bias, logits, ids, weights, global_scale, float(route_scale), m, n, groups, bias is not None, TOP_K, bm, pdl,
                                            num_warps=warps, enable_fp_fusion=False, **({"launch_pdl": True} if pdl else {}))
    return logits, ids, weights


def fits(partials, bias, topk, route_scale, global_scale):
    return (topk == TOP_K and route_scale is not None and global_scale is not None and partials.dim() == 3 and partials.dtype == torch.float32 and partials.is_contiguous() and partials.shape[2] == 128
            and partials.shape[1] >= MIN_ROWS and (bias is None or (bias.dtype == torch.float32 and bias.is_contiguous() and bias.numel() == 128)))


@contextlib.contextmanager
def routed(stock):
    if not (RTK_ON and (_S.ok is True or (levlog.AB_ON and _S.eq))):
        yield
        return
    real = stock.route_topk
    def route_topk(partials, bias, topk, route_scale=None, global_scale=None):
        if fits(partials, bias, topk, route_scale, global_scale):
            arm = levlog.arm("RTK")
            on = arm is not False and (_S.ok is True or (arm is True and _S.eq))
            levlog.count("RTK", on)
            if on:
                _S.served += 1
                return launch(partials, bias, route_scale, global_scale)
        return real(partials, bias, topk, route_scale, global_scale)
    stock.route_topk = route_topk
    try:
        yield
    finally:
        stock.route_topk = real


def prepare(stock, gate, capturing):
    if _S.ok is not None or not RTK_ON or capturing():
        return
    ok, why, local = False, "", []
    try:
        dev = gate.weight.device
        g = torch.Generator(device=dev).manual_seed(491)
        for m, groups, kind in ((1024, 1, 0), (1027, 3, 0), (4096, 1, 1), (24576, 1, 0)):
            p = torch.randn((groups, m, 128), generator=g, device=dev) * 3.0
            if kind:
                p = torch.round(p * 2) / 2
            want = stock.route_topk(p, gate.bias, TOP_K, gate.route_scale, gate._one)
            for shape in SHAPES:
                for _ in range(REPEATS):
                    q = p + 0.0
                    got = launch(q, gate.bias, gate.route_scale, gate._one, shape)
                    if not (torch.equal(got[1], want[1]) and torch.equal(got[2], want[2])):
                        raise ValueError(f"{m} rows, {groups} groups, {shape}: ids / weights differ from stock's")
        _S.eq = True
        base = {}
        for m in (2048, 8192, 24576):
            p = torch.randn((1, m, 128), generator=g, device=dev) * 3.0
            base[m] = gbench.graph_us(lambda: stock.route_topk(p, gate.bias, TOP_K, gate.route_scale, gate._one), dev)
            for shape in SHAPES:
                local.append((m, shape, gbench.graph_us(lambda: launch(p, gate.bias, gate.route_scale, gate._one, shape), dev)))
        _S.shape = min(SHAPES, key=lambda s: sum(t / base[m] for m, sh, t in local if sh == s))
        best = {m: t for m, sh, t in local if sh == _S.shape}
        ok = all(base[m] >= MIN_GAIN * best[m] for m in base)
        why = f"equal to stock's; {_S.shape[0]} rows a program, {_S.shape[1]} warps; rows: stock / own us " + ", ".join(f"{m}: {base[m]:.1f} / {best[m]:.1f}" for m in base)
        levlog.line("RTK", "timing", cases=[[[m], round(base[m], 1), round(best[m], 1), base[m] >= MIN_GAIN * best[m]] for m in base], failed="")
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:200]}"
    _S.ok, _S.why = ok, why
    levlog.line("RTK", "verdict", ok=bool(ok), bits=_S.eq, why=why)
    say(f"RTK {'ON' if ok else 'OFF (stock route_topk)'} from {MIN_ROWS} rows: {why}")
