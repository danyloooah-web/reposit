import os
import threading
import torch
from bv_core import gbench, levlog

SWB_ON = True
MIN_TOKENS, MAX_TOKENS, WIDTH, TOP_K = 8, 256, 1152, 8
SIZES = (16, 24, 40, 64, 96, 128, 192, 256)
MIN_GAIN, REPEATS = 1.04, 4
FLOOR, FLOOR_GAIN = 40, 0.93
_CUH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "swb.cuh")


class _S:
    mods = {}
    thread = None
    ok = None
    eq = False
    why = ""
    wins = ()
    caps = None
    grid = 0
    served = 0
    off = False
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_swb] {msg}", flush=True)


def _load(pow2):
    from sglang.kernels.jit.utils import load_jit
    try:
        _S.mods[pow2] = load_jit("bv_swb", str(int(pow2)), cuda_files=[_CUH], cuda_wrappers=[("run", f"bv_swb::run<{'true' if pow2 else 'false'}>")])
    except Exception as exc:
        _S.mods[pow2] = exc


def prebuild():
    if _S.thread is not None or not SWB_ON or not torch.cuda.is_available():
        return
    _S.thread = threading.Thread(target=_load, args=(True,), daemon=True, name="bv_swb_build")
    _S.thread.start()


def _pow2(x):
    return x > 0 and float(x).hex().startswith("0x1.0000000000000p")


def _module(caps):
    if _S.thread is not None:
        _S.thread.join()
    key = _pow2(caps[0])
    if key not in _S.mods:
        _load(key)
    if isinstance(_S.mods[key], Exception):
        raise _S.mods[key]
    return _S.mods[key]


def fits(acc, ids, gammas, scales, top_k, caps):
    rows = acc.shape[0]
    x_amax, w_amax, w_den = scales
    if any(t is None for t in scales):
        return False
    return (acc.dim() == 2 and acc.dtype == torch.bfloat16 and acc.shape[1] == 2 * WIDTH and acc.is_contiguous() and acc.data_ptr() % 16 == 0 and top_k == TOP_K and rows % TOP_K == 0 and MIN_TOKENS * TOP_K <= rows <= MAX_TOKENS * TOP_K and ids.dtype == torch.int32 and ids.numel() == rows
            and ids.is_contiguous() and gammas.dtype == torch.float32 and gammas.numel() == rows and gammas.is_contiguous() and x_amax.dtype == w_amax.dtype == w_den.dtype == torch.float32 and x_amax.is_contiguous() and x_amax.numel() >= rows // TOP_K and w_amax.is_contiguous() and tuple(caps) == _S.caps)


def launch(mod, acc, ids, gammas, scales, start, num_local, caps, pdl, outs=None):
    rows = acc.shape[0]
    y, amax = outs or (torch.empty((rows, WIDTH), dtype=torch.bfloat16, device=acc.device), torch.empty(rows, dtype=torch.float32, device=acc.device))
    mod.run(acc, ids.data_ptr(), gammas.data_ptr(), scales[0].data_ptr(), scales[1].data_ptr(), scales[2].data_ptr(), y.data_ptr(), amax.data_ptr(), rows, int(start), int(num_local), float(caps[0]), float(caps[1]), _S.grid, int(bool(pdl)))
    return y, amax


def serve(acc, ids, gammas, scales, start, num_local, top_k, caps, pdl):
    if _S.off or not SWB_ON or not (_S.ok is True or (levlog.AB_ON and _S.eq)) or not fits(acc, ids, gammas, scales, top_k, caps):
        return None
    arm = levlog.arm("SWB")
    tokens = acc.shape[0] // TOP_K
    on = arm is not False and ((_S.ok is True and min(SIZES, key=lambda s: abs(s - tokens)) in _S.wins) or (arm is True and _S.eq))
    levlog.count("SWB", on)
    if not on:
        return None
    _S.served += 1
    return launch(_module(caps), acc, ids, gammas, scales, start, num_local, caps, pdl)


def _case(experts, tokens, seed):
    from bv_moe import fnv
    dev, n = experts.w13_amax.device, experts.num_global_experts
    g = torch.Generator(device=dev).manual_seed(670 + tokens + seed)
    local = experts.w13_weight.shape[0]
    start = experts.ep_rank * local
    ids = fnv._routing(tokens, n, start, local, g, dev)[0]
    acc = fnv._specials((torch.randn((tokens * TOP_K, 2 * WIDTH), generator=g, device=dev) * (3 if seed == 0 else 30)).to(torch.bfloat16))
    return acc, ids, torch.rand(tokens * TOP_K, generator=g, device=dev), (torch.rand(tokens, generator=g, device=dev) * 5 + 0.5, experts.w13_amax, experts.w13_outer_scale_denominator), start, local


def prepare(experts, capturing, agree=()):
    if _S.ok is not None or not SWB_ON or capturing():
        return
    from bv_moe import fnv
    ok, why, cases, times = False, "", [], []
    try:
        _S.off = True
        caps = (experts.gate_cap, experts.up_cap)
        dev = experts.w13_amax.device
        if experts.output_sizes["w13"] != 2 * WIDTH:
            raise ValueError(f"w13 makes {experts.output_sizes['w13']} columns")
        _S.caps, _S.grid = tuple(caps), torch.cuda.get_device_properties(dev).multi_processor_count
        mod, n = _module(caps), 0
        for tokens in (8, 40, 64, 137, 256):
            for seed in (0, 1):
                acc, ids, gam, sc, start, local = _case(experts, tokens, seed)
                if not fits(acc, ids, gam, sc, TOP_K, caps):
                    raise ValueError("the routed rows or the scales are not laid out as read")
                mine = (ids >= start) & (ids < start + local)
                for pdl in (False, True):
                    want = fnv.swiglu_fake_quantize(acc, ids, gam, sc, start, local, TOP_K, caps, num_warps=1, pdl=pdl)
                    for _ in range(REPEATS):
                        src = acc + 0
                        outs = (torch.empty_like(want[0]).normal_(), torch.empty_like(want[1]).normal_())
                        got = launch(mod, src, ids, gam, sc, start, local, caps, pdl, outs)
                        if not (torch.equal(got[0][mine].view(torch.int16), want[0][mine].view(torch.int16)) and torch.equal(got[1][mine].view(torch.int32), want[1][mine].view(torch.int32))):
                            raise ValueError(f"{tokens} tokens, pdl {pdl}: differs from the served kernel")
                    n += 1
        _S.eq = True
        for tokens in SIZES:
            acc, ids, gam, sc, start, local = _case(experts, tokens, 0)
            nw = fnv.warps("swq", acc, top_k=TOP_K, pdl=False, gammas=gam, ids=ids, caps=caps) or 1
            a = gbench.graph_us(lambda: fnv.swiglu_fake_quantize(acc, ids, gam, sc, start, local, TOP_K, caps, num_warps=nw), dev)
            b = gbench.graph_us(lambda: launch(mod, acc, ids, gam, sc, start, local, caps, False), dev)
            times += [a, b]
            gbench._empty()
        why, ok = f"{n} calls equal to the served kernel", True
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:240]}"
    finally:
        _S.off = False
    n_t = 2 * len(SIZES)
    total = gbench.agree_sum([1.0 if ok else 0.0, 1.0, *(times + [0.0] * n_t)[:n_t]], agree, experts.w13_amax.device)
    if ok and (total is None or total[0] < total[1] - 0.5):
        ok, why = False, "a peer rank refused"
    if ok:
        t = total[2:]
        cases = [[[s], round(t[2 * i] / total[1], 2), round(t[2 * i + 1] / total[1], 2), t[2 * i] >= (MIN_GAIN if s < FLOOR else FLOOR_GAIN) * t[2 * i + 1]] for i, s in enumerate(SIZES)]
        _S.wins = tuple(c[0][0] for c in cases if c[3])
        ok = bool(_S.wins)
        why += "; tokens: rows / balanced us (every rank's mean) " + ", ".join(f"{c[0][0]}: {c[1]} / {c[2]}" for c in cases) + f"; serves near {_S.wins}"
        levlog.line("SWB", "timing", cases=cases, failed="")
    _S.ok, _S.why = ok, why
    levlog.line("SWB", "verdict", ok=bool(ok), bits=_S.eq, why=why)
    say(f"SWB {'ON' if ok else 'OFF (a program a row)'}: {why}")
