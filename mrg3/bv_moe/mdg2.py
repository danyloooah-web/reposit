import os
import threading
import torch
from bv_core import gbench, levlog

MDG2_ON = True
BLOCK, MIN_TOKENS, MAX_TOKENS = 8, 16, 95
TIMED = (16, 40, 64, 88)
MIN_GAIN, MAX_FRACTION, MAX_ROW, MEAN_ROW, REPEATS = 1.02, 2e-3, 3e-3, 2e-4, 6
_CUH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mdg2.cuh")
_ARGS = {"w13": "8, 2304, 2304, 24, 4, 2", "w2": "8, 2304, 1152, 24, 4, 2"}
_SHAPE = {"w13": (2304, 2304), "w2": (2304, 1152)}


class _S:
    mod = None
    mods = {}
    threads = []
    ok = None
    eq = False
    why = ""
    wins = ()
    layouts = {}
    served = 0
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_mdg2] {msg}", flush=True)


def _load(name):
    from sglang.kernels.jit.utils import load_jit
    try:
        _S.mods[name] = load_jit("bv_mdg2", _ARGS[name].replace(", ", "x"), cuda_files=[_CUH], cuda_wrappers=[("run", f"bv_mdg2::run<{_ARGS[name]}>")])
    except Exception as exc:
        _S.mods[name] = exc


def prebuild():
    if _S.threads or not MDG2_ON or not torch.cuda.is_available():
        return
    for name in _ARGS:
        t = threading.Thread(target=_load, args=(name,), daemon=True, name="bv_mdg2_build")
        _S.threads.append(t)
        t.start()


def build():
    prebuild()
    for t in _S.threads:
        t.join()
    for name in _ARGS:
        if name not in _S.mods:
            _load(name)
        if isinstance(_S.mods[name], Exception):
            raise _S.mods[name]
    _S.mod = _S.mods
    return _S.mod


def layout(module):
    key = id(module)
    if key not in _S.layouts:
        ok = True
        for name, (n, k) in _SHAPE.items():
            words, scales, gscale = module._marlin[name]
            e = words.shape[0]
            ok &= (gscale is not None and module.output_sizes[name] == n and tuple(words.shape) == (e, k // 16, 2 * n) and words.dtype == torch.int32 and words.is_contiguous() and words.data_ptr() % 16 == 0
                   and tuple(scales.shape) == (e, k // 16, n) and scales.dtype == torch.float8_e4m3fn and scales.is_contiguous() and scales.data_ptr() % 16 == 0
                   and gscale.dtype == torch.bfloat16 and gscale.numel() == e and gscale.is_contiguous())
        _S.layouts[key] = bool(ok)
    return _S.layouts[key]


def launch(module, name, xq, routing, top_k, out=None, prepare_only=0):
    weight, scales, gscale = module._marlin[name]
    sorted_ids, expert_ids, num_padded, _ = routing
    out = torch.empty((xq.shape[0] * top_k, _SHAPE[name][0]), dtype=torch.bfloat16, device=xq.device) if out is None else out
    _S.mod[name].run(xq, weight, scales, gscale.view(-1), out, sorted_ids, expert_ids, num_padded, int(top_k), int(prepare_only))
    return out


def takes(tokens):
    return min(TIMED, key=lambda t: abs(t - tokens)) in _S.wins


def serves(module, fmt, tokens, routing):
    if not (MDG2_ON and _S.mod is not None and fmt == "nvfp4" and MIN_TOKENS <= tokens <= MAX_TOKENS and routing is not None and routing[3] == BLOCK):
        return False
    arm = levlog.arm("MDG2")
    return arm is not False and ((_S.ok is True and takes(tokens)) or (arm is True and _S.eq)) and layout(module)


def gemm(module, name, xq, routing, top_k):
    _S.served += name == "w13"
    return launch(module, name, xq, routing, top_k)


def _routings(tokens, num_local, num_global, rank, device, top_k=8):
    g = torch.Generator(device="cpu").manual_seed(4900 + tokens)
    for skew in (0.0, 0.7):
        yield (torch.rand((tokens, num_global), generator=g) + skew * torch.rand((1, num_global), generator=g)).topk(top_k, dim=1).indices.to(torch.int32).to(device).reshape(-1)


def _cases(module, stock, tokens):
    m90, device = stock.marlin_sm90, module._marlin["w13"][0].device
    nl, ng = module._marlin["w13"][0].shape[0], int(module.num_global_experts)
    start = int(module.ep_rank) * nl
    g = torch.Generator(device=device).manual_seed(49 + tokens)
    for flat in _routings(tokens, nl, ng, start, device):
        _, d2s, _, counts, offsets, *_ = stock.route_metadata(flat, torch.ones(flat.numel(), device=device), start, nl, ng)
        routing = m90.route(counts, offsets, flat.numel(), tokens, d2s, block_size=BLOCK)
        live = (flat >= start) & (flat < start + nl)
        yield routing, live, (torch.randn((tokens, 2304), generator=g, device=device) * 0.6).to(torch.bfloat16), (torch.randn((tokens * 8, 1152), generator=g, device=device) * 0.4).to(torch.bfloat16)


def check(module, stock):
    m90, differ, total, worst, means = stock.marlin_sm90, 0, 0, 0.0, []
    for tokens in (16, 24, 40, 64, 88):
        for routing, live, x13, x2 in _cases(module, stock, tokens):
            for name, x, top in (("w13", x13, 8), ("w2", x2, 1)):
                n = module.output_sizes[name]
                want = m90.gemm(x, module._marlin[name], n, routing, top)[live]
                first = launch(module, name, x, routing, top)[live]
                rel = (first.float() - want.float()).norm(dim=-1) / want.float().norm(dim=-1).clamp_min(1e-12)
                differ, total, worst = differ + int((first != want).sum()), total + want.numel(), max(worst, float(rel.max()) if rel.numel() else 0.0)
                means.append(float(rel.mean()) if rel.numel() else 0.0)
                runs = []
                for _ in range(REPEATS):
                    buf = torch.empty((tokens * 8, n), dtype=torch.bfloat16, device=x.device).normal_()
                    runs.append(launch(module, name, x, routing, top, out=buf))
                if not all(torch.equal(r[live], first) for r in runs):
                    return False, f"{name} at {tokens} tokens: repeated launches differ"
    frac = differ / max(total, 1)
    ok = frac <= MAX_FRACTION and worst <= MAX_ROW and max(means) <= MEAN_ROW
    return ok, f"{differ} of {total} values differ from Marlin's ({frac:.1e}, tol {MAX_FRACTION:g}), row rel err worst {worst:.1e} (tol {MAX_ROW:g}), mean {max(means):.1e} (tol {MEAN_ROW:g}); {REPEATS} repeats bit-identical"


def prepare(module, stock, agree, capturing, timer):
    if _S.ok is not None or not MDG2_ON or capturing():
        return
    ok, why, local = False, "", []
    try:
        build()
        if not layout(module):
            why = "the experts' layout is not the one read"
        else:
            for name, x in (("w13", torch.zeros((16, 2304), dtype=torch.bfloat16, device=module._marlin["w13"][0].device)), ("w2", torch.zeros((128, 1152), dtype=torch.bfloat16, device=module._marlin["w13"][0].device))):
                one = torch.zeros(8, dtype=torch.int32, device=x.device)
                launch(module, name, x, (one, one[:1], one[:1], BLOCK), 8 if name == "w13" else 1, prepare_only=1)
            ok, why = check(module, stock)
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:240]}"
    ok = agree(module, ok)
    _S.eq = bool(ok)
    if ok:
        m90 = stock.marlin_sm90
        for tokens in TIMED:
            try:
                routing, _, x13, x2 = next(iter(_cases(module, stock, tokens)))
                def marlin():
                    m90.gemm(x13, module._marlin["w13"], 2304, routing, 8)
                    m90.gemm(x2, module._marlin["w2"], 2304, routing, 1)
                def impl():
                    launch(module, "w13", x13, routing, 8)
                    launch(module, "w2", x2, routing, 1)
                local.append((tokens, timer(marlin, x13.device), timer(impl, x13.device)))
            except Exception as exc:
                local.append((tokens, 0.0, 1e6))
                why += f"; {tokens}: {type(exc).__name__}: {str(exc)[:80]}"
        wins = []
        for tokens, a, b in local:
            if agree(module, a >= MIN_GAIN * b):
                wins.append(tokens)
        _S.wins = tuple(wins)
        why += "; tokens: Marlin / own us (w13 + w2, cold L2) " + ", ".join(f"{t}: {a:.1f} / {b:.1f}" for t, a, b in local) + f"; serves near {_S.wins}"
        levlog.line("MDG2", "timing", cases=[[[t], round(a, 1), round(b, 1), t in _S.wins] for t, a, b in local], failed="")
        ok = bool(_S.wins)
    _S.ok, _S.why = ok, why
    levlog.line("MDG2", "verdict", ok=bool(ok), bits=_S.eq, why=why)
    say(f"MDG2 {'ON' if ok else 'OFF (Marlin)'}: {why}")
