import os
import threading
import torch
from bv_core import gbench, levlog

MDG3_ON = True
BLOCK, MIN_TOKENS, MAX_TOKENS = 16, 96, 575
SIZES = (96, 128, 192, 256, 320, 448)
SKEWS = (0.35, 1.0)
MIN_GAIN, MAX_FRACTION, MAX_ROW, MEAN_ROW, REPEATS = 1.02, 2e-3, 3e-3, 2e-4, 4
REAL, REAL_GAIN = (128, 192, 256, 320, 448), 0.85
_CUH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mdg3.cuh")
_ARGS = {"w13": "16, 2304, 2304, 16, 4, 2", "w2": "16, 2304, 1152, 16, 4, 2"}
_SHAPE = {"w13": (2304, 2304), "w2": (2304, 1152)}


class _S:
    mods = {}
    threads = []
    ok = None
    eq = False
    why = ""
    wins = ()
    mine = None
    served = 0
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_mdg3] {msg}", flush=True)


def _load(name):
    from sglang.kernels.jit.utils import load_jit
    try:
        _S.mods[name] = load_jit("bv_mdg3", _ARGS[name].replace(", ", "x"), cuda_files=[_CUH], cuda_wrappers=[("run", f"bv_mdg3::run<{_ARGS[name]}>"), ("run3", f"bv_mdg3::run<{_ARGS[name]}, true>")])
    except Exception as exc:
        _S.mods[name] = exc


def prebuild():
    if _S.threads or not MDG3_ON or not torch.cuda.is_available():
        return
    for name in _ARGS:
        t = threading.Thread(target=_load, args=(name,), daemon=True, name="bv_mdg3_build")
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


def fits(marlin, name):
    words, scales, gscale = marlin
    n, k = _SHAPE[name]
    e = words.shape[0]
    return (gscale is not None and tuple(words.shape) == (e, k // 16, 2 * n) and words.dtype == torch.int32 and words.is_contiguous() and words.data_ptr() % 16 == 0
            and tuple(scales.shape) == (e, k // 16, n) and scales.dtype == torch.float8_e4m3fn and scales.is_contiguous() and scales.data_ptr() % 16 == 0
            and gscale.dtype == torch.bfloat16 and gscale.numel() == e and gscale.is_contiguous())


def launch(marlin, name, xq, routing, top_k, out=None, prepare_only=0):
    weight, scales, gscale = marlin
    sorted_ids, expert_ids, num_padded = routing[:3]
    out = torch.empty((xq.shape[0] * top_k, _SHAPE[name][0]), dtype=torch.bfloat16, device=xq.device) if out is None else out
    if not prepare_only:
        from bv_moe import scb
        if scb.prefill(marlin, name, xq, routing, top_k, out) is not None:
            return out
    from bv_moe import pipe
    if prepare_only:
        _S.mods[name].run3(xq, weight, scales, gscale.view(-1), out, sorted_ids, expert_ids, num_padded, int(top_k), int(prepare_only))
    fn = _S.mods[name].run3 if not prepare_only and pipe.new3(name, scales) else _S.mods[name].run
    fn(xq, weight, scales, gscale.view(-1), out, sorted_ids, expert_ids, num_padded, int(top_k), int(prepare_only))
    return out


def near(tokens):
    return min(SIZES, key=lambda s: abs(s - tokens))


def _eligible(tokens, fmt, experts):
    return MDG3_ON and _S.ok is not None and fmt == "nvfp4" and experts == 64 and MIN_TOKENS <= tokens <= MAX_TOKENS


def would(tokens, fmt, experts):
    if not _eligible(tokens, fmt, experts):
        return False
    arm = levlog.arm("MDG3")
    return arm is not False and ((_S.ok is True and near(tokens) in _S.wins) or (arm is True and _S.eq))


def decides(tokens, fmt, experts):
    if not _eligible(tokens, fmt, experts):
        return False
    on = would(tokens, fmt, experts)
    levlog.count("MDG3", on)
    return on


def mark(routing):
    _S.mine = routing[0] if routing is not None and routing[3] == BLOCK else None
    _S.served += _S.mine is not None
    return routing


def serves(xq, marlin, out_size, routing, top_k):
    if _S.mine is None or type(routing) is not tuple or routing[0] is not _S.mine:
        return False
    name = "w13" if top_k > 1 else "w2"
    return out_size == _SHAPE[name][0] and xq.dim() == 2 and xq.shape[1] == _SHAPE[name][1] and xq.dtype == torch.bfloat16 and xq.is_contiguous() and xq.data_ptr() % 16 == 0 and fits(marlin, name)


def gemm(xq, marlin, out_size, routing, top_k):
    return launch(marlin, "w13" if top_k > 1 else "w2", xq, routing, top_k)


def prepare(stock, module, fmt, agree, group_sum, capturing, case, other_block):
    if _S.ok is not None or not MDG3_ON or fmt != "nvfp4" or capturing():
        return
    ok, why, times, differ, total, worst, mean = False, "", [], 0, 0, 0.0, 0.0
    device = module._marlin["w13"][0].device
    both = lambda x13, x2, r, outs=(None, None): (launch(module._marlin["w13"], "w13", x13, r, 8, outs[0]), launch(module._marlin["w2"], "w2", x2, r, 1, outs[1]))
    try:
        build()
        if not (fits(module._marlin["w13"], "w13") and fits(module._marlin["w2"], "w2")):
            raise ValueError("the experts' layout is not the one read")
        one = torch.zeros(BLOCK, dtype=torch.int32, device=device)
        launch(module._marlin["w13"], "w13", torch.zeros((16, 2304), dtype=torch.bfloat16, device=device), (one, one[:1], one[:1], BLOCK), 8, prepare_only=1)
        launch(module._marlin["w2"], "w2", torch.zeros((128, 1152), dtype=torch.bfloat16, device=device), (one, one[:1], one[:1], BLOCK), 1, prepare_only=1)
        for tokens in (96, 320, 1024):
            for skew in SKEWS:
                route, run, live, x13, x2 = case(stock, module, tokens, skew, device, inputs=True)
                r = route(BLOCK)
                want, got = [x[live] for x in run(r)], both(x13, x2, r)
                for a, b in zip([x[live] for x in got], want):
                    rel = (a.float() - b.float()).norm(dim=-1) / b.float().norm(dim=-1).clamp_min(1e-12)
                    differ, total, worst, mean = differ + int((a != b).sum()), total + b.numel(), max(worst, float(rel.max())), max(mean, float(rel.mean()))
                first = [x[live] for x in got]
                for _ in range(REPEATS):
                    outs = [torch.empty_like(x).normal_() for x in got]
                    both(x13, x2, r, outs)
                    if not all(torch.equal(x[live], f) for x, f in zip(outs, first)):
                        raise ValueError(f"{tokens} tokens: repeated launches differ")
        ok = differ <= MAX_FRACTION * max(total, 1) and worst <= MAX_ROW and mean <= MEAN_ROW
        why = f"{differ} of {total} values differ from Marlin's, row rel err worst {worst:.1e} (tol {MAX_ROW:g}), mean {mean:.1e} (tol {MEAN_ROW:g}); {REPEATS} repeats bit-identical"
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:240]}"
    ok = bool(agree(module, ok))
    _S.eq = ok
    if ok:
        from bv_moe import pipe
        pipe.prepare3(_S.mods.get("w13"), getattr(module, "_marlin", {}).get("w13"), lambda tokens: case(stock, module, tokens, SKEWS[0], device, inputs=True), BLOCK)
    cases, wins = [], []
    if ok:
        for tokens in SIZES:
            a = b = 0.0
            try:
                for skew in SKEWS:
                    route, run, _, x13, x2 = case(stock, module, tokens, skew, device, inputs=True)
                    r0, r1 = route(other_block(tokens)), route(BLOCK)
                    a += gbench.graph_us(lambda: run(r0), device)
                    b += gbench.graph_us(lambda: both(x13, x2, r1), device)
            except Exception as exc:
                a, b, why = 0.0, 1e6, why + f"; {tokens}: {type(exc).__name__}"
            times += [a, b]
            gbench._empty()
        t = gbench.agree_sum(times, (group_sum,), device)
        if t is not None:
            for i, tokens in enumerate(SIZES):
                take = t[2 * i] >= (REAL_GAIN if tokens in REAL else MIN_GAIN) * t[2 * i + 1] > 0
                wins += [tokens] if take else []
                cases.append([[tokens], round(t[2 * i] / 2 / len(SKEWS), 1), round(t[2 * i + 1] / 2 / len(SKEWS), 1), take])
        else:
            why += "; no agreement"
    _S.wins = tuple(wins)
    _S.ok, _S.why = bool(wins), why + "; tokens: Marlin / own us " + ", ".join(f"{c[0][0]}: {c[1]} / {c[2]}" for c in cases) + f"; serves near {_S.wins}"
    levlog.line("MDG3", "timing", cases=cases, failed="")
    levlog.line("MDG3", "verdict", ok=_S.ok, bits=_S.eq, why=_S.why)
    say(f"MDG3 {'ON' if _S.ok else 'OFF (Marlin)'}: {_S.why}")
