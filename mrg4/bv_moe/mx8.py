import os
import threading
import torch
from bv_core import gbench, levlog

MX8_ON = True
FMT = "mxfp8"
N, SHAPE = 2304, {"w13": 2304, "w2": 1152}
CANDS = {"k8": (2, 8, 4), "k16": (2, 16, 3)}
ROWS = {c: v[1] for c, v in CANDS.items()}
SIZES = (16, 24, 32, 40, 48, 64, 88, 120)
MIN_TOKENS, MAX_TOKENS = 16, 128
CHECKED = (16, 40, 64, 128)
REPEATS, MIN_GAIN, POISON = 4, 1.01, 0x7FC1
_CUH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mx8.cuh")


class _S:
    mods = {}
    threads = []
    grid = {}
    work = {}
    eq = ()
    ok = None
    why = ""
    choice = {}
    best = {}
    experts = set()
    served = failed = 0
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_mx8] {msg}", flush=True)


def _load(key):
    from sglang.kernels.jit.utils import load_jit
    c, name = key
    args = ", ".join(str(v) for v in (N, SHAPE[name], *CANDS[c]))
    try:
        _S.mods[key] = load_jit("bv_mx8", args.replace(", ", "x"), cuda_files=[_CUH], cuda_wrappers=[(f, f"bv_mx8::{f}<{args}>") for f in ("run", "prepare")])
    except Exception as exc:
        _S.mods[key] = exc


def _keys():
    return [(c, name) for c in CANDS for name in SHAPE]


def prebuild():
    if _S.threads or not MX8_ON or not torch.cuda.is_available():
        return
    for key in _keys():
        t = threading.Thread(target=_load, args=(key,), daemon=True, name="bv_mx8_build")
        _S.threads.append(t)
        t.start()


def build():
    prebuild()
    for t in _S.threads:
        t.join()
    for key in _keys():
        if key not in _S.mods:
            _load(key)


def _ready(c, device):
    for name in SHAPE:
        if isinstance(_S.mods[(c, name)], Exception):
            raise _S.mods[(c, name)]
    grid = min(int(_S.mods[(c, name)].prepare()) for name in SHAPE)
    if grid <= 0:
        raise ValueError(f"{c}: the thread block does not fit an SM")
    _S.grid[c] = grid
    _S.work[c] = (torch.empty(grid * 2048 * (ROWS[c] // 8), dtype=torch.float32, device=device), torch.zeros(grid * 2, dtype=torch.int32, device=device))


def fits(experts):
    ok = True
    for name, k in SHAPE.items():
        words, scales, gscale = experts._marlin[name]
        e = words.shape[0]
        ok &= (gscale is None and experts.output_sizes[name] == N and tuple(words.shape) == (e, k // 16, 4 * N) and words.dtype == torch.int32 and words.is_contiguous() and words.data_ptr() % 16 == 0
               and tuple(scales.shape) == (e, k // 32, N) and scales.dtype == torch.bfloat16 and scales.is_contiguous() and scales.data_ptr() % 16 == 0)
    return bool(ok)


def launch(c, marlin, name, xq, routing, top_k, out=None):
    if out is None:
        out = torch.empty((xq.shape[0] * top_k, N), dtype=torch.bfloat16, device=xq.device)
    partials, counters = _S.work[c]
    _S.mods[(c, name)].run(xq, marlin[0], marlin[1], out, routing[0], routing[1], routing[2], int(top_k), partials.data_ptr(), counters.data_ptr(), _S.grid[c], 0)
    return out


def near(tokens):
    return min(SIZES, key=lambda s: abs(s - tokens))


def pick(tokens):
    if not MX8_ON or not _S.eq or not MIN_TOKENS <= tokens <= MAX_TOKENS:
        return None
    arm = levlog.arm("MX8")
    if arm is False:
        return None
    return _S.best.get(near(tokens)) if arm is True else _S.choice.get(near(tokens)) if _S.ok is True else None


def block(fmt, tokens):
    c = pick(tokens) if fmt == FMT else None
    return None if c is None else ROWS[c]


def gemm(experts, name, xq, routing, top_k, tokens):
    c = pick(tokens)
    on = bool(c is not None and routing is not None and routing[3] == ROWS[c] and id(experts) in _S.experts and xq.dim() == 2 and xq.shape[1] == SHAPE.get(name)
              and xq.dtype == torch.bfloat16 and xq.is_contiguous() and xq.data_ptr() % 16 == 0)
    if name == "w13":
        levlog.count("MX8", on)
    if not on:
        return None
    try:
        out = launch(c, experts._marlin[name], name, xq, routing, top_k)
    except Exception as exc:
        _S.failed += 1
        say(f"MX8: a launch refused ({name}, {tokens} tokens): {type(exc).__name__}: {str(exc)[:160]}; Marlin serves it")
        return None
    _S.served += name == "w13"
    return out


def _bits(t):
    return t.contiguous().view(torch.int16)


def _poisoned(rows, device):
    out = torch.empty((rows, N), dtype=torch.bfloat16, device=device)
    out.view(torch.int16).fill_(POISON)
    return out


def _check(stock, experts, c, device):
    from bv_moe import mxb
    n = 0
    for tokens in CHECKED:
        for draw in mxb.DRAWS:
            route, run, live, x13, x2 = mxb.case(stock, experts, tokens, draw, device, inputs=True)
            table = route(ROWS[c])
            for (name, x, top), want in zip((("w13", x13, 8), ("w2", x2, 1)), run(table)):
                if not bool(torch.isfinite(want[live].float()).all()):
                    return False, f"{c} {name}: Marlin's rows are not finite"
                for rep in range(REPEATS):
                    out = launch(c, experts._marlin[name], name, x + 0, table, top, _poisoned(tokens * 8, device))
                    n += 1
                    if not torch.equal(_bits(out[live]), _bits(want[live])):
                        return False, f"{c} {name} at {tokens} tokens, draw {draw}, repeat {rep}: {int((_bits(out[live]) != _bits(want[live])).sum())} values differ from Marlin {ROWS[c]}"
                    if bool((_bits(out[~live]) != POISON).any()):
                        return False, f"{c} {name} at {tokens} tokens: rows of the other rank written"
    left = int(_S.work[c][1].abs().sum())
    return left == 0, f"{c} {n} launches equal to Marlin {ROWS[c]}" if left == 0 else f"{c}: {left} arrivals left"


def prepare(stock, experts, fmt, agree, group_sum, capturing, block_of):
    if not MX8_ON or fmt != FMT or capturing():
        return
    if _S.ok is None:
        _first(stock, experts, agree, group_sum, block_of)
    if not _S.eq:
        return
    try:
        ok = fits(experts)
    except Exception:
        ok = False
    if agree(experts, ok):
        _S.experts.add(id(experts))


def _first(stock, experts, agree, group_sum, block_of):
    device, why, local = experts._marlin["w13"][0].device, [], {c: False for c in CANDS}
    try:
        if not fits(experts):
            raise ValueError("the experts are not laid out as read")
        build()
    except Exception as exc:
        why.append(f"{type(exc).__name__}: {str(exc)[:240]}")
    else:
        for c in CANDS:
            try:
                _ready(c, device)
                local[c], said = _check(stock, experts, c, device)
                why.append(said)
            except Exception as exc:
                local[c] = False
                why.append(f"{c}: {type(exc).__name__}: {str(exc)[:240]}")
    _S.eq = tuple(c for c in CANDS if agree(experts, local[c]))
    bits, cases = bool(_S.eq), []
    if _S.eq:
        cases = _time(stock, experts, device, group_sum, block_of, why)
    _S.ok = bool(_S.choice)
    _S.why = "; ".join(why) + "; tokens (Marlin's block) Marlin / best us a visit: " + ", ".join(f"{c[0][0]} ({c[0][1]}) {c[1]}/{c[2]} {c[0][2]}{'+' if c[3] else '-'}" for c in cases)
    if not (_S.ok or (levlog.AB_ON and _S.eq)):
        _S.work.clear()
        _S.eq = ()
    gbench._empty()
    levlog.line("MX8", "timing", cases=cases, failed="")
    levlog.line("MX8", "verdict", ok=_S.ok, bits=bits, why=_S.why)
    say(f"MX8 {'ON' if _S.ok else 'OFF (Marlin)'}: {_S.why}")


def _time(stock, experts, device, group_sum, block_of, why):
    from bv_moe import mxb
    names, times, base = ("marlin", *CANDS), [], []
    for tokens in SIZES:
        row = [0.0] * len(names)
        try:
            rows = block_of(tokens) or 8
        except Exception:
            rows = 8
        base.append(rows)
        for i, c in enumerate(names):
            if c != "marlin" and c not in _S.eq:
                row[i] = 1e6
                continue
            try:
                for draw in mxb.DRAWS:
                    route, run, _, x13, x2 = mxb.case(stock, experts, tokens, draw, device, inputs=True)
                    table = route(rows if c == "marlin" else ROWS[c])
                    if c == "marlin":
                        row[i] += gbench.graph_us(lambda: run(table), device)
                    else:
                        row[i] += gbench.graph_us(lambda: (launch(c, experts._marlin["w13"], "w13", x13, table, 8), launch(c, experts._marlin["w2"], "w2", x2, table, 1)), device)
            except Exception as exc:
                row[i] = 0.0 if c == "marlin" else 1e6
                why.append(f"{tokens} {c}: {type(exc).__name__}: {str(exc)[:80]}")
        times += row
        gbench._empty()
    total = gbench.agree_sum(times + [1.0], (group_sum,), device)
    if total is None:
        why.append("no agreement on the times")
        return []
    cases, n = [], len(names)
    for i, tokens in enumerate(SIZES):
        row = dict(zip(names, total[i * n: (i + 1) * n]))
        best = min(CANDS, key=row.get)
        if not 0.0 < row[best] < 1e6:
            continue
        _S.best[tokens] = best
        take = row["marlin"] >= MIN_GAIN * row[best]
        if take:
            _S.choice[tokens] = best
        per = total[-1] * len(mxb.DRAWS)
        cases.append([[tokens, base[i], best], round(row["marlin"] / per, 1), round(row[best] / per, 1), take])
    return cases


def status():
    return f"{_S.ok} ({_S.why}), {len(_S.experts)} module(s), tokens -> candidate {_S.choice}; recorded / served calls {_S.served}, refused {_S.failed}"
