import os
import threading
import torch
from bv_core import gbench, levlog

FRC_ON = True
COLS, HIDDEN, TOP_K = 128, 2304, 8
TIMED = (16, 24, 40, 48, 56, 64, 96, 128)
CHECKED = (9, 16, 24, 40, 56, 63, 64, 72, 128)
MIN_GAIN, REPEATS, TOL = 1.02, 3, 3e-5
_CUH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "frc.cuh")


class _S:
    mod = None
    thread = None
    ok = None
    eq = False
    why = ""
    wins = ()
    counters = {}
    served = 0
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_frc] {msg}", flush=True)


def _load():
    from sglang.kernels.jit.utils import load_jit
    try:
        _S.mod = load_jit("bv_frc", "8", cuda_files=[_CUH], cuda_wrappers=[("run", "bv_frc::run"), ("ints", "bv_frc::ints"), ("fit", "bv_frc::fit")])
    except Exception as exc:
        _S.mod = exc


def prebuild():
    if _S.thread is not None or not FRC_ON or not torch.cuda.is_available():
        return
    _S.thread = threading.Thread(target=_load, daemon=True, name="bv_frc_build")
    _S.thread.start()


def build(device):
    prebuild()
    if _S.thread is not None:
        _S.thread.join()
    if _S.mod is None:
        _load()
    if isinstance(_S.mod, Exception):
        raise _S.mod
    n = int(_S.mod.fit())
    if n < 1:
        raise ValueError(f"clusters of nine the device can hold: {n}")
    if str(device) not in _S.counters:
        _S.counters[str(device)] = torch.zeros(int(_S.mod.ints()), dtype=torch.int32, device=device)
    return n


def size_of(tokens):
    return next((t for t in TIMED if t >= tokens), None)


def pick(tokens, device):
    if not FRC_ON or _S.ok is None or _S.mod is None or not tokens <= COLS:
        return None
    arm = levlog.arm("FRC")
    on = arm is not False and ((_S.ok is True and size_of(tokens) in _S.wins) or (arm is True and _S.eq))
    levlog.count("FRC", on)
    cnt = _S.counters.get(str(device)) if on else None
    if cnt is None:
        return None
    _S.served += 1
    return _S.mod, cnt


def _check(stock, gate, p, device, launch, rows, flat, bits, sizes=None):
    from bv_moe import rfu, vcut
    g, n, worst, ng, nl, mine = torch.Generator(device=device).manual_seed(1260), 0, 0.0, COLS, p.num_local, (_S.mod, _S.counters[str(device)])
    for tokens in (CHECKED if sizes is None else sizes):   # r4x19: mfr._pin checks the rows this list lacks
        for kind in (0, 1, 2):
            x = rows(kind, tokens, g, device)
            want_l, want_q = stock.linear(x, gate.weight, out_dtype=torch.float32), stock.experts_sm90.fake_quantize(x)
            for block in (8, 16):
                for rank in (0, 1):
                    q = dict(rank=rank, first=0 if rank == 0 else nl - p.k, n=p.n, lo=p.lo, hi=p.hi, outside=ng - 1 if rank == 0 else 0, ng=ng)
                    first = None
                    for rep in range(REPEATS):
                        noise = torch.empty(tokens * 512, dtype=torch.int32, device=device).random_()
                        del noise
                        logits = torch.full((tokens, COLS), float("nan"), device=device)
                        got = launch(gate, x + 0, q["first"], q["n"], rank, q["lo"], q["hi"], q["outside"], block, pdl=rep % 2 == 1, logits=logits, mod=mine)
                        first = logits if first is None else first
                        if not torch.equal(bits(logits), bits(first)):
                            return False, f"{tokens} tokens, kind {kind}, rank {rank}: repeated launches differ"
                        err = float(((logits - want_l).abs().amax(1) / want_l.abs().amax(1).clamp_min(1e-6)).max())
                        worst = max(worst, err)
                        if not err <= TOL:
                            return False, f"{tokens} tokens, kind {kind}, rank {rank}: logits off by {err:.1e} of the row's largest"
                        ref = vcut.reference(stock, logits[None], gate.bias, gate.route_scale, gate._one, q, block)
                        pairs = [*((f"route {i}", a, b) for i, (a, b) in enumerate(zip(flat(got), flat(ref)))), ("values", got[4], want_q[0]), ("amax", got[5], want_q[1])]
                        bad = [name for name, a, b in pairs if not torch.equal(bits(a.contiguous()), bits(b.contiguous()))]
                        if bad:
                            return False, f"{tokens} tokens, kind {kind}, block {block}, rank {rank}: {', '.join(bad)} differ"
                    n += 1
            start = int(p.real.ep_rank) * nl
            for block in (8, 16):
                logits = torch.full((tokens, COLS), float("nan"), device=device)
                b = launch(gate, x + 0, start, nl, int(p.real.ep_rank), nl, nl, 0, block, logits=logits, mod=mine)
                a = rfu.launch(logits[None], gate.bias, gate.route_scale, gate._one, start, nl, block)
                if not all(torch.equal(u, v) for u, v in zip((a[0], a[1], *a[2][:3], *a[2][3][:3]), (b[0], b[1], *b[3][:3], *b[3][3][:3]))):
                    return False, f"{tokens} tokens, kind {kind}, block {block}: the fixed split differs from RFU's"
                n += 1
    if int(mine[1].abs().sum().item()) != 0:
        return False, "the counters are not zero after the launches"
    return True, f"{n} cases equal to stock's chain on the launch's own logits; logits worst {worst:.1e} of a row's largest"


def prepare(stock, gate, experts, agree, group_sum, p, ok, launch, rows, flat, bits):
    if _S.ok is not None or not FRC_ON:
        return
    why, times, device, clusters = "MFR off", [], experts.w13_amax.device, 0
    try:
        if ok:
            clusters = build(device)
            ok, why = _check(stock, gate, p, device, launch, rows, flat, bits)
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:240]}"
    ok = bool(agree(experts, ok))
    _S.eq = ok
    if ok:
        try:
            g = torch.Generator(device=device).manual_seed(1261)
            for tokens in TIMED:
                x, block = rows(0, tokens, g, device), 8 if tokens < 96 else 16
                call = lambda mod: launch(gate, x, p.first_expert, p.n, p.rank, p.lo, p.hi, p.outside, block, mod=mod)
                times += [gbench.graph_us(lambda: call(None), device), gbench.graph_us(lambda: call((_S.mod, _S.counters[str(device)])), device)]
        except Exception as exc:
            ok, why = False, f"{type(exc).__name__}: {str(exc)[:200]}"
        n = 2 * len(TIMED)
        total = gbench.agree_sum([1.0 if ok else 0.0, 1.0, *(times + [0.0] * n)[:n]], group_sum, device)
        if ok and (total is None or total[0] < total[1] - 0.5):
            ok, why = False, "a peer rank failed"
        if ok:
            t = total[2:]
            cases = [[[s], round(t[2 * i] / total[1], 2), round(t[2 * i + 1] / total[1], 2), t[2 * i] >= MIN_GAIN * t[2 * i + 1]] for i, s in enumerate(TIMED)]
            _S.wins = tuple(c[0][0] for c in cases if c[3])
            why += f"; {clusters} clusters of nine; tokens: MFR / FRC us (every rank's mean) " + ", ".join(f"{c[0][0]}: {c[1]} / {c[2]}" for c in cases) + f"; serves to {_S.wins}"
            levlog.line("FRC", "timing", cases=cases, failed="")
            ok = bool(_S.wins)
    _S.ok, _S.why = bool(ok), why
    levlog.line("FRC", "verdict", ok=bool(ok), bits=_S.eq, why=why)
    say(f"FRC {'ON' if ok else 'OFF (MFR)'}: {why}")


def status():
    return f"on {_S.ok} ({_S.why[:120]}); calls recorded / served {_S.served}"
