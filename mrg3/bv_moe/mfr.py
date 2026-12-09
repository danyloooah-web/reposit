import os
import threading
import torch
from bv_core import gbench, levlog

MFR_ON = True
TOP_K, COLS, HIDDEN = 8, 128, 2304
MIN_TOKENS, MAX_TOKENS = 9, 128
TIMED = (16, 24, 40, 48, 64, 96, 128)
MIN_GAIN, REPEATS = 1.02, 4
# r4x19 FRONT: at 16 / 24 rows MFR's own kernel ties today's chain (its timed verdict flips between boots), but the launch
# that serves there is FRC's, 1.5x faster than both. Fixed rule: MFR claims the PIN_FRONT sizes whenever FRC is on and
# serves the rows of those bands (_pin below checks and agrees it); else the timed sizes decide, as before.
PIN_ON = True
PIN_FRONT = (16, 24)        # MFR's timed sizes: rows 9..20 and 21..32 (the nearest size, a tie goes to the smaller)
PIN_NEED = (16, 24, 40)     # FRC's timed sizes those rows read (frc.size_of): each must be among FRC's wins
PIN_ROWS = (16, 24, 32)     # the pin's own check: verify batches of 2 / 3 / 4 sequences
_CUH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mfr.cuh")


class _S:
    mod = None
    thread = None
    ok = None
    eq = False
    why = ""
    wins = ()
    pinned = ()
    counters = {}
    sms = 0
    served = 0
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_mfr] {msg}", flush=True)


def _load():
    from sglang.kernels.jit.utils import load_jit
    try:
        _S.mod = load_jit("bv_mfr", "24", cuda_files=[_CUH], cuda_wrappers=[("run", "bv_mfr::run"), ("ints", "bv_mfr::ints"), ("fit", "bv_mfr::fit")])
    except Exception as exc:
        _S.mod = exc


def prebuild():
    if _S.thread is not None or not MFR_ON or not torch.cuda.is_available():
        return
    _S.thread = threading.Thread(target=_load, daemon=True, name="bv_mfr_build")
    _S.thread.start()


def build(device):
    prebuild()
    if _S.thread is not None:
        _S.thread.join()
    if _S.mod is None:
        _load()
    if isinstance(_S.mod, Exception):
        raise _S.mod
    if int(_S.mod.fit()) < 1:
        raise ValueError("no thread block fits an SM")
    _S.sms = torch.cuda.get_device_properties(device).multi_processor_count
    if str(device) not in _S.counters:
        _S.counters[str(device)] = torch.zeros(int(_S.mod.ints()), dtype=torch.int32, device=device)


class Done:
    __slots__ = ("y", "amax")

    def __init__(self, y, amax):
        self.y, self.amax = y, amax

    def take(self):
        return self.y, self.amax


def fits(gate, x):
    w, b, one = gate.weight, gate.bias, gate._one
    return (gate.topk == TOP_K and gate.route_scale is not None and w.dtype == torch.bfloat16 and tuple(w.shape) == (COLS, HIDDEN) and w.is_contiguous() and (b is None or (b.dtype == torch.float32 and b.numel() == COLS and b.is_contiguous())) and one.dtype == torch.float32 and one.numel() == 1
            and x.dim() == 2 and x.dtype == torch.bfloat16 and x.shape[1] == HIDDEN and MIN_TOKENS <= x.shape[0] <= MAX_TOKENS and x.is_contiguous() and x.data_ptr() % 16 == 0 and 8 * (-(-x.shape[0] // 24)) <= _S.sms)


def launch(gate, x, first, n, rank, lo, hi, outside, block, pdl=True, logits=None, mod=False):
    m, dev = x.shape[0], x.device
    new = lambda *s, dtype=torch.int32: torch.empty(s, dtype=dtype, device=dev)
    blocks = -(-m * TOP_K // block) + n
    if mod is False:
        from bv_moe import frc
        mod = frc.pick(m, dev)
    if mod is None and logits is None:
        logits = new(m, COLS, dtype=torch.float32)
    kern, counters = (_S.mod, _S.counters[str(dev)]) if mod is None else mod
    ids, weights, d2s, counts, offsets, ids2 = new(m, TOP_K), new(m, TOP_K, dtype=torch.float32), new(m * TOP_K), new(n), new(n + 1), new(m, TOP_K)
    sorted_ids, expert_ids, num_padded = new(blocks * block), new(blocks), new(1)
    xq, amax = new(m, HIDDEN, dtype=torch.bfloat16), new(m, dtype=torch.float32)
    p = [0 if t is None else t.data_ptr() for t in (gate._one, logits, ids, weights, d2s, counts, offsets, sorted_ids, expert_ids, num_padded, ids2, xq, amax, counters)]
    kern.run(x, gate.weight.data_ptr(), 0 if gate.bias is None else gate.bias.data_ptr(), *p, float(gate.route_scale), int(first), int(n), int(block), int(rank), int(lo), int(hi), int(outside), int(_S.sms), int(bool(pdl)))
    return ids, weights, ids2, (d2s, counts, offsets, (sorted_ids, expert_ids, num_padded, int(block))), xq, amax


def may(gate, x):
    return MFR_ON and (_S.ok is True or (levlog.AB_ON and _S.eq)) and fits(gate, x)


def _claims(gate, x, block):
    if not may(gate, x) or block not in (8, 16, 32, 64):
        return False
    arm = levlog.arm("MFR")
    near = min(TIMED, key=lambda t: abs(t - x.shape[0]))
    on = arm is not False and ((_S.ok is True and (near in _S.wins or near in _S.pinned)) or (arm is True and _S.eq))
    levlog.count("MFR", on)
    return on


def serve(gate, p, x, block):
    if not _claims(gate, x, block):
        return None
    _, weights, ids2, meta, xq, amax = launch(gate, x, p.first_expert, p.n, p.rank, p.lo, p.hi, p.outside, block)
    _S.served += 1
    return weights, ids2, meta, Done(xq, amax)


def serve_fixed(gate, experts, x, block):
    nl, rank = int(experts.w13_weight.shape[0]), int(experts.ep_rank)
    if 2 * nl != COLS or rank not in (0, 1) or not _claims(gate, x, block):
        return None
    ids, weights, _, meta, xq, amax = launch(gate, x, rank * nl, nl, rank, nl, nl, 0, block)
    _S.served += 1
    return weights, ids, meta, Done(xq, amax)


def _rows(kind, tokens, g, device):
    x = torch.randn((tokens, HIDDEN), generator=g, device=device) * (torch.rand((tokens, 1), generator=g, device=device) * 2 + 0.1)
    if kind == 1:
        x = x[::8].repeat_interleave(8, 0)[:tokens].contiguous()
    if kind == 2:
        x = x * torch.exp(torch.randn((tokens, HIDDEN), generator=g, device=device) * 1.5)
        x[0] = 0.0
        x[1] *= 1e4
        x[2] *= 1e-6
    return x.to(torch.bfloat16)


def _flat(t):
    return (t[0], t[1], t[2], *t[3][:3], *t[3][3][:3])


def _bits(t):
    return t.view(torch.int32) if t.dtype == torch.float32 else t.view(torch.int16) if t.dtype == torch.bfloat16 else t


def _check(stock, gate, p, device):
    from bv_moe import vcut
    g, n, ng, nl = torch.Generator(device=device).manual_seed(760), 0, COLS, p.num_local
    for tokens in (9, 16, 24, 40, 48, 64, 72, 96, 128):
        for kind in (0, 1, 2):
            x = _rows(kind, tokens, g, device)
            want_l = stock.linear(x, gate.weight, out_dtype=torch.float32)
            want_q = stock.experts_sm90.fake_quantize(x)
            for block in (8, 16):
                for rank in (0, 1):
                    q = dict(rank=rank, first=0 if rank == 0 else nl - p.k, n=p.n, lo=p.lo, hi=p.hi, outside=ng - 1 if rank == 0 else 0, ng=ng)
                    ref = vcut.reference(stock, want_l[None], gate.bias, gate.route_scale, gate._one, q, block)
                    for rep in range(REPEATS):
                        noise = torch.empty(tokens * 512, dtype=torch.int32, device=device).random_()
                        del noise
                        logits = torch.empty((tokens, COLS), dtype=torch.float32, device=device)
                        got = launch(gate, x + 0, q["first"], q["n"], rank, q["lo"], q["hi"], q["outside"], block, pdl=rep % 2 == 1, logits=logits)
                        pairs = [("logits", logits, want_l), *((f"route {i}", a, b) for i, (a, b) in enumerate(zip(_flat(got), _flat(ref)))), ("values", got[4], want_q[0]), ("amax", got[5], want_q[1])]
                        bad = [name for name, a, b in pairs if not torch.equal(_bits(a.contiguous()), _bits(b.contiguous()))]
                        if bad:
                            return False, f"{tokens} tokens, kind {kind}, block {block}, rank {rank}: {', '.join(bad)} differ"
                    n += 1
            start = int(p.real.ep_rank) * nl
            from bv_moe import rfu
            for block in (8, 16):
                a = rfu.launch(want_l[None], gate.bias, gate.route_scale, gate._one, start, nl, block)
                b = launch(gate, x + 0, start, nl, int(p.real.ep_rank), nl, nl, 0, block)
                if not all(torch.equal(u, v) for u, v in zip((a[0], a[1], *a[2][:3], *a[2][3][:3]), (b[0], b[1], *b[3][:3], *b[3][3][:3]))):
                    return False, f"{tokens} tokens, kind {kind}, block {block}: the fixed split differs from RFU's"
                n += 1
    if int(_S.counters[str(device)].abs().sum().item()) != 0:
        return False, "the counters are not zero after the launches"
    return True, f"{n} cases equal to stock's chain"


def _tensors(t):
    return (*_flat(t), t[4], t[5])


def _same(a, b):
    return len(a) == len(b) and all(u.shape == v.shape and torch.equal(_bits(u.contiguous()), _bits(v.contiguous())) for u, v in zip(a, b))


def _pin(stock, gate, p, group_sum, device):
    # r4x19 FRONT (PIN_FRONT above). Every rank runs this once, right after FRC's prepare, and the verdict is rank-agreed:
    # both EP ranks must route a token with the same front. Without it nothing changes: _S.pinned stays empty.
    if not PIN_ON:
        return
    from bv_moe import frc
    ok, why, n, s = False, "", 0, None
    try:
        if not (_S.ok is True and _S.eq and frc._S.ok is True and frc._S.eq and all(t in frc._S.wins for t in PIN_NEED)):
            raise ValueError(f"MFR or FRC is off, or FRC does not serve {PIN_NEED} rows")
        if torch.cuda.is_current_stream_capturing():
            raise ValueError("under CUDA-graph capture")
        good, why = frc._check(stock, gate, p, device, launch, _rows, _flat, _bits, sizes=tuple(r for r in PIN_ROWS if r not in frc.CHECKED))
        if not good:
            raise ValueError(why)
        mine = (frc._S.mod, frc._S.counters[str(device)])
        s = gbench.stream(device)  # r4st: the device's one check stream
        s.wait_stream(torch.cuda.current_stream(device))
        g = torch.Generator(device=device).manual_seed(2019)
        with torch.cuda.stream(s):
            for rows in PIN_ROWS:
                for kind in (0, 1, 2):
                    x = _rows(kind, rows, g, device)
                    if not fits(gate, x):
                        raise ValueError(f"{rows} rows: the gate or the rows are not laid out as the launch reads")
                    run = lambda pdl=True, x=x: _tensors(launch(gate, x, p.first_expert, p.n, p.rank, p.lo, p.hi, p.outside, 8, pdl=pdl, mod=mine))
                    want = tuple(t.clone() for t in run())
                    for rep in range(REPEATS):
                        if not _same(run(rep % 2 == 1), want):
                            raise ValueError(f"{rows} rows, kind {kind}: repeat {rep} differs from the first launch")
                    s.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    graph.capture_begin(capture_error_mode="thread_local")
                    try:
                        got = run()
                    finally:
                        graph.capture_end()
                    try:
                        for rep in range(2):
                            for t in got:
                                t.zero_()
                            graph.replay()
                            s.synchronize()
                            if not _same(got, want):
                                raise ValueError(f"{rows} rows, kind {kind}: CUDA-graph replay {rep} differs from the eager launch")
                    finally:
                        del got
                        graph.reset()
                    n += 1
        if int(mine[1].abs().sum().item()) != 0:
            raise ValueError("the counters are not zero after the launches")
        ok = True
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:200]}"
    finally:
        try:
            if s is not None:
                torch.cuda.current_stream(device).wait_stream(s)
        except Exception:
            pass
    total = gbench.agree_sum([1.0 if ok else 0.0, 1.0], group_sum, device)
    if ok and (total is None or total[0] < total[1] - 0.5):
        ok, why = False, "a peer rank failed"
    _S.pinned = tuple(t for t in PIN_FRONT if t in TIMED) if ok else ()
    said = (f"MFR claims near {_S.pinned} rows whatever its own timing (FRC serves there); {n} launches at {PIN_ROWS} rows: repeats and CUDA-graph replays "
            f"bit-equal to the eager launch; at the rows FRC's list lacks: {why}") if ok else why
    levlog.line("FRONT", "verdict", ok=bool(ok), bits=bool(ok), pinned=list(_S.pinned), why=said)
    say(f"FRONT {'ON' if ok else 'OFF (the timed sizes decide)'}: {said}")


def prepare(stock, gate, experts, agree, group_sum, capturing, today):
    from bv_moe import rfu, vcut
    p = vcut._S.mods.get(id(experts))
    if _S.ok is not None or not MFR_ON or p is None or capturing():
        return
    ok, why, times, device = False, "", [], experts.w13_amax.device
    try:
        build(device)
        if not rfu._S.eq or not fits(gate, torch.zeros((16, HIDDEN), dtype=torch.bfloat16, device=device)):
            raise ValueError("RFU did not pass, or the gate is not laid out as read")
        ok, why = _check(stock, gate, p, device)
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:240]}"
    ok = bool(agree(experts, ok))
    _S.eq = ok
    if ok:
        try:
            g = torch.Generator(device=device).manual_seed(761)
            for tokens in TIMED:
                x, block = _rows(0, tokens, g, device), 8 if tokens < 96 else 16
                times += [gbench.graph_us(lambda: today(x, block, p), device), gbench.graph_us(lambda: launch(gate, x, p.first_expert, p.n, p.rank, p.lo, p.hi, p.outside, block), device)]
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
            why += "; tokens: today / one launch us (every rank's mean) " + ", ".join(f"{c[0][0]}: {c[1]} / {c[2]}" for c in cases) + f"; serves near {_S.wins}"
            levlog.line("MFR", "timing", cases=cases, failed="")
            ok = bool(_S.wins)
    _S.ok, _S.why = ok, why
    levlog.line("MFR", "verdict", ok=bool(ok), bits=_S.eq, why=why)
    say(f"MFR {'ON' if ok else 'OFF (the router, RFX and the quantization)'}: {why}")
    from bv_moe import frc
    frc.prepare(stock, gate, experts, agree, group_sum, p, bool(_S.eq), launch, _rows, _flat, _bits)
    _pin(stock, gate, p, group_sum, device)
