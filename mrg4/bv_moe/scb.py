import os
import threading
import torch
from bv_core import gbench, levlog
from bv_moe import mdg2, mdg3, mxb, pipe, vcut

SCB_ON = True
WHICH = ("w2",)
LAYERS = range(6, 18)
MIN_FREE_GIB = 4.0
MIN_GAIN, MAX_ROW, MEAN_ROW, REPEATS = 1.01, 3e-3, 2e-4, 4
_ALL = {"x13": ("mdg2xs", "8, 2304, 2304, 24, 3, 2"), "x2": ("mdg2xs", "8, 2304, 1152, 24, 3, 2"), "p13": ("mdg3s", "16, 2304, 2304, 20, 3, 2"), "p2": ("mdg3s", "16, 2304, 1152, 20, 3, 2")}
_ARGS = {k: v for k, v in _ALL.items() if "w" + k[1:] in WHICH}
_DIR = os.path.dirname(os.path.abspath(__file__))


class _S:
    mods = {}
    threads = []
    ok = None
    verify = False
    prefill = False
    why = ""
    arrays = {}
    bytes = 0
    served = 0
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_scb] {msg}", flush=True)


def _load(name):
    from sglang.kernels.jit.utils import load_jit
    f, args = _ARGS[name]
    try:
        _S.mods[name] = load_jit(f"bv_{f}", args.replace(", ", "x"), cuda_files=[os.path.join(_DIR, f"{f}.cuh")], cuda_wrappers=[("run", f"bv_{f}::run<{args}>")] + ([("run3", f"bv_{f}::run<{args}, true>")] if f == "mdg2xs" else []))
    except Exception as exc:
        _S.mods[name] = exc


def prebuild():
    if _S.threads or not SCB_ON or not torch.cuda.is_available():
        return
    for name in _ARGS:
        t = threading.Thread(target=_load, args=(name,), daemon=True, name="bv_scb_build")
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


def decode(scales):
    e, kb, n = scales.shape
    out = torch.empty((e, kb, n), dtype=torch.bfloat16, device=scales.device)
    order = torch.tensor([0, 2, 1, 3, 4, 6, 5, 7], device=scales.device)
    for i in range(e):
        v = scales[i].view(torch.uint8).view(kb, n // 8, 8)[..., order].to(torch.int32)
        out[i].view(torch.int16).copy_((((v & 0x80) << 7) | ((v & 0x7F) << 4)).to(torch.int16).view(kb, n))
    return out


def bf16(scales):
    got = _S.arrays.get(scales.data_ptr())
    return got[1] if got is not None and got[0] is scales else None


def _make(tensors):
    for t in tensors:
        if bf16(t) is None:
            b = decode(t)
            _S.arrays[t.data_ptr()] = (t, b)
            _S.bytes += b.numel() * 2


def verify(p, name, xq, routing, top_k, out):
    if not _S.verify:
        return None
    w0, s0, w1, s1 = p.arrays[name]
    b0, b1 = bf16(s0), bf16(s1)
    if b0 is None or b1 is None:
        return None
    _S.served += name == WHICH[0]
    _run_x(name, w0, b0, w1, b1, p._marlin[name][2], xq, routing, top_k, out)
    return out


def _run_x(name, w0, b0, w1, b1, gscale, xq, routing, top_k, out, prepare_only=0):
    m = _S.mods["x13" if name == "w13" else "x2"]
    if prepare_only:
        m.run3(xq, w0, b0, w1, b1, gscale, out, routing[0], routing[1], routing[2], int(top_k), 1)
    fn = m.run3 if not prepare_only and pipe.new(True) else m.run
    fn(xq, w0, b0, w1, b1, gscale, out, routing[0], routing[1], routing[2], int(top_k), 1 if prepare_only else 2 * vcut.GPDL)
    return out


def prefill(marlin, name, xq, routing, top_k, out):
    if not _S.prefill:
        return None
    b = bf16(marlin[1])
    if b is None:
        return None
    return _run_p(name, marlin, b, xq, routing, top_k, out)


def _run_p(name, marlin, b, xq, routing, top_k, out, prepare_only=0):
    _S.mods["p13" if name == "w13" else "p2"].run(xq, marlin[0], b, marlin[2].view(-1), out, routing[0], routing[1], routing[2], int(top_k), int(prepare_only))
    return out


def _table(stock, p, tokens, block, seed, device, n):
    flat = mxb.flat_ids(tokens, p.num_global_experts, seed, device).to(torch.int64)
    first = p.first_expert if n == p.n else p.rank * p.num_local
    counts = torch.bincount(flat, minlength=p.num_global_experts).to(torch.int32)
    d2s = torch.sort(flat, stable=True).indices.to(torch.int32)
    off = torch.zeros(p.num_global_experts + 1, dtype=torch.int32, device=device)
    off[1:] = torch.cumsum(counts, 0)
    r = stock.marlin_sm90.route(counts[first: first + n].contiguous(), off[first: first + n + 1].contiguous(), flat.numel(), tokens, d2s, block_size=block)
    g = torch.Generator(device=device).manual_seed(640 + tokens + seed)
    return r, (flat >= first) & (flat < first + n), {"w13": ((torch.randn((tokens, 2304), generator=g, device=device) * 0.6).to(torch.bfloat16), 8), "w2": ((torch.randn((tokens * 8, 1152), generator=g, device=device) * 0.4).to(torch.bfloat16), 1)}


def _pick(xs):
    return [(n, v) for n, v in xs.items() if n in WHICH]


def _check(stock, p, device):
    real, same, differ, total, worst, mean = p.real, True, 0, 0, 0.0, 0.0
    for tokens in (16, 40, 64, 95):
        for seed in (1, 2):
            r, live, xs = _table(stock, p, tokens, mdg2.BLOCK, seed, device, p.n)
            for name, (x, top) in _pick(xs):
                w0, s0, w1, s1 = p.arrays[name]
                want = vcut.gemm(p, name, x, r, top)[live]
                for _ in range(REPEATS):
                    out = torch.empty((x.shape[0] * top, 2304), dtype=torch.bfloat16, device=device).normal_()
                    same &= torch.equal(_run_x(name, w0, bf16(s0), w1, bf16(s1), p._marlin[name][2], x, r, top, out)[live].view(torch.int16), want.view(torch.int16))
    steady = True
    for tokens in (96, 320, 575):
        for seed in (3, 4):
            r, live, xs = _table(stock, p, tokens, mdg3.BLOCK, seed, device, p.num_local)
            for name, (x, top) in _pick(xs):
                m = real._marlin[name]
                want, first = mdg3.launch(m, name, x, r, top)[live].float(), None
                for _ in range(REPEATS):
                    out = torch.empty((x.shape[0] * top, 2304), dtype=torch.bfloat16, device=device).normal_()
                    got = _run_p(name, m, bf16(m[1]), x, r, top, out)[live]
                    first = got if first is None else first
                    steady &= torch.equal(got, first)
                rel = (first.float() - want).norm(dim=-1) / want.norm(dim=-1).clamp_min(1e-12)
                differ, total, worst, mean = differ + int((first.float() != want).sum()), total + want.numel(), max(worst, float(rel.max())), max(mean, float(rel.mean()))
    return same, steady and worst <= MAX_ROW and mean <= MEAN_ROW, f"MDG2X's bits {'equal' if same else 'DIFFER'}; MDG3's rows: {differ} of {total} values differ, worst {worst:.1e} (tol {MAX_ROW:g}), mean {mean:.1e} (tol {MEAN_ROW:g}){'' if steady else ', repeats DIFFER'}"


def prepare(stock, experts, order, agree, group_sum, capturing):
    p = vcut._S.mods.get(id(experts))
    if not SCB_ON or capturing() or order not in LAYERS or _S.ok is False or vcut._S.ok is not True:
        return
    ok, why = p is not None, "no VCUT proxy"
    if ok:
        try:
            device = experts._marlin["w13"][0].device
            if _S.ok is None:
                build()
            free = torch.cuda.mem_get_info(device)[0] / 2 ** 30
            if free < MIN_FREE_GIB:
                raise ValueError(f"free {free:.1f} GiB")
            for name in WHICH:
                _, s0, _, s1 = p.arrays[name]
                _make((s0, s1))
        except Exception as exc:
            ok, why = False, f"{type(exc).__name__}: {str(exc)[:200]}"
    ok = bool(agree(experts, ok))
    if _S.ok is None:
        _prepare_first(stock, experts, p, ok, why, agree, group_sum)
    elif not ok:
        for name in WHICH:
            if p is not None:
                for t in (p.arrays[name][1], p.arrays[name][3]):
                    got = _S.arrays.pop(t.data_ptr(), None)
                    _S.bytes -= got[1].numel() * 2 if got is not None else 0
    if order == LAYERS[-1] and _S.ok:
        say(f"SCB: {_S.bytes / 2 ** 30:.2f} GiB of BF16 scales")


def _prepare_first(stock, experts, p, ok, why, agree, group_sum):
    same = rows = False
    if ok:
        try:
            device = experts._marlin["w13"][0].device
            one = torch.zeros(16, dtype=torch.int32, device=device)
            for name, k, top in (("w13", 2304, 8), ("w2", 1152, 1)):
                if name not in WHICH:
                    continue
                w0, s0, w1, s1 = p.arrays[name]
                x = torch.zeros((16, k), dtype=torch.bfloat16, device=device)
                out = torch.empty((16 * top, 2304), dtype=torch.bfloat16, device=device)
                _run_x(name, w0, bf16(s0), w1, bf16(s1), p._marlin[name][2], x, (one, one[:1], one[:1]), top, out, 1)
                _run_p(name, experts._marlin[name], bf16(experts._marlin[name][1]), x, (one, one[:1], one[:1]), top, out, 1)
            same, rows, why = _check(stock, p, device)
        except Exception as exc:
            same = rows = False
            why = f"{type(exc).__name__}: {str(exc)[:200]}"
    same, rows = bool(agree(experts, same)), bool(agree(experts, rows))
    times, cases = [], []
    sizes = [("verify", 40), ("verify", 64), ("prefill", 192), ("prefill", 448)]
    if same or rows:
        for kind, tokens in sizes:
            a = b = 0.0
            try:
                v = kind == "verify"
                r, _, xs = _table(stock, p, tokens, mdg2.BLOCK if v else mdg3.BLOCK, 5, device, p.n if v else p.num_local)
                bufs = {n: torch.empty((x.shape[0] * top, 2304), dtype=torch.bfloat16, device=device) for n, (x, top) in _pick(xs)}
                if v:
                    a = gbench.graph_us(lambda: [vcut.gemm(p, n, x, r, top, out=bufs[n]) for n, (x, top) in _pick(xs)], device)
                    b = gbench.graph_us(lambda: [_run_x(n, p.arrays[n][0], bf16(p.arrays[n][1]), p.arrays[n][2], bf16(p.arrays[n][3]), p._marlin[n][2], x, r, top, bufs[n]) for n, (x, top) in _pick(xs)], device)
                else:
                    m = experts._marlin
                    a = gbench.graph_us(lambda: [mdg3.launch(m[n], n, x, r, top, bufs[n]) for n, (x, top) in _pick(xs)], device)
                    b = gbench.graph_us(lambda: [_run_p(n, m[n], bf16(m[n][1]), x, r, top, bufs[n]) for n, (x, top) in _pick(xs)], device)
            except Exception as exc:
                a, b, why = 0.0, 1e6, why + f"; {kind} {tokens}: {type(exc).__name__}"
            times += [a, b]
        gbench._empty()
        t = gbench.agree_sum(times, (group_sum,), experts._marlin["w13"][0].device)
        if t is not None:
            for i, (kind, tokens) in enumerate(sizes):
                cases.append([[kind, tokens], round(t[2 * i] / 2, 1), round(t[2 * i + 1] / 2, 1), bool(t[2 * i] >= MIN_GAIN * t[2 * i + 1] > 0)])
            win = lambda kind: sum(c[1] for c in cases if c[0][0] == kind) >= MIN_GAIN * sum(c[2] for c in cases if c[0][0] == kind)
            _S.verify, _S.prefill = same and win("verify"), rows and win("prefill")
    _S.ok = _S.verify or _S.prefill
    _S.why = why + "; bytes / BF16 us " + ", ".join(f"{c[0][0]} {c[0][1]}: {c[1]} / {c[2]}" for c in cases) + f"; serves verify {_S.verify}, prefill {_S.prefill}"
    if not _S.ok:
        _S.arrays.clear()
        _S.bytes = 0
    levlog.line("SCB", "timing", cases=cases, failed="")
    levlog.line("SCB", "verdict", ok=bool(_S.ok), bits=bool(same), why=_S.why)
    say(f"SCB {'ON' if _S.ok else 'OFF (byte scales)'}: {_S.why}")
