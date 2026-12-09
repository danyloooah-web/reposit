import os
import threading
import torch
from bv_core import cmn, gbench, levlog

CMC_ON = True
WIDTH, RANK, MAX_ROWS = 2304, 64, 256
CUTS = (8, 16, 24)
SIZES = (8, 16, 24, 32, 40, 48, 56, 64, 72, 96, 128, 192, 256)
LAYOUTS = ((3, True), (3, False), (1, True))
CHECKED = (8, 24, 40, 63, 64, 100, 256)
TOL, MEAN_TOL, MIN_GAIN, REPEATS, BIG = 6e-3, 3e-4, 1.02, 6, 1e6
_CUH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cmc.cuh")


class _S:
    mod = None
    run = {}
    thread = None
    ok = None
    eq = False
    why = ""
    take = {}
    best = {}
    served = 0
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_cmc] {msg}", flush=True)


def _load():
    from sglang.kernels.jit.utils import load_jit
    try:
        _S.mod = load_jit("bv_cmc", "1", cuda_files=[_CUH], cuda_wrappers=[(f"{n}{c}", f"bv_cmc::{n}<{c}>") for n in ("run", "clusters") for c in CUTS])
    except Exception as exc:
        _S.mod = exc


def prebuild():
    if _S.thread is not None or not CMC_ON or not torch.cuda.is_available():
        return
    _S.thread = threading.Thread(target=_load, daemon=True, name="bv_cmc_build")
    _S.thread.start()


def build():
    prebuild()
    if _S.thread is not None:
        _S.thread.join()
    if _S.mod is None:
        _load()
    if isinstance(_S.mod, Exception):
        raise _S.mod
    m = _S.mod
    _S.run = {8: m.run8, 16: m.run16, 24: m.run24}
    n = {8: int(m.clusters8()), 16: int(m.clusters16()), 24: int(m.clusters24())}
    if min(n.values()) < 1:
        raise ValueError(f"clusters of nine the device can hold: {n}")
    return n


def size_of(rows):
    return next((s for s in SIZES if s >= rows), None)


def fits(rows, num, down, gain, forget):
    return (0 < rows <= MAX_ROWS and num in (1, 3) and tuple(down.shape) == (num, RANK, 2 * WIDTH) and tuple(gain.shape) == tuple(forget.shape) == (num, WIDTH, RANK)
            and all(t.dtype is torch.bfloat16 and t.is_contiguous() and t.data_ptr() % 16 == 0 for t in (down, gain, forget)))


def launch(cut, dest, message, normed, down, gain, forget, norms, out=None, pdl=True):
    num, rows = normed.shape[:2]
    out = torch.empty((num, rows, WIDTH), dtype=torch.bfloat16, device=normed.device) if out is None else out
    w = [n.weight.data_ptr() for n in norms] + [0, 0]
    _S.run[cut](normed, down.data_ptr(), gain.data_ptr(), forget.data_ptr(), dest.data_ptr(), 0 if dest.shape[0] == 1 else rows * WIDTH, message.data_ptr(), w[0], w[1], w[2], out.data_ptr(), float(norms[0].eps), int(pdl))
    return out


def serve(layer, side, dest, message, normed, down, gain, forget):
    if not CMC_ON or _S.ok is None or _S.mod is None:
        return None
    num, rows = normed.shape[:2]
    arm = levlog.arm("CMC")
    key = (size_of(rows), num, dest.shape[0] == 1)
    cut = None if arm is False else _S.take.get(key) if _S.ok is True else None
    if arm is True and _S.eq:
        cut = _S.best.get(key)
    ok = cut is not None and fits(rows, num, down, gain, forget) and dest.shape[0] in (1, num) and tuple(dest.shape[1:]) == (rows, WIDTH) and tuple(message.shape) == (num, rows, WIDTH) and tuple(normed.shape) == (num, rows, 2 * WIDTH)
    ok = ok and all(t.is_contiguous() and t.data_ptr() % 16 == 0 for t in (dest, message, normed)) and dest.dtype == message.dtype == torch.float32 and normed.dtype == torch.bfloat16
    norms = cmn.norms_of(layer, side) if ok else None
    levlog.count("CMC", norms is not None)
    if norms is None:
        return None
    from bv_core import ard
    out = launch(cut, dest, message, normed, down, gain, forget, norms, pdl=ard._pdl())
    _S.served += 1
    return cmn.Normed(out)


def _case(weights, rows, num, shared, device, seed):
    from bv_core import ard
    from sglang.kernels.ops.layernorm.inkling2_rms_norm import rms_norm
    import triton
    g = torch.Generator(device=device).manual_seed(1250 + rows + seed)
    part = slice(0, 3) if num == 3 else slice(3, 4)
    w = tuple(x[part].contiguous() for x in weights)
    rnd = lambda n: torch.randn((n, rows, WIDTH), generator=g, device=device) * torch.exp(torch.randn((n, rows, 1), generator=g, device=device))
    d, m = rnd(1 if shared else num), rnd(num)
    ws = [(torch.rand(WIDTH, generator=g, device=device) + 0.5).to(torch.bfloat16) for _ in range(1 if shared else num)]
    norms = [cmn._Norm(ws[i % len(ws)]) for i in range(num)]
    loop, pdl = ard._loop(), ard._pdl()
    def normed():
        n = torch.empty((num, rows, 2 * WIDTH), dtype=torch.bfloat16, device=device)
        loop._controller_norm[(rows, num)](d, m, n, rows, 0 if d.shape[0] == 1 else rows * WIDTH, rows * WIDTH if num > 1 else 0, 1e-6, WIDTH, triton.next_power_of_2(WIDTH), pdl, num_warps=8, enable_fp_fusion=False,
                                           **({"launch_pdl": True} if pdl else {}))
        return n
    def stock():
        y = ard.controllers(d, 3 if num == 3 and d.shape[0] == 1 else 1, m, normed(), *w)
        out = torch.empty((num, rows, WIDTH), dtype=torch.bfloat16, device=device)
        if len(ws) == 1:
            return rms_norm(y, ws[0], 1e-6, output_dtype=torch.bfloat16, out=out)
        for i in range(num):
            rms_norm(y[i], ws[i], 1e-6, output_dtype=torch.bfloat16, out=out[i])
        return out
    def today():
        if rows <= cmn.ROWS and cmn._S.ok is True and cmn._S.take.get((cmn.near(rows), num, shared), False):
            return cmn.launch(d, m, normed(), *w, norms, None, pdl)
        return stock()
    def impl(cut, out=None):
        return launch(cut, d, m, normed(), *w, norms, out, pdl)
    return stock, today, impl


def check(weights):
    device, worst, means, n = weights[0].device, 0.0, [], 0
    if tuple(weights[0].shape[1:]) != (RANK, 2 * WIDTH):
        return False, f"controller shape {tuple(weights[0].shape)}"
    for rows in CHECKED:
        for num, shared in LAYOUTS:
            stock, _, impl = _case(weights, rows, num, shared, device, 1)
            want, first = stock(), None
            for cut in CUTS:
                for _ in range(REPEATS):
                    got = impl(cut, torch.full_like(want, float("nan")))
                    first = got.clone() if first is None else first
                    n += 1
                    if not torch.equal(got.view(torch.int16), first.view(torch.int16)):
                        return False, f"{rows} rows, {num} controllers, shared {shared}, cut {cut}: launches differ"
            rel = (first.float() - want.float()).norm(dim=-1) / want.float().norm(dim=-1).clamp_min(1e-12)
            worst, means = max(worst, float(rel.max())), means + [float(rel.mean())]
            if not (float(rel.max()) <= TOL and (means[-1] <= MEAN_TOL or rows * num < 64)):
                return False, f"{rows} rows, {num} controllers, shared {shared}: row rel err {float(rel.max()):.1e}, mean {means[-1]:.1e} (tol {TOL:g}, {MEAN_TOL:g})"
    return True, f"{n} launches: row rel err worst {worst:.1e}, mean {max(means):.1e}; the same bits whatever the cut and in repeats"


def prepare(weights, agree, capturing, agreed):
    from bv_core import ard
    if _S.ok is not None or not CMC_ON or capturing():
        return
    device, ok, why = weights[0].device, ard._S.ok is True, "" if ard._S.ok is True else "ARD off"
    try:
        if ok:
            why = f"clusters of nine: {build()}"
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:200]}"
    ok, why = agreed(ok, why, agree, device)
    if ok:
        try:
            ok, w2 = check(weights)
            why = f"{why}; {w2}" if ok else w2
        except Exception as exc:
            ok, why = False, f"{type(exc).__name__}: {str(exc)[:200]}"
        ok, why = agreed(ok, why, agree, device)
    _S.eq = bool(ok)
    if ok:
        keys = [(rows, *layout) for rows in SIZES for layout in LAYOUTS]
        times, failed = [], ""
        for key in keys:
            row = [0.0] + [BIG] * len(CUTS)
            try:
                _, today, impl = _case(weights, *key, device, 2)
                row = [float(gbench.graph_us(today, device))] + [float(gbench.graph_us(lambda c=c: impl(c), device)) for c in CUTS]
                del today, impl
            except Exception as exc:
                row, failed = [0.0] + [BIG] * len(CUTS), failed or f"{key}: {type(exc).__name__}: {str(exc)[:120]}"
            times += row
            gbench._empty()
        total = gbench.agree_sum(times, agree, device)
        if total is None:
            ok, why = False, "the timings' agreement failed"
        else:
            k, lines, cases = 1 + len(CUTS), [], []
            for i, key in enumerate(keys):
                t = total[k * i:k * i + k]
                j = min(range(len(CUTS)), key=lambda a: t[1 + a])
                if t[1 + j] < BIG / 2:
                    _S.best[key] = CUTS[j]
                    if t[0] >= MIN_GAIN * t[1 + j]:
                        _S.take[key] = CUTS[j]
                lines.append(f"{key} {times[k * i]:.1f}/{times[k * i + 1 + j]:.1f}{f'+ cut {CUTS[j]}' if key in _S.take else '-'}")
                cases.append([list(key), round(times[k * i], 2), round(min(times[k * i + 1 + j], 1e6), 2), key in _S.take])
            levlog.line("CMC", "timing", cases=cases, failed=failed)
            why += f"; takes {len(_S.take)} of {len(keys)}; (rows, controllers, shared) today's / own us: " + " ".join(lines) + (f" (failed: {failed})" if failed else "")
    _S.ok = bool(ok and _S.take)
    _S.why = why
    gbench._empty()
    levlog.line("CMC", "verdict", ok=_S.ok, bits=_S.eq, why=why[:400])
    say(f"CMC {'ON' if _S.ok else 'OFF (CMN and the three kernels)'}: {why}")


def status():
    return f"on {_S.ok} ({_S.why[:120]}); calls recorded / served {_S.served}"
