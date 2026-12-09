import os
import threading
import torch
from bv_core import gbench, levlog

CMN_ON = True
ROWS, WIDTH, RANK, TILES = 64, 2304, 64, 36
SIZES = (8, 16, 24, 40, 64)
LAYOUTS = ((3, True), (3, False), (1, True))
TOL, MEAN_TOL, MIN_GAIN, REPEATS = 6e-3, 1e-4, 1.03, 12
_CUH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cmn.cuh")


class _S:
    mod = None
    thread = None
    ok = None
    eq = False
    why = ""
    take = {}
    part = ss = counts = None
    sms = 0
    served = 0
    said = set()


class Normed:
    __slots__ = ("rows",)

    def __init__(self, rows):
        self.rows = rows

    def __getitem__(self, i):
        return self.rows[i]


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_cmn] {msg}", flush=True)


def _load():
    from sglang.kernels.jit.utils import load_jit
    try:
        _S.mod = load_jit("bv_cmn", "1", cuda_files=[_CUH], cuda_wrappers=[(n, f"bv_cmn::{n}") for n in ("run", "fit", "partials", "squares", "counters")])
    except Exception as exc:
        _S.mod = exc


def prebuild():
    if _S.thread is not None or not CMN_ON or not torch.cuda.is_available():
        return
    _S.thread = threading.Thread(target=_load, daemon=True, name="bv_cmn_build")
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
    if _S.sms < 3 * TILES:
        raise ValueError(f"{_S.sms} SMs: three controllers' blocks are not resident together")
    if _S.counts is None:
        _S.part, _S.ss = torch.empty(int(_S.mod.partials()), device=device), torch.empty(int(_S.mod.squares()), device=device)
        _S.counts = torch.zeros(int(_S.mod.counters()), dtype=torch.int32, device=device)


def near(rows):
    return min(SIZES, key=lambda s: abs(s - rows))


def norms_of(layer, side):
    norms = (layer.mlp_norm,) if side == "mlp" else (layer.attn_norm,) * 3 if layer.is_local else (layer.q_input_norm, layer.k_input_norm, layer.v_input_norm)
    for n in norms:
        w = getattr(n, "weight", None)
        if getattr(n, "pre_weight", 0) is not None or n.output_dtype is not torch.bfloat16 or w is None or w.dtype is not torch.bfloat16 or tuple(w.shape) != (WIDTH,) or not w.is_contiguous():
            return None
    return norms if len({float(n.eps) for n in norms}) == 1 else None


def fits(rows, num, down, gain, forget):
    return (0 < rows <= ROWS and num in (1, 3) and num * TILES <= _S.sms and tuple(down.shape) == (num, RANK, 2 * WIDTH) and tuple(gain.shape) == tuple(forget.shape) == (num, WIDTH, RANK)
            and all(t.dtype is torch.bfloat16 and t.is_contiguous() for t in (down, gain, forget)))


def launch(dest, message, normed, down, gain, forget, norms, out=None, pdl=True):
    num, rows = normed.shape[:2]
    out = torch.empty((num, rows, WIDTH), dtype=torch.bfloat16, device=normed.device) if out is None else out
    w = [n.weight.data_ptr() for n in norms] + [0, 0]
    _S.mod.run(normed, down.data_ptr(), gain.data_ptr(), forget.data_ptr(), dest.data_ptr(), 0 if dest.shape[0] == 1 else rows * WIDTH, message.data_ptr(), w[0], w[1], w[2], out.data_ptr(), _S.part.data_ptr(), _S.ss.data_ptr(),
               _S.counts.data_ptr(), float(norms[0].eps), _S.sms, int(pdl))
    return out


def serve(layer, side, dest, message, normed, down, gain, forget):
    if not CMN_ON or _S.ok is None or _S.mod is None or _S.counts is None:
        return None
    num, rows = normed.shape[:2]
    arm = levlog.arm("CMN")
    on = arm is not False and ((_S.ok is True and _S.take.get((near(rows), num, dest.shape[0] == 1), False)) or (arm is True and _S.eq))
    on = on and dest.dim() == 3 and dest.shape[0] in (1, num) and tuple(dest.shape[1:]) == (rows, WIDTH) and fits(rows, num, down, gain, forget) and dest.is_contiguous() and message.is_contiguous() and normed.is_contiguous() and tuple(message.shape) == (num, rows, WIDTH) and tuple(normed.shape) == (num, rows, 2 * WIDTH)
    norms = norms_of(layer, side) if on else None
    levlog.count("CMN", norms is not None)
    if norms is None:
        return None
    from bv_core import ard
    out = launch(dest, message, normed, down, gain, forget, norms, pdl=ard._pdl())
    _S.served += 1
    return Normed(out)


class _Norm:
    pre_weight, output_dtype, eps = None, torch.bfloat16, 1e-6

    def __init__(self, weight):
        self.weight = weight


def _case(weights, rows, num, shared, device, seed):
    from bv_core import ard
    from sglang.kernels.ops.layernorm.inkling2_rms_norm import rms_norm
    import triton
    g = torch.Generator(device=device).manual_seed(1090 + rows + seed)
    part = slice(0, 3) if num == 3 else slice(3, 4)
    w = tuple(x[part].contiguous() for x in weights)
    rnd = lambda n: torch.randn((n, rows, WIDTH), generator=g, device=device) * torch.exp(torch.randn((n, rows, 1), generator=g, device=device))
    d, m = rnd(1 if shared else num), rnd(num)
    ws = [(torch.rand(WIDTH, generator=g, device=device) + 0.5).to(torch.bfloat16) for _ in range(1 if shared else num)]
    norms = [_Norm(ws[i % len(ws)]) for i in range(num)]
    loop, pdl = ard._loop(), ard._pdl()
    def normed():
        n = torch.empty((num, rows, 2 * WIDTH), dtype=torch.bfloat16, device=device)
        loop._controller_norm[(rows, num)](d, m, n, rows, 0 if d.shape[0] == 1 else rows * WIDTH, rows * WIDTH if num > 1 else 0, 1e-6, WIDTH, triton.next_power_of_2(WIDTH), pdl, num_warps=8, enable_fp_fusion=False,
                                           **({"launch_pdl": True} if pdl else {}))
        return n
    def today():
        y = ard.controllers(d, 3 if num == 3 and d.shape[0] == 1 else 1, m, normed(), *w)
        out = torch.empty((num, rows, WIDTH), dtype=torch.bfloat16, device=device)
        if len(ws) == 1:
            return rms_norm(y, ws[0], 1e-6, output_dtype=torch.bfloat16, out=out)
        for i in range(num):
            rms_norm(y[i], ws[i], 1e-6, output_dtype=torch.bfloat16, out=out[i])
        return out
    def impl(out=None):
        return launch(d, m, normed(), *w, norms, out, pdl)
    return today, impl


def check(weights):
    device, worst, means, n = weights[0].device, 0.0, [], 0
    if tuple(weights[0].shape[1:]) != (RANK, 2 * WIDTH):
        return False, f"controller shape {tuple(weights[0].shape)}"
    for rows in (8, 24, 63, 64):
        for num, shared in LAYOUTS:
            today, impl = _case(weights, rows, num, shared, device, 1)
            want, first = today(), None
            for _ in range(REPEATS):
                _S.part.fill_(float("nan"))
                _S.ss.fill_(float("nan"))
                got = impl(torch.full_like(want, float("nan")))
                first = got.clone() if first is None else first
                n += 1
                if not torch.equal(got.view(torch.int16), first.view(torch.int16)):
                    return False, f"{rows} rows, {num} controllers, shared {shared}: repeated launches differ"
            if bool(_S.counts.any()):
                return False, f"{rows} rows, {num} controllers: the counts are not back at zero"
            rel = (first.float() - want.float()).norm(dim=-1) / want.float().norm(dim=-1).clamp_min(1e-12)
            worst, means = max(worst, float(rel.max())), means + [float(rel.mean())]
            if not (float(rel.max()) <= TOL and means[-1] <= MEAN_TOL):
                return False, f"{rows} rows, {num} controllers, shared {shared}: row rel err {float(rel.max()):.1e}, mean {means[-1]:.1e} (tol {TOL:g}, {MEAN_TOL:g})"
    return True, f"{n} launches: row rel err worst {worst:.1e}, mean {max(means):.1e}; repeats bit-identical, counts zero"


def prepare(weights, agree, capturing, agreed):
    from bv_core import ard
    if _S.ok is not None or not CMN_ON or capturing():
        return
    device, ok, why = weights[0].device, ard._S.ok is True, "" if ard._S.ok is True else "ARD off"
    try:
        if ok:
            build(device)
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:200]}"
    ok, why = agreed(ok, why, agree, device)
    if ok:
        try:
            ok, why = check(weights)
        except Exception as exc:
            ok, why = False, f"{type(exc).__name__}: {str(exc)[:200]}"
        ok, why = agreed(ok, why, agree, device)
    _S.eq = bool(ok)
    if ok:
        cases = [((rows, *layout), lambda r=rows, l=layout: _case(weights, r, *l, device, 2)) for rows in SIZES for layout in LAYOUTS]
        _S.take, lines, _ = gbench.choose(cases, agree, device, min_gain=MIN_GAIN, lever="CMN")
        why += f"; takes {len(_S.take)} of {len(cases)}; (rows, controllers, shared) today's / one launch us: " + " ".join(lines)
    _S.ok = bool(ok and _S.take)
    _S.why = why
    gbench._empty()
    levlog.line("CMN", "verdict", ok=_S.ok, bits=_S.eq, why=why[:400])
    say(f"CMN {'ON' if _S.ok else 'OFF (the three kernels)'}: {why}")


def status():
    return f"on {_S.ok} ({_S.why[:120]}); calls recorded / served {_S.served}"
