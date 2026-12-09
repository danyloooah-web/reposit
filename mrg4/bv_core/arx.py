import os
import threading
import torch
from bv_core import axc

ARX_ON = True
WIDTH = 2304
HOW = {(2, 1, False): ((1, 1), (2, 2), (4, 8)), (2, 1, True): ((1, 1), (2, 2), (2, 2)), (3, 1, False): ((1, 1), (1, 1), (1, 2)), (3, 1, True): ((1, 1), (1, 1), (1, 2)),
       (4, 1, False): ((1, 1), (2, 2), (2, 4)), (4, 1, True): ((1, 1), (1, 1), (1, 2)), (5, 1, False): ((1, 1), (1, 2), (1, 4)), (5, 1, True): ((1, 1), (1, 1), (1, 2)),
       (2, 3, False): ((1, 1), (1, 2), (1, 2)), (3, 3, False): ((1, 1), (1, 2), (1, 4)), (4, 3, False): ((1, 1), (1, 2), (1, 2)), (5, 3, False): ((1, 1), (1, 2), (1, 2))}
ARD = ((2, 1, False, 3), (3, 1, False, 3), (4, 1, False, 3), (3, 3, False, 1), (4, 3, False, 1), (3, 1, False, 1), (4, 1, False, 1), (3, 1, True, 1), (4, 1, True, 1))
DEST = ((2, False), (3, False), (4, False), (3, True), (4, True))
BUILDS = tuple(sorted({(n, nq, add, u, 0, 1) for (n, nq, add), hows in HOW.items() for u, _ in hows})) + tuple((n, nq, add, 1, 2, rep) for n, nq, add, rep in ARD) + tuple((n, 1, add, 1, 1, 1) for n, add in DEST)
JOBS = len(BUILDS)
_CUH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "arx.cuh")


class _S:
    mods = {}
    threads = []
    served = 0
    bad = ""


def _load(key):
    from sglang.kernels.jit.utils import load_jit
    n, nq, add, u, mode, rep = key
    args = f"{n}, {nq}, {str(add).lower()}, {mode}, {u}, {rep}"
    try:
        _S.mods[key] = load_jit("bv_arx", args.replace(", ", "x"), cuda_files=[_CUH], cuda_wrappers=[("run", f"bv_arx::run<{args}>")])
    except Exception as exc:
        _S.mods[key] = exc


def prebuild():
    if _S.threads or not ARX_ON or not torch.cuda.is_available():
        return
    for j in range(JOBS):
        t = threading.Thread(target=lambda j=j: [_load(k) for k in BUILDS[j::JOBS]], daemon=True, name="bv_arx_build")
        t.start()
        _S.threads.append(t)


def module(key):
    prebuild()
    for t in _S.threads:
        t.join()
    if key not in _S.mods:
        _load(key)
    if isinstance(_S.mods[key], Exception):
        raise _S.mods[key]
    return _S.mods[key]


def off(why):
    if not _S.bad:
        _S.bad = why
        print(f"[bv_arx] ARX OFF (arn's other kernels): {why}", flush=True)


def how(rows, n, nq, add):
    h = HOW[(n, nq, add)]
    return h[0] if rows <= 512 else h[1] if rows < 2048 else h[2]


def launch(sources, addend, queries, norms, eps):
    rows, width = sources[0].shape
    nq, n, add = queries.shape[0], len(sources), addend is not None
    if _S.bad or not ARX_ON or width != WIDTH or (n, nq, add) not in HOW or any(m.weight.dtype != torch.bfloat16 or m.weight.data_ptr() % 16 for m in norms) or queries.data_ptr() % 16:
        raise ValueError("operands are not ARX's")
    u, per = how(rows, n, nq, add)
    out = torch.empty((nq, rows, width), dtype=torch.bfloat16, device=queries.device)
    x, w = [s.data_ptr() for s in sources] + [0] * (5 - n), [m.weight.data_ptr() for m in norms]
    if not axc.take(sources, addend, queries, out, (w[0], w[len(w) // 2], w[-1]), None, eps, norms[0].eps, 0):
        module((n, nq, add, u, 0, 1)).run(sources[0], *x[1:], addend.data_ptr() if add else 0, queries.data_ptr(), w[0], w[len(w) // 2], w[-1], out.data_ptr(), 0, 0, rows, per, float(eps), float(norms[0].eps))
    _S.served += 1
    return out


def ard(sources, addend, queries, normed, rep, eps):
    rows, width = sources[0].shape
    nq, n, add = queries.shape[0], len(sources), addend is not None
    key = (n, nq, add, 1, 2, rep)
    if _S.bad or not ARX_ON or width != WIDTH or key not in BUILDS or queries.data_ptr() % 16 or normed.data_ptr() % 16 or not normed.is_contiguous() or tuple(normed.shape) != (nq * rep, rows, 2 * width):
        raise ValueError("operands are not ARX's")
    out = torch.empty((nq, rows, width), dtype=torch.float32, device=queries.device)
    x = [s.data_ptr() for s in sources] + [0] * (5 - n)
    if not axc.take(sources, addend, queries, out, (0, 0, 0), normed, eps, eps, 2):
        module(key).run(sources[0], *x[1:], addend.data_ptr() if add else 0, queries.data_ptr(), 0, 0, 0, out.data_ptr(), 0, normed.data_ptr(), rows, 1, float(eps), float(eps))
    _S.served += 1
    return out


def dest(sources, addend, query, eps):
    rows, width = sources[0].shape
    n, add = len(sources), addend is not None
    key = (n, 1, add, 1, 1, 1)
    if _S.bad or not ARX_ON or width != WIDTH or key not in BUILDS or query.data_ptr() % 16:
        raise ValueError("operands are not ARX's")
    out, rs = torch.empty((rows, width), dtype=torch.float32, device=query.device), torch.empty((rows,), dtype=torch.float32, device=query.device)
    x = [s.data_ptr() for s in sources] + [0] * (5 - n)
    module(key).run(sources[0], *x[1:], addend.data_ptr() if add else 0, query.data_ptr(), 0, 0, 0, out.data_ptr(), rs.data_ptr(), 0, rows, 1 if rows < 4096 else 2, float(eps), float(eps))
    _S.served += 1
    return out, rs


def check(norm, device, eps, tol, mean_tol, repeats=3):
    from sglang.kernels.ops.attention.inkling2_attn_res import attn_res
    if _S.bad or not ARX_ON:
        return
    try:
        gen = torch.Generator(device=device).manual_seed(97)
        for rows in (64, 1030, 4099):
            for n, nq, add in HOW:
                src = [(torch.randn((rows, WIDTH), generator=gen, device=device) * torch.exp(torch.rand((rows, 1), generator=gen, device=device) * 4.787 - 0.693)).to(torch.bfloat16) for _ in range(n + 1)]
                q = torch.randn((nq, WIDTH), generator=gen, device=device) * 0.02
                want = torch.stack([norm(x) for x in attn_res(src[:n], src[n] if add else None, q, normalize_values=True)]).float()
                first = None
                for _ in range(repeats):
                    torch.empty((nq, rows, WIDTH), dtype=torch.bfloat16, device=device).fill_(float("nan"))
                    got = launch(src[:n], src[n] if add else None, q, (norm,) * nq, eps)
                    first = got if first is None else first
                    if not torch.equal(got.view(torch.int16), first.view(torch.int16)):
                        return off(f"{rows} rows, {n} sources, {nq} queries, addend {add}: repeated calls differ")
                rel = (first.float() - want).norm(dim=-1) / want.norm(dim=-1).clamp_min(1e-12)
                if not (float(rel.max()) <= tol and float(rel.mean()) <= mean_tol):
                    return off(f"{rows} rows, {n} sources, {nq} queries, addend {add}: row rel err {float(rel.max()):.2e}, mean {float(rel.mean()):.2e}")
    except Exception as exc:
        off(f"{type(exc).__name__}: {str(exc)[:200]}")


def status():
    return f"on {ARX_ON and not _S.bad} {_S.bad}, built {sum(not isinstance(m, Exception) for m in _S.mods.values())} of {len(BUILDS)}, calls {_S.served}"
