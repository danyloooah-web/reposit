import functools
import time
import traceback
import torch
import torch.nn.functional as F
from bv_core import dgjit

F8D_ON = True
LINE1, LINE3 = 5632, 9728
STEP, MAX_ROWS = 512, 32768
SHAPE = (4304, 2304, 1536, 512, 512)
LAST_LAYER = 23
TOL = (8e-2, 1.6e-1)


class _S:
    ok = None
    why = ""
    token = None
    ops = None
    mods = {}
    w8 = {}
    built = ""
    served = [0, 0]
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_f8d] {msg}", flush=True)


def _ops():
    if _S.ops is None:
        import deep_gemm
        from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_group_quant_fp8
        _S.ops = deep_gemm.fp8_gemm_nt, sglang_per_token_group_quant_fp8
    return _S.ops


def padded(rows):
    return -(-rows // STEP) * STEP


def _parts(one):
    n, _, q, k, v = SHAPE
    return ((0, n),) if one else ((0, q), (q + k + v, n))


def _pad(x, rows):
    if x.shape[0] == rows:
        return x
    xp = torch.empty((rows, x.shape[1]), dtype=x.dtype, device=x.device)
    xp[:x.shape[0]].copy_(x)
    xp[x.shape[0]:].zero_()
    return xp


def _run(x, codes, scales, out, parts):
    gemm, quant = _ops()
    a = quant(x, 128, column_major_scales=True, scale_tma_aligned=True)
    for lo, hi in parts:
        gemm(a, (codes[lo:hi], scales[lo // 128:-(-hi // 128)]), out if hi - lo == out.shape[1] else out[:, lo:hi])


def takes(module, x, kind):
    rows = x.shape[0]
    return (_S.ok is True and id(module) in _S.w8 and (LINE1 if kind == 1 else LINE3) <= rows <= MAX_ROWS and x.dim() == 2
            and x.dtype == torch.bfloat16 and x.is_contiguous())


def one_source(module, x):
    dgjit.join(_S.token)
    codes, scales = _S.w8[id(module)]
    rows = x.shape[0]
    out = torch.empty((padded(rows), codes.shape[0]), dtype=torch.bfloat16, device=x.device)
    _run(_pad(x, out.shape[0]), codes, scales, out, _parts(True))
    _S.served[0] += 1
    return tuple(out[:rows].split(module.split_sizes, dim=-1)[:6])


def q_source(module, x, out):
    dgjit.join(_S.token)
    codes, scales = _S.w8[id(module)]
    _run(_pad(x, out.shape[0]), codes, scales, out, _parts(False))
    _S.served[1] += 1


def _fits(module):
    qkvr = module.qkvr
    w = qkvr.weight
    n, k, q, kk, v = SHAPE
    return (type(qkvr.quant_method).__name__ == "UnquantizedLinearMethod" and qkvr.bias is None and w.dtype == torch.bfloat16
            and w.is_contiguous() and tuple(w.shape) == (n, k) and tuple(module.split_sizes[:3]) == (q, kk, v))


def _weights(w):
    n, k = w.shape
    full = torch.zeros((-(-n // 128) * 128, k), dtype=w.dtype, device=w.device)
    full[:n] = w
    blocks = full.view(-1, 128, k // 128, 128)
    scale = blocks.abs().float().amax(dim=(1, 3), keepdim=True).clamp(1e-4) / 448.0
    codes = (blocks * (1.0 / scale)).to(torch.float8_e4m3fn).view_as(full)[:n].contiguous()
    return codes, scale.view(blocks.shape[0], blocks.shape[2]).contiguous()


def _rows_err(x, w, got, parts):
    num = torch.zeros(x.shape[0], dtype=torch.float32, device=x.device)
    den = torch.zeros_like(num)
    for s in range(0, x.shape[0], 4096):
        for lo, hi in parts:
            ref = F.linear(x[s:s + 4096], w[lo:hi]).float()
            num[s:s + 4096] += (got[s:s + 4096, lo:hi].float() - ref).square().sum(1)
            den[s:s + 4096] += ref.square().sum(1)
    e = (num / den.clamp_min(1e-30)).sqrt()
    return float(e.mean()), float(e.max())


def _check(module):
    w = module.qkvr.weight
    codes, scales = _S.w8[id(module)]
    n, k, q, kk, v = SHAPE
    g = torch.Generator(device=w.device).manual_seed(5632)
    said = []
    for kind, rows in ((1, LINE1 + 100), (3, LINE3 + 100), (1, MAX_ROWS), (3, MAX_ROWS)):
        x = (torch.randn((rows, k), generator=g, device=w.device) * torch.exp(torch.rand((rows, 1), generator=g, device=w.device) * 4.0 - 2.0)).to(torch.bfloat16)
        parts = _parts(kind == 1)
        got = torch.full((padded(rows), n), float("nan"), dtype=torch.bfloat16, device=w.device)
        _run(_pad(x, got.shape[0]), codes, scales, got, parts)
        if rows != padded(rows):
            again = torch.full_like(got, float("nan"))
            _run(_pad(x, got.shape[0]), codes, scales, again, parts)
            if not torch.equal(got.view(torch.int16), again.view(torch.int16)):
                return False, f"kind {kind} at {rows} rows: a rerun differs"
            del again
        got = got[:rows]
        written = torch.zeros(n, dtype=torch.bool, device=w.device)
        for lo, hi in parts:
            written[lo:hi] = True
        if not bool(torch.isfinite(got[:, written]).all()) or not bool(got[:, ~written].isnan().all()):
            return False, f"kind {kind} at {rows} rows: a written column is not finite or a column it leaves was written"
        mean, worst = _rows_err(x, w, got, parts)
        said.append(f"{kind}@{rows} {mean:.2e}/{worst:.2e}")
        if mean > TOL[0] or worst > TOL[1]:
            return False, f"kind {kind} at {rows} rows: rows mean {mean:.2e} worst {worst:.2e} against BF16 (bound {TOL[0]:.0e} / {TOL[1]:.0e})"
        del x, got
    return True, "rows against BF16 (kind@rows mean/worst) " + ", ".join(said)


def _kv8_decided():
    try:
        from bv_core import kv8
    except ImportError:
        return True
    return not kv8.KV8_ON or kv8._S.ok is not None or kv8._S.arena is not None


def prepare(module, reduce_sum):
    if not F8D_ON or _S.ok is False:
        return
    if _S.ok is True:
        if _fits(module) and id(module) not in _S.w8:
            _S.w8[id(module)] = _weights(module.qkvr.weight)
        return
    if _fits(module):
        _S.mods[id(module)] = module
    else:
        say(f"F8D: layer {getattr(module, 'layer_id', '?')} is not the shape the kernels are built for; BF16 there")
    capturing = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
    if _S.token is None and not capturing and _kv8_decided():
        try:
            _ops()
            _S.token = dgjit.submit(functools.partial(_build, module.qkvr.weight.device))
            dgjit.start()
        except Exception as exc:
            _S.why = f"{type(exc).__name__}: {str(exc)[:160]}"
    if getattr(module, "layer_id", None) != LAST_LAYER:
        return
    if capturing:
        _S.ok, _S.why = False, "the last attention block was prepared inside a capture"
        say(f"F8D OFF: {_S.why}")
        return
    ok, why, t = False, "", time.time()
    try:
        if _S.token is None:
            raise RuntimeError(f"no build was queued ({_S.why or 'KV8 had not sized its arena'})")
        dgjit.join(_S.token)
        waited = time.time() - t
        for key, block in _S.mods.items():
            _S.w8[key] = _weights(block.qkvr.weight)
        if id(module) not in _S.w8:
            raise ValueError(f"layer {LAST_LAYER}'s qkvr is not the shape the kernels are built for")
        ok, why = _check(module)
        why = f"{_S.built}; the main thread waited {waited:.1f} s in the join; {len(_S.w8)} blocks {sum(c.numel() for c, _ in _S.w8.values()) / 2 ** 20:.0f} MiB; {why}"
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:240]}"
    total, world = reduce_sum(torch.tensor([0.0 if ok else 1.0, 1.0], dtype=torch.float32, device=module.qkvr.weight.device))
    total = total.tolist()
    agreed = total[0] < 0.5 and total[1] > world - 0.5
    _S.ok, _S.why = agreed, why if agreed else f"{why}; a rank voted BF16 (fail {total[0]:.0f}, ranks {total[1]:.0f} of {world})"
    if not agreed:
        _S.w8.clear()
    _S.mods.clear()
    torch.cuda.empty_cache()
    say(f"F8D {'ON' if agreed else 'OFF'} (one source from {LINE1} rows, q source from {LINE3}; layer {LAST_LAYER}'s prepare {time.time() - t:.1f} s): {_S.why}")


def _build(device):
    t0 = time.time()
    n, k = SHAPE[:2]
    side, pool = torch.cuda.Stream(device), torch.cuda.MemPool()
    try:
        with torch.cuda.device(device), torch.cuda.stream(side), torch.cuda.use_mem_pool(pool, device):
            x = torch.zeros((MAX_ROWS, k), dtype=torch.bfloat16, device=device)
            codes = torch.zeros((n, k), dtype=torch.float8_e4m3fn, device=device)
            scales = torch.ones((-(-n // 128), k // 128), dtype=torch.float32, device=device)
            out = torch.empty((MAX_ROWS, n), dtype=torch.bfloat16, device=device)
            for rows in range(MAX_ROWS, min(LINE1, LINE3) - 1, -STEP):
                parts = (_parts(True) if rows >= LINE1 else ()) + (_parts(False) if rows >= LINE3 else ())
                _run(x[:rows], codes, scales, out[:rows], parts)
            side.synchronize()
            del x, codes, scales, out
    except BaseException as exc:
        traceback.clear_frames(exc.__traceback__)
        raise
    finally:
        side.synchronize()
        del pool
    _S.built = f"kernels built on dgjit ({device}) in {time.time() - t0:.1f} s, pool freed {time.strftime('%H:%M:%S', time.gmtime())} UTC"
