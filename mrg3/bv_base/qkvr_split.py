from __future__ import annotations
import contextlib
import sys as _sys
import torch
import torch.nn.functional as F
from sglang.srt.layers.quantization import unquant
from sglang.srt.models.inkling_common.inkling2_attn import Inkling2Attention

Q4_ON = True
Q4_MIN = 1536
Q4_MIN_GAIN = 1.02
MIN_ROWS = 384
_STOCK = Inkling2Attention._project_sources


class _Q4S:
    ok = None
    why = ""
    eq = False
    calls = 0


def _q4_say(msg):
    print(f"[bv_q4] {msg}", flush=True)


def _ranges(module):
    q, k, v = module.split_sizes[:3]
    return q, k, v, module.qkvr.weight.shape[0]


def _late():
    try:
        from bv_core import spi
    except ImportError:
        return
    spi.late()


def _f8d():
    try:
        from bv_dense import f8d
    except ImportError:
        return None
    return f8d


def _q4(module, sources, fp8=True):
    w = module.qkvr.weight
    q, k, v, n = _ranges(module)
    rows = sources.q.shape[0]
    f8 = _f8d() if fp8 else None
    f8 = f8 if f8 is not None and f8.takes(module, sources.q, 3) else None
    out = torch.empty((rows if f8 is None else f8.padded(rows), n), dtype=w.dtype, device=w.device)
    a, b, c = q, q + k, q + k + v
    if f8 is not None:
        f8.q_source(module, sources.q, out)
        out = out[:rows]
    else:
        for lo, hi, x in ((0, a, sources.q), (c, n, sources.q)):
            torch.mm(x, w[lo:hi].t(), out=out[:, lo:hi])
    _late()
    for lo, hi, x in ((a, b, sources.k), (b, c, sources.v)):
        torch.mm(x, w[lo:hi].t(), out=out[:, lo:hi])
    return out


def _q4_check(module):
    import types as _t
    w, dev = module.qkvr.weight, module.qkvr.weight.device
    gen = torch.Generator(device=dev).manual_seed(42)
    for t in (Q4_MIN, 2304, 4096, 8192, 16384, 24576, 32768):
        mk = lambda: (torch.randn((t, w.shape[1]), generator=gen, device=dev) * 0.5).to(w.dtype)
        src = _t.SimpleNamespace(q=mk(), k=mk(), v=mk())
        a = _linear(src.q, w, None)
        q, k, v, n = _ranges(module)
        for lo, hi, x in ((q, q + k, src.k), (q + k, q + k + v, src.v)):
            a[:, lo:hi].copy_(_linear(x, w[lo:hi], None))
        if not torch.equal(_q4(module, src, fp8=False)[:, :n], a[:, :n]):
            return False, f"{t} rows: differs from the split path"
    from bv_core import gbench, levlog
    _Q4S.eq = True
    times = []
    for t in (4096, 24576):
        mk = lambda: (torch.randn((t, w.shape[1]), generator=gen, device=dev) * 0.5).to(w.dtype)
        src = _t.SimpleNamespace(q=mk(), k=mk(), v=mk())
        def split():
            a = _linear(src.q, w, None)
            for lo, hi, x in ((q, q + k, src.k), (q + k, q + k + v, src.v)):
                a[:, lo:hi].copy_(_linear(x, w[lo:hi], None))
        times.append((t, gbench.eager_us(split, dev), gbench.eager_us(lambda: _q4(module, src, fp8=False), dev)))
    levlog.line("Q4", "timing", cases=[[[t], round(a, 1), round(b, 1), a >= Q4_MIN_GAIN * b] for t, a, b in times], failed="")
    why = "equal to the split path at 7 sizes; rows: Q3 / Q4 us " + ", ".join(f"{t}: {a:.0f} / {b:.0f}" for t, a, b in times)
    return all(a >= Q4_MIN_GAIN * b for _, a, b in times), why


def _require(ok: bool, why: str) -> None:
    if not ok:
        raise RuntimeError(f"bundle qkvr split: {why}")


def prepare(module) -> None:
    qkvr = module.qkvr
    _require(type(qkvr.quant_method).__name__ == "UnquantizedLinearMethod",
             f"qkvr's quant method is {type(qkvr.quant_method).__name__}")
    _require(qkvr.weight.dtype == torch.bfloat16 and qkvr.weight.is_contiguous(),
             f"qkvr weight {qkvr.weight.dtype}, contiguous {qkvr.weight.is_contiguous()}")
    sizes = list(module.split_sizes)
    _require(sum(sizes) == qkvr.weight.shape[0] and len(sizes) >= 6,
             f"split sizes {sizes} against qkvr rows {qkvr.weight.shape[0]}")
    _require(not getattr(qkvr, "small_m_rowmajor", False) and getattr(qkvr, "small_m_tiled_weight", None) is None,
             "qkvr carries a small-M GEMM path (gfx950 only); the split assumes F.linear")


def _linear(x, weight, bias):
    if bias is not None:
        unquant._bf16_low_m_autotune(x, weight, bias)
    return F.linear(x, weight, bias)


def _q4_ready(module):
    from bv_core import levlog
    if not Q4_ON or module.qkvr.bias is not None:
        return False
    if _Q4S.ok is None and torch.cuda.is_available() and not torch.cuda.is_current_stream_capturing():
        try:
            _Q4S.ok, _Q4S.why = _q4_check(module)
        except Exception as exc:
            _Q4S.ok, _Q4S.why = False, f"{type(exc).__name__}: {str(exc)[:160]}"
        levlog.line("Q4", "verdict", ok=bool(_Q4S.ok), bits=_Q4S.eq, why=_Q4S.why)
        _q4_say(f"{'ON' if _Q4S.ok else 'OFF (Q3 serves)'} from {Q4_MIN} rows: {_Q4S.why}")
        torch.cuda.empty_cache()
    arm = levlog.arm("Q4")
    on = arm is not False and (bool(_Q4S.ok) or (arm is True and _Q4S.eq))
    levlog.count("Q4", on)
    return on


def project_sources(module, sources):
    if len({id(sources.q), id(sources.k), id(sources.v)}) != 3 or sources.q.shape[0] < MIN_ROWS:
        _late()
        f8 = _f8d()
        if f8 is not None and sources.k is sources.q and sources.v is sources.q and f8.takes(module, sources.q, 1):
            return f8.one_source(module, sources.q)
        return _STOCK(module, sources)
    _require(sources.k.shape == sources.q.shape == sources.v.shape and sources.q.dim() == 2,
             f"sources {tuple(sources.q.shape)} / {tuple(sources.k.shape)} / {tuple(sources.v.shape)}")
    weight, bias = module.qkvr.weight, module.qkvr.bias
    if sources.q.shape[0] >= Q4_MIN and _q4_ready(module) and sources.q.is_contiguous() and sources.k.is_contiguous() and sources.v.is_contiguous():
        _Q4S.calls += 1
        out = _q4(module, sources)
        q, k, v, r, gate, sinks = out.split(module.split_sizes, dim=-1)[:6]
        return q, k, v, r, gate, sinks
    _late()
    q_cols, k_cols, v_cols = module.split_sizes[:3]
    k_sl, v_sl = slice(q_cols, q_cols + k_cols), slice(q_cols + k_cols, q_cols + k_cols + v_cols)
    out = _linear(sources.q, weight, bias)
    out[:, k_sl].copy_(_linear(sources.k, weight[k_sl], None if bias is None else bias[k_sl]))
    out[:, v_sl].copy_(_linear(sources.v, weight[v_sl], None if bias is None else bias[v_sl]))
    q, k, v, r, gate, sinks = out.split(module.split_sizes, dim=-1)[:6]
    return q, k, v, r, gate, sinks


@contextlib.contextmanager
def routed(module):
    _require(not getattr(module, "_bv_q3", False), "_project_sources is already routed at entry")
    module._project_sources = lambda sources: project_sources(module, sources)
    module._bv_q3 = True
    try:
        yield
    finally:
        del module._project_sources
        del module._bv_q3
