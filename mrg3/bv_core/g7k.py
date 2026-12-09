from __future__ import annotations
import contextlib
import math
import torch

G7K_ON = True
G7K_MAX_T = 3584
G7K_MIN_GAIN = 1.08
G7K_MAX_SPLITS = 8
FSQ = {1: 7, 5: 4, 10: 2, 12: 5}
G7K_PEN = 0.03
G7K_TOL = 2e-3
G7K_MAX_CHECKS = 96
G7K_SAY = 24
TILE_M = 128


class _S:
    verdict = {}
    served = 0
    stock_calls = 0
    checks = 0
    lines = 0
    said = set()
    sms = {}


def say(msg):
    print(f"[bv_g7k] {msg}", flush=True)


def _sms(device):
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _S.sms:
        _S.sms[idx] = torch.cuda.get_device_properties(idx).multi_processor_count
    return _S.sms[idx]


def _model_time(tiles, sms, s):
    return math.ceil(tiles * s / sms) / s * (1.0 + G7K_PEN * (s - 1))


def _choose(tokens, heads, sms):
    if tokens <= 0 or tokens > G7K_MAX_T:
        return 1, 1.0
    tiles = -(-tokens // TILE_M) * heads
    base = _model_time(tiles, sms, 1)
    if FSQ and heads == 12 and sms == 132 and -(-tokens // TILE_M) in FSQ:
        s = FSQ[-(-tokens // TILE_M)]
        return s, base / _model_time(tiles, sms, s)
    best, gain = 1, 1.0
    for s in range(2, G7K_MAX_SPLITS + 1):
        g = base / _model_time(tiles, sms, s)
        if g > gain + 1e-9:
            best, gain = s, g
    return (best, gain) if gain >= G7K_MIN_GAIN else (1, 1.0)


def _capturing():
    compiler = getattr(torch, "compiler", None)
    if compiler is not None and compiler.is_compiling():
        return True
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _kind(kw, min_q):
    if kw.get("num_splits") != 1 or kw.get("page_table") is None or kw.get("cu_seqlens_q") is None:
        return None
    if not isinstance(kw.get("cache_seqlens"), torch.Tensor) or tuple(kw.get("window_size") or (-1, -1)) != (-1, -1):
        return None
    if any(kw.get(k) is not None for k in ("k", "v", "qv", "score_mod", "mask_mod", "sinks", "q_descale", "k_descale")):
        return None
    if kw.get("softcap") or kw.get("pack_gqa"):
        return None
    q = kw.get("q")
    if not isinstance(q, torch.Tensor) or q.dim() != 3 or q.shape[0] > G7K_MAX_T:
        return None
    if kw.get("rel_bias") is None and not kw.get("causal"):
        return "far"
    if kw.get("rel_bias") is not None and kw.get("causal") and (kw.get("max_seqlen_q") or 0) < min_q:
        return "single"
    return None


def _tensors(res):
    return [t for t in (res if isinstance(res, (tuple, list)) else (res,)) if isinstance(t, torch.Tensor)]


def _split_kw(kw, splits):
    out = {k: v for k, v in kw.items() if k != "rel_bias_prep_cache"}
    out["num_splits"] = splits
    return out


def _compare(ref, alt):
    a, b = _tensors(ref), _tensors(alt)
    if len(a) != len(b) or not a or any(x.shape != y.shape for x, y in zip(a, b)):
        return False, 0, "result structure differs"
    out_a, out_b = a[0].float(), b[0].float()
    rows = torch.ones(out_a.shape[0], dtype=torch.bool, device=out_a.device)
    if len(a) > 1:
        la, lb = a[1].float(), b[1].float()
        fa, fb = torch.isfinite(la), torch.isfinite(lb)
        if not torch.equal(fa, fb):
            return False, 0, "the finite-LSE pattern differs"
        lse_err = (la[fa] - lb[fa]).abs().max().item() if fa.any() else 0.0
        if lse_err > G7K_TOL:
            return False, 0, f"lse max err {lse_err:.3e}"
        tok = fa if fa.shape[0] == out_a.shape[0] else fa.transpose(0, 1)
        rows = tok.all(dim=1) if tok.shape[0] == out_a.shape[0] else rows
    xa, xb = out_a[rows], out_b[rows]
    n = int(rows.sum().item())
    if not torch.isfinite(xa).all() or not torch.isfinite(xb).all():
        return False, n, "non-finite output rows"
    scale = max(1.0, xa.abs().max().item()) if xa.numel() else 1.0
    err = (xa - xb).abs().max().item() if xa.numel() else 0.0
    return err <= G7K_TOL * scale, n, f"max err {err:.3e} (scale {scale:.3g}, {n} rows)"


def _pair(kvcache, kw, splits, scratch_ref):
    ref_kw = dict(kw)
    if scratch_ref and isinstance(kw.get("out"), torch.Tensor):
        ref_kw["out"] = torch.empty_like(kw["out"])
    ref = kvcache(**ref_kw)
    alt_kw = _split_kw(kw, splits)
    if isinstance(kw.get("out"), torch.Tensor):
        alt_kw["out"] = torch.empty_like(kw["out"])
    return ref, kvcache(**alt_kw)


def _check(kvcache, kw, splits, kind):
    ref = kvcache(**kw)
    try:
        alt_kw = _split_kw(kw, splits)
        if isinstance(kw.get("out"), torch.Tensor):
            alt_kw["out"] = torch.empty_like(kw["out"])
        alt = kvcache(**alt_kw)
        ok, rows, why = _compare(ref, alt)
        if ok and rows < TILE_M and kind == "far":
            cu = kw["cu_seqlens_q"]
            own = dict(kw, cache_seqlens=(cu[1:] - cu[:-1]).to(torch.int32))
            ok, rows, why2 = _compare(*_pair(kvcache, own, splits, True))
            why = f"{why}; own-keys re-run {why2}"
            if ok and rows < TILE_M:
                ok, why = False, f"{why}: too few finite rows to compare"
    except Exception as e:
        return ref, False, f"{type(e).__name__}: {str(e)[:160]}"
    return ref, ok, why


def _plain_extend(forward_batch):
    return getattr(getattr(forward_batch, "forward_mode", None), "name", None) == "EXTEND"


@contextlib.contextmanager
def routed(module, forward_batch):
    if not G7K_ON or getattr(module, "is_local", True) or forward_batch is None or not _plain_extend(forward_batch):
        yield
        return
    from bv_base import prefill_split
    kernels = prefill_split._fa_backend()._fa_kernels
    if 4 not in kernels:
        yield
        return
    varlen, kvcache = kernels[4]
    if getattr(kvcache, "_bv_g7k", False):
        yield
        return
    min_q = prefill_split.MIN_Q
    def serve(*args, **kw):
        kind = None if args else _kind(kw, min_q)
        if kind is None:
            return kvcache(*args, **kw)
        q = kw["q"]
        splits, gain = _choose(q.shape[0], q.shape[1], _sms(q.device))
        if splits <= 1:
            return kvcache(**kw)
        key = (kind, -(-q.shape[0] // TILE_M), q.shape[1], splits)
        ok = _S.verdict.get(key)
        if ok is None:
            if _capturing() or _S.checks >= G7K_MAX_CHECKS:
                _S.stock_calls += 1
                if ("unchecked", key) not in _S.said and len(_S.said) < 64:
                    _S.said.add(("unchecked", key))
                    say(f"{kind} T={q.shape[0]} ({key[1]} tiles) heads {key[2]}: splits {splits} not checked "
                        f"({'under capture' if _capturing() else 'check budget spent'}) -> stock's call")
                return kvcache(**kw)
            _S.checks += 1
            ref, ok, why = _check(kvcache, kw, splits, kind)
            _S.verdict[key] = ok
            if not ok or _S.lines < G7K_SAY:
                _S.lines += 1
                say(f"{kind} T={q.shape[0]} ({key[1]} tiles) heads {key[2]}: splits {splits} (model x{gain:.3f}) {why} "
                    f"-> {'ON' if ok else 'OFF'}" + ("" if _S.lines < G7K_SAY else "; further ON lines silent"))
            return ref
        if not ok:
            _S.stock_calls += 1
            return kvcache(**kw)
        _S.served += 1
        from bv_core import gcb
        from bv_core import fso
        kws = _split_kw(kw, splits)
        with gcb.routed(_capturing), fso.routed(kws):
            return kvcache(**kws)
    serve._bv_g7k = True
    kernels[4] = (varlen, serve)
    try:
        yield
    finally:
        kernels[4] = (varlen, kvcache)
