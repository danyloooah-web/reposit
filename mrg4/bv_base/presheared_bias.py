from __future__ import annotations
import contextlib
import torch
from bv_base import prefill_split, rel_proj_shear

EXTENT = rel_proj_shear.EXTENT


def _require(ok: bool, why: str) -> None:
    if not ok:
        raise RuntimeError(f"bundle presheared bias: {why}")


def prepare(module) -> None:
    proj = module.rel_logits_proj.proj
    _require(tuple(proj.shape) == (proj.shape[0], EXTENT) and proj.dtype == torch.bfloat16,
             f"rel_logits_proj.proj is {tuple(proj.shape)} {proj.dtype}, not (d_rel, {EXTENT}) bfloat16")
    _require(module.rel_extent == EXTENT, f"rel_extent {module.rel_extent}, not {EXTENT}")
    module._bv_psh = rel_proj_shear.reversed_proj(proj.detach())


def _is_prefill(forward_batch) -> bool:
    return getattr(forward_batch.forward_mode, "name", None) == "EXTEND"


def _capturing() -> bool:
    compiler = getattr(torch, "compiler", None)
    if compiler is not None and compiler.is_compiling():
        return True
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


@contextlib.contextmanager
def routed(module, forward_batch):
    if forward_batch is None or not _is_prefill(forward_batch) or _capturing():
        yield
        return
    psh = getattr(module, "_bv_psh", None)
    _require(psh is not None, "prepare() did not run for this block")
    proj_mod = module.rel_logits_proj
    _require(not getattr(proj_mod, "_bv_presheared", False), "rel_logits_proj is already routed at entry")
    pending: dict[int, list] = {}
    def project(r, log_scaling_tau=None):
        _require(log_scaling_tau is None, "the prefill projection got a log-scaling tau (not this branch)")
        _require(r.dim() == 3 and r.stride(-1) == 1 and r.dtype == torch.bfloat16,
                 f"r is {tuple(r.shape)} strides {r.stride()} {r.dtype}")
        placeholder = torch.empty((), dtype=r.dtype, device=r.device).expand(r.shape[0], r.shape[1], EXTENT)
        pending[placeholder.untyped_storage().data_ptr()] = [placeholder, r, 0]
        return placeholder
    kernels = prefill_split._fa_backend()._fa_kernels
    _require(4 in kernels, f"the FA4 kernel table has versions {sorted(kernels)}, not 4")
    varlen, kvcache = kernels[4]
    def presheared(*args, **kw):
        bias = kw.get("rel_bias")
        entry = None
        if isinstance(bias, torch.Tensor) and bias.stride() == (0, 0, 0):
            entry = pending.get(bias.untyped_storage().data_ptr())
            _require(entry is not None, "a zero-stride rel bias that is not this call's placeholder reached FA4")
        if entry is None:
            return kvcache(*args, **kw)
        _require(tuple(bias.shape) == tuple(entry[0].shape),
                 f"the placeholder reached FA4 as {tuple(bias.shape)}, not {tuple(entry[0].shape)}")
        entry[2] += 1
        _require(not args and not kw.get("rel_bias_presheared") and kw.get("causal")
                 and kw.get("cu_seqlens_q") is not None and isinstance(kw.get("cache_seqlens"), torch.Tensor)
                 and kw.get("score_mod") is None and kw.get("pack_gqa") in (None, False),
                 "a placeholder reached a call outside the caller-sheared contract")
        left, right = tuple(kw.get("window_size") or (-1, -1))
        _require(right in (-1, 0), f"window_size {kw.get('window_size')}")
        r = entry[1]
        q = kw["q"]
        _require(q.shape[0] == r.shape[0] and q.shape[1] == r.shape[1], f"q {tuple(q.shape)} against r {tuple(r.shape)}")
        row_req = rel_proj_shear.row_requests(kw["cu_seqlens_q"], q.shape[0])
        sheared = rel_proj_shear.proj_presheared(r, psh, kw["cu_seqlens_q"], kw["cache_seqlens"], row_req,
                                                 window_left=None if left < 0 else left)
        call = {k: v for k, v in kw.items() if k not in ("rel_bias", "rel_bias_prep_cache")}
        return kvcache(**call, rel_bias=sheared, rel_bias_presheared=True)
    presheared._bv_presheared = True
    proj_mod.forward = project
    proj_mod._bv_presheared = True
    kernels[4] = (varlen, presheared)
    try:
        yield
        unused = sum(1 for e in pending.values() if e[2] == 0)
        _require(not unused, f"{unused} placeholder(s) never reached FA4's kvcache kernel")
    finally:
        kernels[4] = (varlen, kvcache)
        del proj_mod.forward
        del proj_mod._bv_presheared
