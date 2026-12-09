from __future__ import annotations
import contextlib
import torch
import triton
import triton.language as tl
from sglang.srt.model_executor.forward_context import get_attn_backend
from bv_base import fa4_split

MIN_Q = 512
QB = 8192
BB = 128
PB = 1024


def _require(ok: bool, why: str) -> None:
    if not ok:
        raise RuntimeError(f"bundle prefill split: {why}")


@triton.jit(do_not_specialize=("CU", "SEQK", "TABLE", "CU_OUT", "SEQK_OUT", "TABLE_OUT", "batch", "nb", "pages", "t_s0", "o_s0"))
def _qblocks(CU, SEQK, TABLE, CU_OUT, SEQK_OUT, TABLE_OUT, batch, nb, pages, t_s0, o_s0,
             QB: tl.constexpr, BB: tl.constexpr, PB: tl.constexpr):
    j = tl.program_id(0)
    r = tl.arange(0, BB)
    live = r < batch
    start = tl.load(CU + r, mask=live, other=0)
    end = tl.load(CU + r + 1, mask=live, other=0)
    blocks = tl.where(live, (end - start + QB - 1) // QB, 0)
    ends = tl.cumsum(blocks, 0)
    req = tl.minimum(tl.sum(tl.where(live & (ends <= j), 1, 0), 0), batch - 1)
    own = r == req
    first = tl.sum(tl.where(own, ends - blocks, 0), 0)
    q0 = tl.sum(tl.where(own, start, 0), 0)
    q1 = tl.sum(tl.where(own, end, 0), 0)
    lo = tl.minimum(q0 + (j - first) * QB, q1)
    hi = tl.minimum(lo + QB, q1)
    tl.store(CU_OUT + j, lo)
    tl.store(SEQK_OUT + j, tl.load(SEQK + req) - (q1 - q0) + (hi - q0))
    if j == nb - 1:
        tl.store(CU_OUT + nb, tl.load(CU + batch))
    p = tl.arange(0, PB)
    for p0 in range(0, pages, PB):
        m = p0 + p < pages
        tl.store(TABLE_OUT + j.to(tl.int64) * o_s0 + p0 + p, tl.load(TABLE + req.to(tl.int64) * t_s0 + p0 + p, m), m)


def blocked(kw: dict) -> dict:
    max_q = kw["max_seqlen_q"]
    if max_q <= QB:
        return kw
    cu, lens, table = kw["cu_seqlens_q"], kw["cache_seqlens"], kw["page_table"]
    batch, pages = lens.shape[0], table.shape[1]
    _require(cu.dtype == lens.dtype == table.dtype == torch.int32 and tuple(cu.shape) == (batch + 1,) and table.dim() == 2 and table.shape[0] == batch
             and table.stride(1) == 1 and 0 < batch <= BB, f"query blocks need one int32 batch of at most {BB}: {tuple(cu.shape)} {tuple(lens.shape)} {tuple(table.shape)}")
    nb = min(kw["q"].shape[0] // QB + batch, batch * -(-max_q // QB))
    cu_b = torch.empty(nb + 1, dtype=torch.int32, device=cu.device)
    lens_b = torch.empty(nb, dtype=torch.int32, device=cu.device)
    table_b = torch.empty((nb, pages), dtype=torch.int32, device=cu.device)
    _qblocks[(nb,)](cu, lens, table, cu_b, lens_b, table_b, batch, nb, pages, table.stride(0), table_b.stride(0),
                    QB=QB, BB=BB, PB=PB, num_warps=4)
    return {**kw, "cu_seqlens_q": cu_b, "cache_seqlens": lens_b, "page_table": table_b, "max_seqlen_q": min(QB, max_q),
            "cu_seqlens_k_new": None, "rel_bias_prep_cache": None}


def warm(device) -> None:
    z = torch.zeros((QB + 1,), dtype=torch.int32, device=device)
    blocked(dict(q=z, max_seqlen_q=QB + 1, cu_seqlens_q=torch.tensor([0, QB + 1], dtype=torch.int32, device=device),
                 cache_seqlens=z[:1], page_table=z[:1].view(1, 1)))


def _fa_backend():
    backend = get_attn_backend()
    if hasattr(backend, "_fa_kernels"):
        return backend
    inner = getattr(backend, "full_attn_backend", None)
    _require(inner is not None and hasattr(inner, "_fa_kernels"),
             f"the active attention backend {type(backend).__name__} has no FA4 kernel table")
    return inner


@contextlib.contextmanager
def routed():
    kernels = _fa_backend()._fa_kernels
    _require(4 in kernels, f"the FA4 kernel table has versions {sorted(kernels)}, not 4")
    varlen, kvcache = kernels[4]
    _require(not getattr(kvcache, "_bv_split", False), "the FA4 kvcache kernel is already split's at entry")
    def split(*args, **kw):
        if not args and fa4_split.splittable(kw) and (kw.get("max_seqlen_q") or 0) >= MIN_Q:
            from bv_core import fa8m, gfa
            fa8m.note(kw)
            return gfa.split(fa4_split.split_kvcache, kvcache, blocked(kw))
        return kvcache(*args, **kw)
    split._bv_split = True
    kernels[4] = (varlen, split)
    try:
        yield
    finally:
        kernels[4] = (varlen, kvcache)
