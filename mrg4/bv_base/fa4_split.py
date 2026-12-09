from __future__ import annotations
import torch
import triton
import triton.language as tl

PAGE = 128
SIDE_ROWS = (512, 28672)
_SIDE: dict = {}


def _side(device, rows):
    if not SIDE_ROWS[0] <= rows <= SIDE_ROWS[1]:
        return None
    s = _SIDE.get(device)
    if s is None and not torch.cuda.is_current_stream_capturing():
        try:
            from bv_core import gbench as _gb  # r4st: a registered side stream
            s = _SIDE[device] = _gb.side(device, "FA4S")
        except Exception:
            s = None
    return s


@triton.jit
def _merge(OF, LF, ON, LN, Out, Lse, H: tl.constexpr, HP: tl.constexpr, D: tl.constexpr, LSE_S0, LSE_S1):
    t = tl.program_id(0).to(tl.int64)
    h = tl.arange(0, HP)
    hm = h < H
    d = tl.arange(0, D)
    lf = tl.load(LF + h * LSE_S0 + t * LSE_S1, hm, other=float("-inf"))
    ln = tl.load(LN + h * LSE_S0 + t * LSE_S1, hm, other=0.0)
    ok = (lf == lf) & (lf > float("-inf")) & (lf < float("inf"))
    m = tl.where(ok, tl.maximum(lf, ln), ln)
    wf = tl.where(ok, tl.exp(lf - m), 0.0)
    wn = tl.exp(ln - m)
    s = wf + wn
    rows = (t * H + h[:, None]) * D + d[None, :]
    of = tl.load(OF + rows, hm[:, None], other=0.0)
    on = tl.load(ON + rows, hm[:, None], other=0.0)
    out = (tl.where(ok[:, None], of * wf[:, None], 0.0) + on * wn[:, None]) / s[:, None]
    tl.store(Out + rows, out.to(Out.dtype.element_ty), hm[:, None])
    tl.store(Lse + h * LSE_S0 + t * LSE_S1, m + tl.log(s), hm)


def splittable(kw: dict) -> bool:
    return (kw.get("rel_bias") is not None and not kw.get("rel_bias_presheared") and kw.get("causal")
            and tuple(kw.get("window_size") or (-1, -1)) == (-1, -1) and kw.get("page_table") is not None
            and isinstance(kw.get("cache_seqlens"), torch.Tensor) and kw.get("cu_seqlens_q") is not None
            and kw.get("k") is None and kw.get("v") is None and kw.get("qv") is None
            and kw.get("score_mod") is None and kw.get("mask_mod") is None and kw.get("sinks") is None
            and not kw.get("softcap") and kw.get("q_descale") is None and kw.get("k_descale") is None)


def split_kvcache(fa, gated=None, **kw):
    from bv_core import gfa
    q, table, lens, cu = kw["q"], kw["page_table"], kw["cache_seqlens"], kw["cu_seqlens_q"]
    extent = kw["rel_bias"].shape[-1]
    from bv_core import fsp
    far, table_near, near_lens = fsp.plan(table, lens, cu, extent)
    tokens, heads, dim = q.shape
    out_far = torch.empty((tokens, heads, dim), dtype=torch.float32, device=q.device)
    out_near = torch.empty_like(out_far)
    base = {k: v for k, v in kw.items() if k not in ("out", "return_softmax_lse", "rel_bias", "rel_bias_prep_cache",
                                                       "page_table", "cache_seqlens", "causal")}
    kw_far = dict(base, page_table=table, cache_seqlens=far, causal=False, return_softmax_lse=True, out=out_far)
    from bv_core import fa8m
    fa8m.begin(kw_far, near_lens)  # FA8M (LOSSY): the device-side plan of both calls, before the side stream forks
    try:
        side = _side(q.device, tokens)
        main = torch.cuda.current_stream(q.device)
        if side is not None:
            side.wait_stream(main)
        o_f, l_f, *_ = gfa.far(fa, **kw_far)
        with torch.cuda.stream(side):
            o_n, l_n, *_ = fa(**base, page_table=table_near, cache_seqlens=near_lens, causal=True,
                              rel_bias=kw["rel_bias"], rel_bias_prep_cache=kw.get("rel_bias_prep_cache"),
                              return_softmax_lse=True, out=out_near)
        if side is not None:
            main.wait_stream(side)
            l_n.record_stream(main)
    finally:
        fa8m.end()
    if gated is not None:
        return gfa.merge_gated(o_f, l_f, o_n, l_n, *gated)
    out = kw.get("out")
    if out is None:
        out = torch.empty((tokens, heads, dim), dtype=q.dtype, device=q.device)
    lse = torch.empty_like(l_n)
    s0, s1 = (l_n.stride(0), l_n.stride(1)) if l_n.shape[0] == heads else (l_n.stride(1), l_n.stride(0))
    _merge[(tokens,)](o_f, l_f, o_n, l_n, out.view(tokens, heads, dim), lse, heads, triton.next_power_of_2(heads),
                      dim, s0, s1, num_warps=4)
    return (out, lse) if kw.get("return_softmax_lse") else out
