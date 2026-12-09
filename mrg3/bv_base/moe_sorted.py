from __future__ import annotations
import torch
from bv_base import grouped
from bv_core import ovl
from bv_moe import cut as _cut


def _weights(marlin, experts, out_size, width, plan, scratch):
    ext = getattr(plan, "ext", None)
    got = ovl.unpacked(marlin[0], ext, experts, out_size, width, scratch)
    if got is not None:
        return got
    if ext is not None:
        return _cut.weights(marlin, out_size, width, plan, scratch, _cut._unpack_into)
    words, scales, _ = marlin
    return grouped.unpack(words, scales, scratch[: experts * out_size * width].view(experts, out_size, width))


def w13_sorted(xq, marlin, out_size, plan, top_k, scratch):
    words, scales, _ = marlin
    experts = words.shape[0] if getattr(plan, "ext", None) is None else plan.ext.n
    rows, width = xq.shape
    total = rows * top_k
    weights = _weights(marlin, experts, out_size, width, plan, scratch)
    xs = torch.empty((total, width), dtype=torch.bfloat16, device=xq.device)
    grouped._gather[(total,)](xq, plan.dst2src, plan.offsets, xs, top_k, experts, width, 512, num_warps=4)
    offs = (plan.offsets[1:] - plan.offsets[:1]).to(torch.int32)
    return torch._grouped_mm(xs, weights.transpose(-2, -1), offs=offs, out_dtype=torch.bfloat16)


def w13_rows(xs, marlin, out_size, plan, scratch):
    words, scales, _ = marlin
    experts = words.shape[0] if getattr(plan, "ext", None) is None else plan.ext.n
    width = xs.shape[1]
    weights = _weights(marlin, experts, out_size, width, plan, scratch)
    offs = (plan.offsets[1:] - plan.offsets[:1]).to(torch.int32)
    return torch._grouped_mm(xs, weights.transpose(-2, -1), offs=offs, out_dtype=torch.bfloat16)


def w2_rows(hidden_sorted, marlin, out_size, plan, scratch):
    words, scales, _ = marlin
    experts = words.shape[0] if getattr(plan, "ext", None) is None else plan.ext.n
    width = hidden_sorted.shape[1]
    weights = _weights(marlin, experts, out_size, width, plan, scratch)
    offs = (plan.offsets[1:] - plan.offsets[:1]).to(torch.int32)
    return torch._grouped_mm(hidden_sorted, weights.transpose(-2, -1), offs=offs, out_dtype=torch.bfloat16)


def w2_sorted(hidden_sorted, marlin, out_size, plan, scratch, out=None):
    words, scales, _ = marlin
    experts = words.shape[0] if getattr(plan, "ext", None) is None else plan.ext.n
    total, width = hidden_sorted.shape
    weights = _weights(marlin, experts, out_size, width, plan, scratch)
    offs = (plan.offsets[1:] - plan.offsets[:1]).to(torch.int32)
    res = torch._grouped_mm(hidden_sorted, weights.transpose(-2, -1), offs=offs, out_dtype=torch.bfloat16)
    if out is None:
        out = torch.empty((total, out_size), dtype=torch.bfloat16, device=hidden_sorted.device)
    grouped._scatter[(total,)](res, plan.dst2src, plan.offsets, out, experts, out_size, 512, num_warps=4)
    return out
