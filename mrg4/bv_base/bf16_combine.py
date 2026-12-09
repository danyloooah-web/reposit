from __future__ import annotations
import contextlib
import torch
from sglang.srt.models.inkling_common import inkling2_moe
from bv_core import pushar

_STOCK_INPUT = inkling2_moe.multicast_all_reduce_input
LINE = inkling2_moe.BF16_COMBINE_MIN_TOKENS


def _require(ok: bool, why: str) -> None:
    if not ok:
        raise RuntimeError(f"bundle BF16 combine: {why}")


def prepare(block) -> None:
    _require(torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0),
             "written for SM90 (H200) only")
    experts = block.experts
    _require(experts.use_marlin and experts.multicast_combine,
             f"not the SM90 Marlin path with a multicast combine (use_marlin {experts.use_marlin}, "
             f"multicast_combine {experts.multicast_combine})")
    _require(LINE == 512, f"stock's BF16 combine line moved to {LINE}")


def _input(group, shape, dtype):
    if dtype is torch.float32 and shape[0] > (pushar.LINE if pushar._S.small else LINE):
        dtype = torch.bfloat16
    return _STOCK_INPUT(group, shape, dtype)


@contextlib.contextmanager
def routed():
    _require(inkling2_moe.multicast_all_reduce_input is _STOCK_INPUT, "multicast_all_reduce_input is not stock's at entry")
    inkling2_moe.multicast_all_reduce_input = _input
    try:
        yield
    finally:
        inkling2_moe.multicast_all_reduce_input = _STOCK_INPUT
