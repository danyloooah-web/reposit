from __future__ import annotations
import contextlib
import torch
from sglang.kernels.ops.communication import inkling2_comm
from sglang.srt.models.inkling_common import inkling2_moe
from bv_core import ovl, pushar, spe

try:
    from bv_core import arf
except ImportError:
    arf = None
_STOCK_MOE = inkling2_moe.multicast_all_reduce
_STOCK_COMM = inkling2_comm.multicast_all_reduce


def _require(ok: bool, why: str) -> None:
    if not ok:
        raise RuntimeError(f"bundle two-shot prefill all-reduce: {why}")


def prepare(world: int) -> None:
    _require(torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0),
             "written for SM90 (H200) only")
    _require(hasattr(torch.ops.symm_mem, "two_shot_all_reduce_"), "this torch has no symm_mem two_shot_all_reduce_")
    _require(_STOCK_MOE is _STOCK_COMM, "the MoE module's multicast_all_reduce is not inkling2_comm's")
    _require(world == 2, f"the bit-exact argument holds for two ranks, the group has {world}")


def prepare_moe(block) -> None:
    experts = block.experts
    _require(experts.use_marlin and experts.multicast_combine,
             f"not the SM90 Marlin path with a multicast combine (use_marlin {experts.use_marlin}, "
             f"multicast_combine {experts.multicast_combine})")
    prepare(inkling2_moe.get_parallel().moe_ep_group.world_size)


def prepare_attention() -> None:
    prepare(inkling2_moe.get_parallel().attn_tp_group.world_size)


def _reduce(x, group):
    if arf is not None and arf.reduced(x):
        return x
    if pushar.serves(x, group):
        return pushar.reduce(x)
    if group.world_size == 2 and x.dtype is torch.bfloat16:
        ovl.fire()
        if spe.defers(x, group):
            return x
        torch.ops.symm_mem.two_shot_all_reduce_(x.view(-1), "sum", group.device_group.group_name)
        return x
    return _STOCK_COMM(x, group)


@contextlib.contextmanager
def _swapped(module, stock):
    _require(module.multicast_all_reduce is stock, f"{module.__name__}.multicast_all_reduce is not stock's at entry")
    module.multicast_all_reduce = _reduce
    try:
        yield
    finally:
        module.multicast_all_reduce = stock


def combine_routed():
    return _swapped(inkling2_moe, _STOCK_MOE)


def attention_routed():
    return _swapped(inkling2_comm, _STOCK_COMM)
