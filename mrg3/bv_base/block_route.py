from __future__ import annotations
import contextlib
import torch
from sglang.kernels.ops.gemm import inkling2_marlin_sm90 as marlin

_STOCK_BLOCK = marlin._block_size
TABLE: tuple = ((1.375, 8), (4.0625, 16), (16.0, 32))


def _require(ok: bool, why: str) -> None:
    if not ok:
        raise RuntimeError(f"bundle Marlin block size: {why}")


def prepare(block) -> None:
    _require(TABLE != (), "the block-size table is not set (u4-marlin-sweep decides it)")
    _require(torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0), "measured on SM90 (H200) only")
    _require(block.experts.use_marlin, "not the SM90 Marlin path")


def _block_size(rows_per_expert):
    for upper, size in TABLE:
        if rows_per_expert <= upper:
            return size
    return _STOCK_BLOCK(rows_per_expert)


@contextlib.contextmanager
def routed():
    _require(marlin._block_size is _STOCK_BLOCK, "_block_size is not stock's at entry")
    marlin._block_size = _block_size
    try:
        yield
    finally:
        marlin._block_size = _STOCK_BLOCK
