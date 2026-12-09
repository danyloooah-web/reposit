from __future__ import annotations
import contextlib
from sglang.srt.models.inkling_common.inkling2_attn import Inkling2Attention
from sglang.srt.models.inkling_common.inkling2_moe import Inkling2MoE
from bv_base import (bf16_combine, block_route, moe_route, prefill_split, presheared_bias, qkvr_split,
                              twoshot_prefill, verify_attn, window_attn)


def prepare_attn(module):
    if not isinstance(module, Inkling2Attention):
        raise TypeError(f"this bundle's attention node serves Inkling2Attention, got {type(module).__name__}")
    (window_attn if module.is_local else verify_attn).prepare(module)
    twoshot_prefill.prepare_attention()
    presheared_bias.prepare(module)
    qkvr_split.prepare(module)
    return module


def forward_attn(module, *args, **kwargs):
    forward_batch = kwargs.get("forward_batch", args[2] if len(args) > 2 else None)
    with contextlib.ExitStack() as routes:
        routes.enter_context((window_attn if module.is_local else verify_attn).routed())
        routes.enter_context(twoshot_prefill.attention_routed())
        routes.enter_context(presheared_bias.routed(module, forward_batch))
        routes.enter_context(qkvr_split.routed(module))
        if not module.is_local:
            routes.enter_context(prefill_split.routed())
        return module.forward(*args, **kwargs)


def prepare_moe(module):
    if not isinstance(module, Inkling2MoE):
        raise TypeError(f"this bundle's MoE node serves Inkling2MoE, got {type(module).__name__}")
    block_route.prepare(module)
    bf16_combine.prepare(module)
    twoshot_prefill.prepare_moe(module)
    moe_route.prepare(module)
    return module


def forward_moe(module, *args, **kwargs):
    with contextlib.ExitStack() as routes:
        routes.enter_context(block_route.routed())
        routes.enter_context(bf16_combine.routed())
        routes.enter_context(twoshot_prefill.combine_routed())
        routes.enter_context(moe_route.routed())
        return module.forward(*args, **kwargs)
