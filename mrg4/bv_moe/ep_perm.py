from __future__ import annotations
import hashlib
import torch
import torch.distributed as dist
from sglang.srt.models.inkling_common import inkling2_moe
from bv_moe import ep_perm_table

LOCAL, EXPERTS = 64, 128
_placed: dict = {}


def _require(ok: bool, why: str) -> None:
    if not ok:
        raise RuntimeError(f"EP placement: {why}")


def _key(block) -> str:
    raw = block.gate.bias.detach().float().cpu().contiguous().view(torch.uint8)
    return hashlib.sha256(bytes(raw.tolist())).hexdigest()[:16]


def _expert_slabs(experts, device) -> list:
    out = []
    for name in ("w13", "w2"):
        words, scales, global_scale = experts._marlin[name]
        out += [words, scales] + ([global_scale] if global_scale is not None else [])
    for t in (getattr(experts, "w13_amax", None), getattr(experts, "w2_amax", None)):
        if t is not None:
            out.append(t.data)
    views = []
    for t in out:
        _require(t.device == device and t.is_contiguous() and t.dim() >= 1 and t.shape[0] == LOCAL,
                 f"a per-expert tensor {tuple(t.shape)} {t.dtype} on {t.device} is not contiguous [{LOCAL}, ...] on "
                 f"{device}")
        v = t.view(torch.uint8).view(LOCAL, -1)
        _require(v.data_ptr() == t.data_ptr(), "a uint8 view does not share its tensor's storage")
        views.append(v)
    return views


def trades(block) -> tuple:
    entry = _placed.get(id(block))
    return ep_perm_table.SWAPS.get(entry[1], ()) if entry is not None and entry[1] is not None else ()


def place(block) -> None:
    entry = _placed.get(id(block))
    if entry is not None:
        _require(entry[1] is not None, "an earlier place() of this block did not finish: its tensors are half traded")
        return
    _require(not torch.cuda.is_current_stream_capturing(), "place() inside a CUDA graph capture")
    _require(block.gate.bias is not None, "a gate without a bias: the block's key is its bias")
    key = _key(block)
    layer = ep_perm_table.KEYS.get(key)
    _require(layer is not None, f"a MoE block whose gate bias hashes to {key}: not the checkpoint of ep_perm_table")
    pairs = ep_perm_table.SWAPS.get(layer, ())
    if not pairs:
        _placed[id(block)] = (block, layer)
        return
    experts, gate = block.experts, block.gate
    _require(experts.ep_size == 2 and experts.num_global_experts == EXPERTS and experts.w13_weight.shape[0] == LOCAL,
             f"layer {layer}: EP {experts.ep_size}, {experts.num_global_experts} experts, "
             f"{experts.w13_weight.shape[0]} a rank: the table is for EP2 x {LOCAL}")
    _require(experts.use_marlin and bool(experts._marlin), f"layer {layer}: not the SM90 Marlin experts")
    _require(len({a for a, _ in pairs}) == len(pairs) and len({g for _, g in pairs}) == len(pairs)
             and all(0 <= a < LOCAL <= g < EXPERTS for a, g in pairs),
             f"layer {layer}: the table is not a set of disjoint swaps")
    group = inkling2_moe.get_parallel().moe_ep_group
    _require(group.world_size == 2 and group.rank_in_group == experts.ep_rank,
             f"layer {layer}: EP group of {group.world_size}, rank {group.rank_in_group}, "
             f"expert rank {experts.ep_rank}")
    _require(getattr(group, "cpu_group", None) is not None, f"layer {layer}: the EP group has no CPU (gloo) group")
    device = gate.weight.device
    rank = experts.ep_rank
    slabs = _expert_slabs(experts, device)
    _placed[id(block)] = (block, None)
    perm = torch.arange(EXPERTS, device=device)
    for a, g in pairs:
        perm[a], perm[g] = g, a
    for t in (gate.weight.data, gate.bias.data):
        _require(t.is_contiguous() and t.shape[0] == EXPERTS and t.device == device,
                 f"layer {layer}: gate tensor {tuple(t.shape)} on {t.device}")
        t.copy_(t.index_select(0, perm))
    mine = torch.tensor([a if rank == 0 else g - LOCAL for a, g in pairs], dtype=torch.long, device=device)
    sizes = [len(pairs) * v.shape[1] for v in slabs]
    send = torch.empty(sum(sizes), dtype=torch.uint8)
    at = 0
    for v, n in zip(slabs, sizes):
        send[at:at + n].copy_(v.index_select(0, mine).reshape(-1))
        at += n
    both = [torch.empty_like(send), torch.empty_like(send)]
    dist.all_gather(both, send, group=group.cpu_group)
    peer, at = both[1 - rank], 0
    for v, n in zip(slabs, sizes):
        v.index_copy_(0, mine, peer[at:at + n].view(len(pairs), v.shape[1]).to(device))
        at += n
    _require(at == peer.numel(), f"layer {layer}: unpacked {at} of {peer.numel()} bytes")
    torch.cuda.current_stream(device).synchronize()
    _placed[id(block)] = (block, layer)
    print(f"EP placement: rank {rank} layer {layer}: {len(pairs)} experts traded in place "
          f"({send.numel()} B a rank through the EP group's gloo group)", flush=True)
