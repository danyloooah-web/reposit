from __future__ import annotations
import torch

PERM_ON = True
TEST_TOKENS = 48
HOT = {
    0: ((36, 24, 47, 46, 31, 62, 10, 41), (105, 126, 98, 77, 100, 83, 125, 67)),
    1: ((9, 38, 35, 55, 30, 3, 57, 46), (85, 69, 78, 84, 64, 95, 108, 80)),
    2: ((7, 51, 16, 5, 53, 4, 59, 58), (94, 115, 70, 96, 118, 77, 83, 73)),
    3: ((12, 44, 1, 51, 57, 53, 46, 49), (122, 71, 92, 106, 114, 83, 70, 65)),
    4: ((34, 41, 59, 33, 24, 56, 57, 17), (114, 113, 104, 90, 123, 107, 87, 103)),
    5: ((32, 54, 47, 28, 58, 12, 62, 43), (73, 100, 106, 117, 77, 92, 91, 70)),
    6: ((6, 63, 10, 37, 7, 29, 26, 27), (75, 109, 103, 96, 115, 120, 82, 92)),
    7: ((32, 43, 9, 1, 45, 62, 60, 34), (115, 122, 65, 87, 99, 111, 74, 85)),
    8: ((18, 32, 28, 21, 52, 34, 11, 46), (104, 99, 66, 92, 108, 112, 81, 76)),
    9: ((17, 38, 39, 41, 24, 2, 1, 46), (84, 65, 103, 95, 67, 111, 109, 93)),
    10: ((45, 44, 54, 6, 3, 12, 63, 29), (108, 126, 93, 67, 66, 84, 75, 90)),
    11: ((30, 21, 36, 60, 18, 1, 51, 39), (79, 82, 70, 106, 98, 81, 127, 92)),
    12: ((5, 41, 27, 57, 30, 21, 51, 50), (96, 99, 126, 68, 88, 72, 113, 87)),
    13: ((33, 36, 59, 42, 25, 23, 49, 63), (105, 86, 101, 70, 93, 123, 106, 121)),
    14: ((55, 41, 23, 56, 63, 44, 42, 50), (112, 71, 85, 127, 99, 89, 120, 101)),
    15: ((58, 6, 15, 1, 49, 44, 0, 2), (64, 67, 85, 75, 72, 107, 71, 88)),
    16: ((23, 1, 45, 44, 7, 38, 42, 12), (92, 64, 82, 94, 114, 119, 71, 89)),
    17: ((3, 41, 63, 43, 7, 47, 22, 36), (124, 105, 85, 104, 111, 74, 83, 100)),
    18: ((16, 62, 39, 19, 44, 24, 7, 45), (84, 85, 90, 67, 126, 92, 77, 115)),
    19: ((51, 18, 7, 17, 24, 63, 10, 31), (73, 91, 116, 121, 82, 101, 95, 119)),
    20: ((37, 23, 27, 53, 39, 19, 2, 57), (127, 125, 118, 72, 70, 114, 74, 112)),
    21: ((20, 56, 0, 43, 46, 10, 19, 21), (72, 126, 87, 75, 95, 84, 118, 101)),
    22: ((12, 36, 60, 15, 25, 33, 2, 24), (89, 114, 68, 102, 96, 112, 109, 81)),
    23: ((18, 58, 0, 38, 37, 6, 9, 40), (117, 69, 96, 89, 80, 93, 121, 99)),
}


class _S:
    done = {}
    notes = []
    moved = 0


def say(msg):
    print(f"[bv_perm] {msg}", flush=True)


def table(order, num_local, pairs=()):
    hot = HOT.get(order)
    if hot is None:
        return None
    now = {}
    for a, g in pairs:
        now[a], now[g] = g, a
    left, right = [], []
    for ranked in zip(*hot):
        for e in ranked:
            label = now.get(e, e)
            (left if label < num_local else right).append(label)
    for side, old in ((left, hot[0]), (right, hot[1])):
        side.extend([e for e in old if e not in side][:max(0, len(old) - len(side))])
        del side[len(old):]
    a = [e for e in range(num_local) if e not in left] + left[::-1]
    b = right + [e for e in range(num_local, 2 * num_local) if e not in right]
    return a + b


def valid(t, num_local):
    return t is not None and sorted(t[:num_local]) == list(range(num_local)) and sorted(t[num_local:]) == list(range(num_local, 2 * num_local))


def _w13(stock, experts, xq, ids):
    m90, nl, ng = stock.marlin_sm90, int(experts.w13_weight.shape[0]), int(experts.num_global_experts)
    start, flat = int(experts.ep_rank) * nl, ids.flatten()
    _, d2s, _, counts, offsets, *_ = stock.route_metadata(flat, torch.ones(flat.numel(), device=flat.device), start, nl, ng)
    out = m90.gemm(xq, experts._marlin["w13"], experts.output_sizes["w13"], m90.route(counts, offsets, flat.numel(), ids.shape[0], d2s), 8)
    live = (flat >= start) & (flat < start + nl)
    return torch.where(live[:, None], out, torch.zeros_like(out))


def _parts(gate, experts, local, every):
    out = []
    for name in ("w13", "w2"):
        for t in experts._marlin[name][:2]:
            out.append((t, t.index_select(0, local)))
    for t in (experts.w13_amax, experts.w2_amax):
        out.append((t.data, t.data.index_select(0, local)))
    out.append((gate.weight.data, gate.weight.data.index_select(0, every)))
    if gate.bias is not None:
        out.append((gate.bias.data, gate.bias.data.index_select(0, every)))
    return out


def prepare(module, order, fmt, agree, capturing, stock, pairs=()):
    experts, gate = module.experts, getattr(module, "gate", None)
    if not PERM_ON or id(experts) in _S.done or fmt != "nvfp4" or capturing():
        return
    _S.done[id(experts)] = False
    ok, why, parts = True, "", []
    try:
        nl, ng = int(experts.w13_weight.shape[0]), int(experts.num_global_experts)
        t = table(order, nl, pairs)
        marlin = experts._marlin
        ok = (valid(t, nl) and ng == 2 * nl and tuple(gate.weight.shape[:1]) == (ng,) and (gate.bias is None or gate.bias.numel() == ng) and experts.w13_amax.numel() == nl and experts.w2_amax.numel() == nl
              and experts.w13_amax.dim() == 1 and experts.w2_amax.dim() == 1 and all(x.shape[0] == nl for n in ("w13", "w2") for x in marlin[n][:2]) and all(bool((marlin[n][2] == marlin[n][2].reshape(-1)[0]).all()) for n in ("w13", "w2")))
        why = "" if ok else "no table or not a 64 + 64 Marlin module"
        if ok:
            dev, rank = gate.weight.device, int(experts.ep_rank)
            every = torch.tensor(t, dtype=torch.int64, device=dev)
            local = every[rank * nl: (rank + 1) * nl] - rank * nl
            g = torch.Generator(device=dev).manual_seed(1040 + order)
            x = torch.randn((TEST_TOKENS, gate.weight.shape[1]), generator=g, device=dev).to(gate.weight.dtype)
            xq = stock.experts_sm90.fake_quantize(x)[0]
            w0, i0 = gate(x)
            r0 = _w13(stock, experts, xq, i0)
            parts = _parts(gate, experts, local, every)
    except Exception as e:
        ok, why = False, f"{type(e).__name__}: {str(e)[:140]}"
    if not agree(experts, ok):
        _note(order, why or "a peer rank declined")
        return
    for dst, new in parts:
        dst.copy_(new)
    try:
        w1, i1 = gate(x)
        ok = torch.equal(every[i1.to(torch.int64)].to(i0.dtype), i0) and torch.equal(w1, w0)
        why = "" if ok else "the router's picks differ"
        if ok:
            r1 = _w13(stock, experts, xq, i1)
            ok = torch.equal(r1.view(torch.int16), r0.view(torch.int16))
            why = "" if ok else f"{int((r1 != r0).sum())} of {r0.numel()} w13 values differ"
    except Exception as e:
        ok, why = False, f"{type(e).__name__}: {str(e)[:140]}"
    if not agree(experts, ok):
        back = torch.empty_like(every)
        back[every] = torch.arange(every.numel(), device=every.device)
        for dst, old in _parts(gate, experts, back[rank * nl: (rank + 1) * nl] - rank * nl, back):
            dst.copy_(old)
        _note(order, "put back: " + (why or "a peer rank's check failed"))
        return
    _S.done[id(experts)] = True
    _S.moved += 1
    if _S.moved in (1, 20):
        say(f"PERM ON for {_S.moved} module(s): {len(HOT[order][0])} popular experts a rank next to the boundary; router picks and w13 rows equal at {TEST_TOKENS} rows")
    if _S.moved == 1:
        _log(True, "router picks and w13 rows equal before / after")


def _note(order, why):
    _S.notes.append((order, why))
    if len(_S.notes) <= 3:
        say(f"PERM OFF for module {order}: {why}")
    if len(_S.notes) == 1 and not _S.moved:
        _log(False, why)


def _log(ok, why):
    try:
        from bv_core import levlog
        levlog.line("PERM", "verdict", ok=ok, bits=True, why=why)
    except Exception:
        pass
