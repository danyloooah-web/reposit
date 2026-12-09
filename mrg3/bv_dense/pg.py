import contextlib
import functools
import os
import torch
from bv_core import levlog, symm

PG_ON = True
KINDS = ("qkvr1", "qkvr3", "wo")
VARIANTS = ((40, 4), (72, 2))
MIN_GAIN, REPEATS, BIG = 1.04, 3, 1e6
EX_ON = True
TIMEOUT_MS = 120000
_CUH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pg.cuh")
DD_ON = True
DD_PARITY = None
DD_CTAS, DD_PIECE = 16, 16384
FLOOR, FLOOR_GAIN = (40, 64), 0.72
PIN = (("qkvr3", 24), ("qkvr3", 32))  # r4x19: taken whenever the ranks agree and the launch was timed (gain 1.15; under 1.04 in 3 of 189 boots)


class _S:
    mods = {}
    ok = None
    eq = False
    why = ""
    choice = {}
    best = {}
    tiles = {}
    served = 0
    said = set()
    ex = None
    ex_rows = frozenset()
    reduced = None
    dd = None
    side = {}


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_pg] {msg}", flush=True)


def _module(v):
    if v not in _S.mods:
        from sglang.kernels.jit.utils import load_jit
        bn, wc = VARIANTS[v]
        _S.mods[v] = load_jit("bv_pg", f"{bn}", cuda_files=[_CUH], cuda_wrappers=[(f, f"bv_pg::{f}<{bn}, {wc}>") for f in ("run", "run_ex")])
    return _S.mods[v]


def dd_module():
    if _S.dd is None:
        from sglang.kernels.jit.utils import load_jit
        _S.dd = load_jit("bv_dd", "v1", cuda_files=[os.path.join(os.path.dirname(_CUH), "dd.cuh")], cuda_wrappers=[("run", "bv_dd::run")])
    return _S.dd


@contextlib.contextmanager
def prefetched(layer, attn, pass_idx, forward_batch, rows):
    if not (DD_ON and pass_idx == 0 and attn is not None and layer.is_local and forward_batch.forward_mode.is_target_verify() and wants("qkvr1", rows)
            and (DD_PARITY is None or layer.layer_id % 2 == DD_PARITY)):
        yield
        return
    w = attn.qkvr.weight
    side = _S.side.get(w.device)
    if side is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("DD: the side stream is made on an eager visit, never under capture")
        from bv_core import gbench as _gb  # r4st: a registered side stream
        side = _S.side[w.device] = _gb.side(w.device, "PG")
    main = torch.cuda.current_stream(w.device)
    side.wait_stream(main)
    try:
        with torch.cuda.stream(side):
            w.record_stream(side)
            dd_module().run(w, w.numel() * w.element_size(), DD_CTAS, DD_PIECE)
        yield
    finally:
        main.wait_stream(side)


def tile_words(segs, bn, blocks):
    out = []
    for col0, ncols, src in segs:
        units, per = ncols // 8, bn // 8
        n = -(-units // per)
        base, extra = divmod(units, n)
        col = col0
        for i in range(n):
            u = base + (1 if i < extra else 0)
            out += [col | ((u * 8) << 16) | (src << 24) | (rb << 26) for rb in range(blocks)]
            col += u * 8
    return out


def segments(kind, n, ranges):
    if kind != "qkvr3":
        return ((0, n, 0),)
    k0, v0, end = ranges
    return ((0, k0, 0), (k0, v0 - k0, 1), (v0, end - v0, 2), (end, n - end, 0))


def _tiles(kind, v, rows, n, ranges, device, make=False):
    key = (kind, v, -(-rows // 64))
    if key not in _S.tiles and make:
        _S.tiles[key] = torch.tensor(tile_words(segments(kind, n, ranges), VARIANTS[v][0], key[2]), dtype=torch.int32, device=device)
    return _S.tiles.get(key)


def launch(kind, v, w, xs, out, tiles, pdl):
    p = [x.data_ptr() for x in (xs if len(xs) == 3 else xs * 3)]
    _S.mods[v].run(w, *p, out.data_ptr(), tiles.data_ptr(), int(tiles.numel()), int(xs[0].shape[0]), int(out.shape[1]), int(bool(pdl)))


def launch_ex(w, x, out, tiles, pdl, site):
    e = _S.ex
    _S.mods[0].run_ex(w, x.data_ptr(), out.data_ptr(), tiles.data_ptr(), int(tiles.numel()), int(x.shape[0]), int(out.shape[1]), int(bool(pdl)),
                      e[0].data_ptr(), e[1], e[2].data_ptr(), e[4], int(site) % 256, e[3], TIMEOUT_MS)


def _fits(x, k):
    return x.dim() == 2 and x.dtype == torch.bfloat16 and x.shape[1] == k and x.is_contiguous() and x.data_ptr() % 16 == 0


def _pick(kind, rows):
    if not PG_ON or not (_S.ok is True or (levlog.AB_ON and _S.eq)):
        return None
    arm = levlog.arm("PG")
    v = None if arm is False else _S.choice.get((kind, rows))
    if v is None and arm is True and _S.eq:
        v = _S.best.get((kind, rows))
    levlog.count("PG", v is not None)
    return v


def wants(kind, rows):
    if not PG_ON or kind is None:
        return False
    return (_S.ok is True and (kind, rows) in _S.choice) or (levlog.AB_ON and bool(_S.eq) and (kind, rows) in _S.best)


def project(module, sources, kind, rows, ranges, pdl):
    if kind is None or (kind, rows) not in _S.best:
        return None
    w = module.qkvr.weight
    xs = (sources.q, sources.k, sources.v) if kind == "qkvr3" else (sources.q,)
    if not all(_fits(x, w.shape[1]) and x.shape[0] == rows for x in xs):
        return None
    v = _pick(kind, rows)
    if v is None:
        return None
    n = w.shape[0]
    tiles = _tiles(kind, v, rows, n, ranges, w.device)
    if tiles is None:
        return None
    out = torch.empty((rows, n), dtype=w.dtype, device=w.device)
    launch(kind, v, w, xs, out, tiles, pdl)
    _S.served += 1
    p = out.split(module.split_sizes, dim=-1)[:6]
    return p[0], p[1], p[2], p[3], p[4], p[5]


def wo(w, flat, empty, pdl):
    rows = flat.shape[0]
    if ("wo", rows) not in _S.best or not _fits(flat, w.shape[1]):
        return None
    v = _pick("wo", rows)
    if v is None:
        return None
    tiles = _tiles("wo", v, rows, w.shape[0], None, w.device)
    if tiles is None:
        return None
    out = empty()
    launch("wo", v, w, (flat,), out, tiles, pdl)
    _S.served += 1
    return out


def claims(rows):
    return PG_ON and rows in _S.ex_rows and levlog.arm("PG") is not False


def wo_ex(w, x, empty, pdl, site):
    if not _fits(x, w.shape[1]):
        x = x.clone(memory_format=torch.contiguous_format)
    out = empty()
    launch_ex(w, x, out, _tiles("wo", 0, x.shape[0], w.shape[0], None, w.device), pdl, site)
    _S.served += 1
    _S.reduced = out.data_ptr()
    return out


def reduced(t):
    hit, _S.reduced = _S.reduced is not None and t.data_ptr() == _S.reduced, None
    return hit


def _prepare_ex(module, reduce_sum, group, rows_list, pdl):
    import torch.distributed._symmetric_memory as symm_mem
    w, dev = module.wo_ud.weight, module.wo_ud.weight.device
    n, k = w.shape
    flag, why, raw, hdl, launches, bad = torch.tensor([0.0, 1.0], device=dev), "", None, None, 0, 0
    def agreed(step):
        nonlocal why
        total, world = reduce_sum(flag.clone())
        ok = total[0].item() < 0.5 and total[1].item() > world - 0.5
        why = why or ("" if ok else f"a peer rank refused at {step}")
        return ok
    try:
        if not EX_ON or group.world_size != 2:
            raise ValueError("switch EX_ON off, or not two ranks")
        tiles = max(_tiles("wo", 0, rows, n, None, dev).numel() for rows in rows_list)
        region = tiles * 128 * ((VARIANTS[0][0] // 4 + 4) // 4 * 4)
        with torch.inference_mode(False), torch.no_grad():
            raw = symm_mem.empty(2 * region, dtype=torch.int32, device=dev)
    except Exception as exc:
        flag[0], why = 1.0, f"{type(exc).__name__}: {str(exc)[:200]}"
    if agreed("allocation"):
        try:
            with symm.no_multicast():
                hdl = symm_mem.rendezvous(raw, group=group.device_group)
            raw.zero_()
            torch.cuda.synchronize(dev)
            left = int(torch.count_nonzero(raw))
            if left:
                raise ValueError(f"{left} receive words non-zero")
            _S.ex = (raw, hdl.get_buffer(1 - int(hdl.rank), (raw.numel(),), torch.int32).data_ptr(), torch.zeros(tiles, dtype=torch.int32, device=dev), int(hdl.rank), region)
        except Exception as exc:
            flag[0], why = 1.0, f"{type(exc).__name__}: {str(exc)[:200]}"
    if agreed("the zeroed exchange"):
        try:
            g = torch.Generator(device="cpu").manual_seed(113 + 7 * int(hdl.rank))
            for rows in rows_list:
                x = (torch.randn((rows, k), generator=g) * 3).to(torch.bfloat16).to(dev)
                x[: rows // 8] = 0.0
                own = torch.nn.functional.linear(x, w).view(torch.int32)
                ref, _ = reduce_sum(torch.where(own == 0, 0x8000, own).view(torch.bfloat16).float())
                ref = ref.to(torch.bfloat16)
                tiles_r = _tiles("wo", 0, rows, n, None, dev)
                for rep in range(REPEATS):
                    out = torch.full((rows, n), float("nan"), dtype=w.dtype, device=dev)
                    launch_ex(w, x + 0, out, tiles_r, bool(pdl) and rep > 0, rows // 8)
                    launches += 1
                    bad += not torch.equal(out.view(torch.int16), ref.view(torch.int16))
            if bad:
                raise ValueError(f"{bad} of {launches} launches differ from the push's sum")
        except Exception as exc:
            flag[0], why = 1.0, f"{type(exc).__name__}: {str(exc)[:200]}"
    if agreed("the bit checks"):
        _S.ex_rows = frozenset(rows_list)
    else:
        _S.ex = None
    say(f"PG EX {'ON' if _S.ex_rows else 'OFF'}: " + (why or f"{launches} launches equal to the push's sum at {len(rows_list)} row counts; exchange {4 * raw.numel()} bytes"))
    levlog.line("PG", "exchange", on=bool(_S.ex_rows), why=why, launches=launches)


def _cases(module, rows, seed, ranges):
    w, o = module.qkvr.weight, module.wo_ud.weight
    g = torch.Generator(device="cpu").manual_seed(seed + rows)
    src = [(torch.randn((rows, w.shape[1]), generator=g) * 3).to(torch.bfloat16).to(w.device) for _ in range(3)]
    x = (torch.randn((rows, o.shape[1]), generator=g) * 3).to(torch.bfloat16).to(w.device)
    return {"qkvr1": (w, (src[0],)), "qkvr3": (w, tuple(src)), "wo": (o, (x,))}


def _reference(kind, w, xs, ranges):
    lin = torch.nn.functional.linear
    if kind != "qkvr3":
        return lin(xs[0], w)
    k0, v0, end = ranges
    q, k, v = lin(torch.cat(xs), w).view(3, xs[0].shape[0], w.shape[0])
    return torch.cat([q[:, :k0], k[:, k0:v0], v[:, v0:end], q[:, end:]], 1)


def prepare(module, reduce_sum, *, rows_list, ranges, serving, graph_us, pdl, capturing, group=None):
    if _S.ok is not None or capturing():
        return
    n_v, dev = len(VARIANTS), module.qkvr.weight.device
    slots = len(KINDS) * len(rows_list) * (1 + n_v)
    vec = torch.full((slots + 2,), BIG, dtype=torch.float32, device=dev)
    vec[slots], vec[slots + 1] = 0.0, 1.0
    eq, why, n = False, "", 0
    try:
        if not PG_ON:
            raise ValueError("switch PG_ON off")
        for v in range(n_v):
            _module(v)
        for i, rows in enumerate(rows_list):
            for j, (kind, (w, xs)) in enumerate(_cases(module, rows, 710, ranges).items()):
                ref = _reference(kind, w, xs, ranges)
                if not all(_fits(x, w.shape[1]) for x in xs):
                    raise ValueError(f"{kind}: the operands are not laid out as read")
                base = j * len(rows_list) * (1 + n_v) + i * (1 + n_v)
                for v in range(n_v):
                    tiles = _tiles(kind, v, rows, w.shape[0], ranges, dev, make=True)
                    for rep in range(REPEATS):
                        src = tuple(x + 0 for x in xs)
                        out = torch.full((rows, w.shape[0]), float("nan"), dtype=w.dtype, device=dev)
                        launch(kind, v, w, src, out, tiles, bool(pdl) and rep > 0)
                        n += 1
                        if not torch.equal(out.view(torch.int16), ref.view(torch.int16)):
                            raise ValueError(f"{kind}, {rows} rows, {VARIANTS[v][0]} columns: differs from F.linear")
                    out = torch.empty((rows, w.shape[0]), dtype=w.dtype, device=dev)
                    vec[base + 1 + v] = graph_us(functools.partial(launch, kind, v, w, xs, out, tiles, pdl), dev)
                vec[base] = graph_us(serving(kind, w, xs, rows), dev)
        eq = True
    except Exception as exc:
        why = f"{type(exc).__name__}: {str(exc)[:240]}"
        vec[:slots], vec[slots] = BIG, 1.0
    total, world = reduce_sum(vec)
    total = total.tolist()
    agreed = total[slots] < 0.5 and total[slots + 1] > world - 0.5
    cases = []
    for j, kind in enumerate(KINDS):
        for i, rows in enumerate(rows_list):
            t = total[j * len(rows_list) * (1 + n_v) + i * (1 + n_v):][: 1 + n_v]
            b = min(range(n_v), key=lambda v: t[1 + v])
            take = bool(agreed and (t[0] >= (FLOOR_GAIN if FLOOR[0] <= rows <= FLOOR[1] else MIN_GAIN) * t[1 + b] or ((kind, rows) in PIN and 0.0 < t[1 + b] < BIG)))
            if agreed:
                _S.best[(kind, rows)] = b
                cases.append([[kind, rows, VARIANTS[b][0]], round(t[0] / world, 2), round(t[1 + b] / world, 2), take])
            if take:
                _S.choice[(kind, rows)] = b
    _S.eq = bool(agreed and eq)
    _S.ok = bool(_S.eq and _S.choice)
    _S.why = why or (f"{n} launches equal to F.linear; kind rows: serving / own us (every rank's mean) " + ", ".join(f"{c[0][0]} {c[0][1]}: {c[1]} / {c[2]}{'+' if c[3] else ''}" for c in cases) if agreed else "a peer rank refused")
    levlog.line("PG", "timing", cases=cases, failed=why)
    levlog.line("PG", "verdict", ok=_S.ok, bits=_S.eq, why=_S.why)
    say(f"PG {'ON' if _S.ok else 'OFF (DG2 / cuBLAS)'}: {_S.why}")
    if _S.eq and group is not None:
        _prepare_ex(module, reduce_sum, group, rows_list, pdl)
