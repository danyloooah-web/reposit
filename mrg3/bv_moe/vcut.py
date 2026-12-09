import contextlib
import os
import threading
import torch
from bv_core import levlog
from bv_moe import cut, mdg2, rfu
from bv_moe import pipe

VCUT_ON = True
GPDL = 1
TOL_MAX, TOL_MEAN, REPEATS = 2e-2, 2e-3, 4
TEST_TOKENS = (24, 64)
_DIR = os.path.dirname(os.path.abspath(__file__))


class _Shape:
    def __init__(self, n):
        self.shape = (n,)


class Proxy:
    def __init__(self, module, ext):
        self.real, self.rank, self.ext = module, ext.rank, ext
        self.n, self.num_local, self.k, self.first_expert = ext.n, ext.num_local, ext.k, ext.a
        self.ep_rank, self.num_global_experts = 0, int(module.num_global_experts)
        self.w13_weight = _Shape(ext.n)
        self.w13_amax, self.w2_amax = ext.w13_amax, ext.w2_amax
        self.w13_outer_scale_denominator, self.w2_outer_scale_denominator = module.w13_outer_scale_denominator, module.w2_outer_scale_denominator
        self.gate_cap, self.up_cap, self.output_sizes = module.gate_cap, module.up_cap, module.output_sizes
        self.multicast_combine, self._identity, self.native_sm120 = module.multicast_combine, module._identity, False
        self._marlin, self.arrays, self.s3 = {}, {}, {}
        for name, (n, k) in mdg2._SHAPE.items():
            words, scales, gscale = module._marlin[name]
            r_words, r_scales = ext.remote[(n, k)]
            own, far = (words, scales), (r_words, r_scales)
            first, second = (own, far) if ext.rank == 0 else (far, own)
            self.arrays[name] = (*first, *second)
            self.s3[name] = pipe.fits(first[1], second[1])
            g = gscale.view(-1)
            self._marlin[name] = (words, scales, g[:1].expand(ext.n).contiguous())
        self.lo, self.hi = ext.num_local - ext.k, ext.num_local + ext.k
        self.outside = 2 * ext.num_local - 1 if ext.rank == 0 else 0


class _S:
    mods = {}
    rfx = None
    gemm = {}
    threads = []
    ok = None
    eq = False
    why = ""
    ticket = {}
    tested = 0
    worst = 0.0
    off = []
    served = 0
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_vcut] {msg}", flush=True)


def _load(name):
    from sglang.kernels.jit.utils import load_jit
    try:
        if name == "rfx":
            _S.gemm[name] = load_jit("bv_rfx", str(rfu.THREADS), cuda_files=[os.path.join(_DIR, "rfx.cuh")], cuda_wrappers=[("run", f"bv_rfx::run<{rfu.THREADS}>")])
        else:
            args = mdg2._ARGS[name]
            _S.gemm[name] = load_jit("bv_mdg2x", args.replace(", ", "x"), cuda_files=[os.path.join(_DIR, "mdg2x.cuh")], cuda_wrappers=[("run", f"bv_mdg2x::run<{args}>"), ("run3", f"bv_mdg2x::run<{args}, true>")])
    except Exception as exc:
        _S.gemm[name] = exc


def prebuild():
    if _S.threads or not VCUT_ON or not torch.cuda.is_available():
        return
    for name in ("rfx", "w13", "w2"):
        t = threading.Thread(target=_load, args=(name,), daemon=True, name="bv_vcut_build")
        _S.threads.append(t)
        t.start()


def build():
    prebuild()
    for t in _S.threads:
        t.join()
    for name in ("rfx", "w13", "w2"):
        if name not in _S.gemm:
            _load(name)
        if isinstance(_S.gemm[name], Exception):
            raise _S.gemm[name]
    _S.rfx = _S.gemm["rfx"]


def launch_route(partials, bias, route_scale, global_scale, first, n, rank, lo, hi, outside, block):
    m, dev = partials.shape[1], partials.device
    new = lambda *s, dtype=torch.int32: torch.empty(s, dtype=dtype, device=dev)
    blocks = -(-m * rfu.TOP_K // block) + n
    ids, weights, d2s, counts, offsets, ids2 = new(m, rfu.TOP_K), new(m, rfu.TOP_K, dtype=torch.float32), new(m * rfu.TOP_K), new(n), new(n + 1), new(m, rfu.TOP_K)
    sorted_ids, expert_ids, num_padded = new(blocks * block), new(blocks), new(1)
    one = global_scale.view(1)
    _S.rfx.run(partials, one if bias is None else bias, one, ids, weights, d2s, counts, offsets, sorted_ids, expert_ids, num_padded, _S.ticket[str(dev)], ids2,
               float(route_scale), int(bias is not None), int(first), int(block), int(rank), int(lo), int(hi), int(outside), 0)
    return ids, weights, ids2, (d2s, counts, offsets, (sorted_ids, expert_ids, num_padded, int(block)))


def claims(experts, tokens, block):
    p = _S.mods.get(id(experts))
    if not VCUT_ON or p is None or _S.ok is None or block != mdg2.BLOCK or not mdg2.MIN_TOKENS <= tokens <= mdg2.MAX_TOKENS or _S.rfx is None:
        return None
    arm = levlog.arm("VCUT")
    on = arm is not False and ((_S.ok is True and mdg2._S.ok is True and mdg2.takes(tokens)) or (arm is True and _S.eq))
    levlog.count("VCUT", on)
    return p if on else None


@contextlib.contextmanager
def routed(stock, p, block):
    got, real = [], stock.route_topk
    def route_topk(partials, bias, topk, route_scale=None, global_scale=None):
        if topk == rfu.TOP_K and route_scale is not None and global_scale is not None and partials.dim() == 3 and partials.is_contiguous() and (bias is None or bias.is_contiguous()) and not got:
            ids, weights, ids2, meta = launch_route(partials, bias, route_scale, global_scale, p.first_expert, p.n, p.rank, p.lo, p.hi, p.outside, block)
            got.append((ids2, meta))
            _S.served += 1
            return None, ids, weights
        return real(partials, bias, topk, route_scale, global_scale)
    stock.route_topk = route_topk
    try:
        yield got
    finally:
        stock.route_topk = real


def gemm(p, name, xq, routing, top_k, out=None, prepare_only=0):
    w0, s0, w1, s1 = p.arrays[name]
    sorted_ids, expert_ids, num_padded, _ = routing
    out = torch.empty((xq.shape[0] * top_k, mdg2._SHAPE[name][0]), dtype=torch.bfloat16, device=xq.device) if out is None else out
    if not prepare_only:
        from bv_moe import scb
        if scb.verify(p, name, xq, routing, top_k, out) is not None:
            return out
        from bv_moe import r4dm
        if r4dm.gemm(p, name, xq, routing, top_k, out):
            return out
    if prepare_only:
        _S.gemm[name].run3(xq, w0, s0, w1, s1, p._marlin[name][2], out, sorted_ids, expert_ids, num_padded, int(top_k), 1)
    fn = _S.gemm[name].run3 if not prepare_only and pipe.new(p.s3.get(name, False)) else _S.gemm[name].run
    fn(xq, w0, s0, w1, s1, p._marlin[name][2], out, sorted_ids, expert_ids, num_padded, int(top_k), 1 if prepare_only else 2 * GPDL)
    return out


def boundary(rows, block, lo, hi):
    blocks = (rows + block - 1) // block
    first = torch.cumsum(blocks, 0) - blocks
    return lo + int((2 * first[lo:hi] + blocks[lo:hi] <= blocks.sum()).sum())


def reference(stock, partials, bias, scale, one, p, block):
    _, ids, weights = stock.route_topk(partials, bias, rfu.TOP_K, scale, one)
    flat, ng = ids.flatten().to(torch.int64), p["ng"]
    rows = torch.bincount(flat, minlength=ng)
    b = boundary(rows.cpu(), block, p["lo"], p["hi"])
    own = (flat < b) if p["rank"] == 0 else (flat >= b)
    ids2 = torch.where(own, flat, torch.full_like(flat, p["outside"])).to(torch.int32).view(ids.shape)
    d2s = torch.sort(flat, stable=True).indices
    first, n = p["first"], p["n"]
    glob = torch.zeros(ng + 1, dtype=torch.int64, device=flat.device)
    glob[1:] = torch.cumsum(rows, 0)
    mine = torch.arange(first, first + n, device=flat.device)
    live = (mine < b) if p["rank"] == 0 else (mine >= b)
    counts = torch.where(live, rows[mine], torch.zeros_like(rows[mine]))
    total_rows = flat.numel()
    max_blocks = -(-total_rows // block) + n
    sorted_ids = torch.full((max_blocks * block,), total_rows, dtype=torch.int64)
    expert_ids = torch.full((max_blocks,), -1, dtype=torch.int64)
    at, d2s_h, glob_h, counts_h = 0, d2s.cpu(), glob.cpu(), counts.cpu()
    for e in range(n):
        c = int(counts_h[e])
        for k in range(0, c, block):
            take = d2s_h[int(glob_h[first + e]) + k: int(glob_h[first + e]) + min(k + block, c)]
            sorted_ids[at * block: at * block + take.numel()] = take
            expert_ids[at] = e
            at += 1
    dev = flat.device
    i32 = lambda t: t.to(dtype=torch.int32, device=dev)
    return ids, weights, ids2, (i32(d2s), i32(counts), i32(glob[first: first + n + 1]), (i32(sorted_ids), i32(expert_ids), i32(torch.tensor([at * block])), block))


def _flat(t):
    return (t[0], t[1], t[2], *t[3][:3], *t[3][3][:3])


def _check_route(stock, gate, p, device):
    g = torch.Generator(device=device).manual_seed(630)
    one, scale, ng, n = gate._one, gate.route_scale, p.num_global_experts, 0
    for tokens in (16, 24, 40, 56, 64, 72, 95):
        for groups in (1, 3):
            for kind in (0, 1, 2, 3):
                x = torch.randn((groups, tokens, ng), generator=g, device=device) * (3.0 / groups)
                if kind == 1:
                    x = x[:, ::8].repeat_interleave(8, 1)[:, :tokens].contiguous()
                if kind >= 2:
                    x[:, :, (slice(0, 24) if kind == 2 else slice(ng - 24, ng))] += 4.0 / groups
                for rank in (0, 1):
                    q = dict(rank=rank, first=0 if rank == 0 else p.num_local - p.k, n=p.n, lo=p.lo, hi=p.hi, outside=ng - 1 if rank == 0 else 0, ng=ng)
                    want = reference(stock, x, gate.bias, scale, one, q, mdg2.BLOCK)
                    for _ in range(REPEATS):
                        noise = torch.empty(tokens * 96, dtype=torch.int32, device=device).random_()
                        del noise
                        got = launch_route(x + 0.0, gate.bias, scale, one, q["first"], p.n, rank, p.lo, p.hi, q["outside"], mdg2.BLOCK)
                        if not all(torch.equal(a, b) for a, b in zip(_flat(got), _flat(want))):
                            bad = [i for i, (a, b) in enumerate(zip(_flat(got), _flat(want))) if not torch.equal(a, b)]
                            return False, f"{tokens} tokens, {groups} groups, kind {kind}, rank {rank}: outputs {bad} differ from the reference"
                    n += 1
    if int(_S.ticket[str(device)].item()) != 0:
        return False, "the ticket is not zero after the launches"
    return True, f"{n} routes equal to the reference"


def _check_gemm(stock, p, device):
    m90, worst = stock.marlin_sm90, 0.0
    g = torch.Generator(device=device).manual_seed(631)
    rest = 64
    flat = torch.arange(rest * 8, device=device) % p.n
    counts = torch.bincount(flat, minlength=p.n)
    d2s = torch.sort(flat, stable=True).indices.to(torch.int32)
    off = torch.zeros(p.n + 1, dtype=torch.int64, device=device)
    off[1:] = torch.cumsum(counts, 0)
    for name, x, top in (("w13", (torch.randn((rest, 2304), generator=g, device=device) * 0.6).to(torch.bfloat16), 8), ("w2", (torch.randn((rest * 8, 1152), generator=g, device=device) * 0.4).to(torch.bfloat16), 1)):
        r = m90.route(counts.to(torch.int32), off.to(torch.int32), flat.numel(), rest, d2s, block_size=mdg2.BLOCK)
        got = gemm(p, name, x, r, top)
        for _ in range(REPEATS):
            buf = torch.empty_like(got).normal_()
            if not torch.equal(gemm(p, name, x, r, top, out=buf), got):
                return False, f"{name}: repeated launches differ"
        w0, s0, w1, s1 = p.arrays[name]
        n0 = w0.shape[0]
        for first, words, scales in ((0, w0, s0), (n0, w1, s1)):
            m = words.shape[0]
            c, o = counts[first: first + m].to(torch.int32), off[first: first + m + 1].to(torch.int32)
            rr = m90.route(c.contiguous(), o.contiguous(), flat.numel(), rest, d2s, block_size=mdg2.BLOCK)
            want = m90.gemm(x, (words, scales, p._marlin[name][2][:m].contiguous()), mdg2._SHAPE[name][0], rr, top)
            live = (flat >= first) & (flat < first + m)
            a, b = got[live].float(), want[live].float()
            if not bool(torch.isfinite(a).all()):
                return False, f"{name}: non-finite rows"
            worst = max(worst, float(((a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-12)).max()))
    return worst <= mdg2.MAX_ROW, f"GEMM rows worst {worst:.1e} (tol {mdg2.MAX_ROW:g})"


def prepare(stock, gate, experts, agree, group_sum, capturing, forward_source, fmt):
    if not VCUT_ON or fmt != "nvfp4" or capturing() or _S.ok is False:
        return
    ext = cut._S.mods.get(id(experts))
    if not agree(experts, ext is not None and (_S.ok is None or _S.rfx is not None)):
        return
    if _S.ok is None:
        ok, why = False, ""
        try:
            device = experts._marlin["w13"][0].device
            if not (rfu._S.eq and mdg2._S.eq and mdg2.layout(experts) and gate.topk == rfu.TOP_K and int(experts.num_global_experts) <= 128 and gate.route_scale is not None):
                raise ValueError("RFU or MDG2 did not pass")
            build()
            _S.ticket[str(device)] = torch.zeros(1, dtype=torch.int32, device=device)
            p = Proxy(experts, ext)
            for name in ("w13", "w2"):
                g = experts._marlin[name][2].view(-1)
                if not bool((g == g[0]).all()):
                    raise ValueError("the experts' global scales differ")
                one = torch.zeros(8, dtype=torch.int32, device=device)
                gemm(p, name, torch.zeros((16 if name == "w13" else 128, mdg2._SHAPE[name][1]), dtype=torch.bfloat16, device=device), (one, one[:1], one[:1], mdg2.BLOCK), 8 if name == "w13" else 1, prepare_only=1)
            ok, why = _check_route(stock, gate, p, device)
            if ok:
                ok, w2 = _check_gemm(stock, p, device)
                why += "; " + w2
                pipe.prepare(lambda name, x, r, top, fn, out: (_S.gemm[name].run3 if fn == "run3" else _S.gemm[name].run)(x, *p.arrays[name], p._marlin[name][2], out, r[0], r[1], r[2], top, 0), stock, p, device)
        except Exception as exc:
            ok, why = False, f"{type(exc).__name__}: {str(exc)[:240]}"
        ok = bool(agree(experts, ok))
        _S.eq, _S.ok, _S.why = ok, (None if ok else False), why
        if not ok:
            levlog.line("VCUT", "verdict", ok=False, bits=False, why=why)
            say(f"VCUT OFF (the fixed split): {why}")
            return
        _S.ok = True
    ok, why, err, mean = True, "", 0.0, 0.0
    p, mine = None, []
    try:
        p = Proxy(experts, ext)
        for name in ("w13", "w2"):
            g = experts._marlin[name][2].view(-1)
            if not bool((g == g[0]).all()):
                raise ValueError("the experts' global scales differ")
        for tokens in TEST_TOKENS:
            gc = torch.Generator(device="cpu").manual_seed(6300 + tokens + _S.tested)
            x = (torch.randn(tokens, 2304, generator=gc) * (torch.rand(tokens, 1, generator=gc) * 2 + 0.1)).to(device=experts.w13_amax.device, dtype=torch.bfloat16)
            logits = (torch.randn(1, tokens, p.num_global_experts, generator=gc) * 2 + torch.randn(1, 1, p.num_global_experts, generator=gc) * 1.6).to(x.device)
            _, ids, w = stock.route_topk(logits, gate.bias, rfu.TOP_K, gate.route_scale, gate._one)
            _, w_c, ids2, meta = launch_route(logits, gate.bias, gate.route_scale, gate._one, p.first_expert, p.n, p.rank, p.lo, p.hi, p.outside, mdg2.BLOCK)
            fixed = forward_source(experts, "nvfp4", x, w, ids, True, "stock", partial_only=True).float()
            cut_sum = forward_source(p, "nvfp4", x, w_c, ids2, True, ("block", mdg2.BLOCK), partial_only=True, meta=meta).float()
            mine.append((fixed.clone(), cut_sum.clone()))
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:200]}"
    if not agree(experts, ok):
        _S.off.append(why or "a peer rank failed its chain")
        say(f"VCUT OFF for module {_S.tested}: {_S.off[-1]}")
        _S.tested += 1
        return
    sums = [(group_sum(got)[0], group_sum(fixed)[0]) for fixed, got in mine]
    try:
        for a, b in sums:
            rel = (a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-12)
            err, mean = max(err, float(rel.max())), max(mean, float(rel.mean()))
            ok = ok and bool(torch.isfinite(a).all())
        ok = ok and err <= TOL_MAX and mean <= TOL_MEAN
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:200]}"
    ok = bool(agree(experts, ok))
    _S.tested += 1
    _S.worst = max(_S.worst, err)
    if ok:
        _S.mods[id(experts)] = p
        if len(_S.mods) in (1, 20):
            _S.why = _S.why.split(" | ")[0] + f" | {len(_S.mods)} module(s), whole chain worst row {_S.worst:.1e} (tol {TOL_MAX:g}), mean {mean:.1e} (tol {TOL_MEAN:g})"
            levlog.line("VCUT", "verdict", ok=True, bits=_S.eq, why=_S.why)
            say(f"VCUT ON: {_S.why}")
    else:
        _S.off.append(why or f"rows differ: worst {err:.1e}, mean {mean:.1e}")
        say(f"VCUT OFF for module {_S.tested - 1}: {_S.off[-1]}")
