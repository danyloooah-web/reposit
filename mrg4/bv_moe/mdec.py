import os
import torch

MDEC_VARIANTS = {
    "a": (12, 4, 6, 24, 9),
    "b": (18, 2, 8, 16, 9),
    "c": (12, 4, 6, 32, 1),
}
MDEC_BANDS = {}
MDEC_SPLIT_PAIRS_PER_SLOT = 6
MDEC_TEST_TOKENS = (9, 16, 64, 128, 256, 512)
MDEC_EAGER_CHECKS = 96
MDEC_SEED = 1913
MDEC_SKEW = 1.1
_CUH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mdec.cuh")
_GEMV_MAX_TOKENS = 8
_MAX_EXPERTS = 128
_SENTINEL = -3.0
_NAMES = ("a", "b", "c")
_SMEM_PER_SM = 228 * 1024


class _S:
    jit = None
    jit_why = ""
    shapes = None
    verdict = {}
    off = ""
    checks_left = MDEC_EAGER_CHECKS
    checks_done = 0
    rows_checked = 0
    early_capture = False
    ws = {}
    modules = 0
    gated = 0
    said = set()


def _shapes(module):
    hidden, inter2 = module.output_sizes["w2"], module.output_sizes["w13"]
    return (inter2, hidden), (hidden, inter2 // 2)


def smem_bytes(cfg):
    tn, kc, stages, rows, _ = cfg
    srows = 32 if rows > 16 else 16
    stage = kc * tn * 512 + kc * tn * 64 + kc * srows * 32
    return stages * stage + tn * 8 * 72 * 2 + 2 * stages * 8 + stages * 4 + (2 * _MAX_EXPERTS + 2) * 4 + 16


def _ctas_per_sm(cfg):
    return max(1, _SMEM_PER_SM // (smem_bytes(cfg) + 1024))


SPLIT_FIX = 25
SPLIT_CANDIDATES = (2, 3, 4, 6, 9)


def tiles_of(counts, rows, slabs):
    return sum((max(int(c), 0) + rows - 1) // rows for c in counts) * slabs


def plan_of(tiles, grid, pmax, stages_per_tile, max_split):
    plan = (tiles, 1, tiles)
    full = (tiles // grid) * grid
    rem = tiles - full
    if max_split == 1 or rem == 0:
        return plan
    best = ((tiles + grid - 1) // grid) * (1000 + SPLIT_FIX)
    base = (tiles // grid) * (1000 + SPLIT_FIX)
    for sp in SPLIT_CANDIDATES:
        if sp > max_split or stages_per_tile % sp or rem * sp > pmax:
            continue
        c = base + ((rem * sp + grid - 1) // grid) * (1000 // sp + SPLIT_FIX)
        if c < best:
            best, plan = c, (full, sp, full + rem * sp)
    return plan


def _band_variant(name, tokens):
    if tokens <= _GEMV_MAX_TOKENS:
        return None
    for lo, hi, v in MDEC_BANDS.get(name, ()):
        if lo <= tokens <= hi:
            return v
    return None


def _variants_used():
    return sorted({v for bands in MDEC_BANDS.values() for _, _, v in bands})


def unsupported(module):
    marlin = getattr(module, "_marlin", None) or {}
    if "w13" not in marlin or "w2" not in marlin:
        return "no Marlin weights"
    num_local = module.w13_weight.shape[0]
    if not 1 <= num_local <= _MAX_EXPERTS:
        return f"{num_local} local experts (1..{_MAX_EXPERTS} supported)"
    for v in _variants_used():
        if v not in _NAMES or v not in MDEC_VARIANTS:
            return f"variant {v!r} is not one of {_NAMES} in MDEC_VARIANTS"
        tn, kc, stages, rows, max_split = MDEC_VARIANTS[v]
        if rows not in (16, 24, 32) or not 1 <= max_split <= 9 or not 1 <= tn <= 31:
            return f"variant {v!r} {MDEC_VARIANTS[v]}: rows 16 / 24 / 32, max split 1..9, 1..31 warps"
        for name, (n, k) in zip(("w13", "w2"), _shapes(module)):
            if n % (64 * tn) or k % 16 or (k // 16) % kc:
                return f"{name} shape N {n} K {k} does not split into {tn}-tile slabs / {kc}-tile stages"
    for name, (n, k) in zip(("w13", "w2"), _shapes(module)):
        weight, scales, gscale = marlin[name]
        if gscale is None:
            return "MXFP8 experts (Marlin stays)"
        if weight.dtype != torch.int32 or scales.dtype != torch.float8_e4m3fn or gscale.dtype != torch.bfloat16:
            return f"{name} dtypes {weight.dtype} / {scales.dtype} / {gscale.dtype}"
        if not (weight.is_contiguous() and scales.is_contiguous() and gscale.is_contiguous()):
            return f"{name} Marlin tensors not contiguous"
        if weight.data_ptr() % 16 or scales.data_ptr() % 16:
            return f"{name} Marlin tensors not 16-byte aligned"
        if weight.shape[0] < num_local or weight[0].numel() != k * n // 8 or scales[0].numel() != k // 16 * n:
            return f"{name} Marlin tensor shapes {tuple(weight.shape)} / {tuple(scales.shape)} vs N {n} K {k}"
        if gscale.numel() < num_local:
            return f"{name} has {gscale.numel()} global scales for {num_local} experts"
    return ""


def load(shapes, variants=None, mode=0):
    from sglang.kernels.jit.utils import load_jit
    variants = variants if variants is not None else MDEC_VARIANTS
    (n13, k13), (n2, k2) = shapes
    marker = [f"{n13}x{k13}", f"{n2}x{k2}", f"mode{mode}"]
    wrappers = []
    for v in sorted(variants):
        args = ", ".join(str(a) for a in variants[v])
        marker.append(f"{v}{'x'.join(str(a) for a in variants[v])}")
        wrappers.append((f"run_w13_{v}", f"bv_mdec::run<{n13}, {k13}, {args}, {mode}>"))
        wrappers.append((f"run_w2_{v}", f"bv_mdec::run<{n2}, {k2}, {args}, {mode}>"))
    return load_jit("bv_mdec", *marker, cuda_files=[_CUH], cuda_wrappers=wrappers)


_FN = {
    ("w13", "a"): lambda m: m.run_w13_a, ("w2", "a"): lambda m: m.run_w2_a,
    ("w13", "b"): lambda m: m.run_w13_b, ("w2", "b"): lambda m: m.run_w2_b,
    ("w13", "c"): lambda m: m.run_w13_c, ("w2", "c"): lambda m: m.run_w2_c,
}


def fn_of(mod, name, variant):
    return _FN[(name, variant)](mod)


def workspace(device, cfg, sms=None):
    tn, _, _, rows, max_split = cfg
    if sms is None:
        sms = torch.cuda.get_device_properties(device).multi_processor_count if device.type == "cuda" else 132
    pmax = MDEC_SPLIT_PAIRS_PER_SLOT * sms * _ctas_per_sm(cfg) if max_split > 1 else 0
    ws = torch.zeros(2 + pmax * tn, dtype=torch.int32, device=device)
    partial = torch.empty(max(pmax * tn * 64 * rows, 4), dtype=torch.float32, device=device)
    return ws, partial, pmax


def gemm(fn, xq, marlin, out_size, counts, offsets, dst2src, top_k, wsp, out=None):
    weight, scales, gscale = marlin
    ws, partial, pmax = wsp
    rows = xq.shape[0]
    if out is None:
        out = torch.empty((rows * top_k, out_size), dtype=torch.bfloat16, device=xq.device)
    if rows:
        fn(xq, weight, scales, gscale, out, counts, offsets, dst2src, ws, partial, pmax, top_k)
    return out


def _wsp(device, name, variant):
    key = (device.index, name, variant)
    if key not in _S.ws:
        _S.ws[key] = workspace(device, MDEC_VARIANTS[variant])
    return _S.ws[key]


def serves(module, fmt, tokens, counts, offsets, dst2src):
    if not MDEC_BANDS or _S.off or fmt != "nvfp4" or not _S.verdict.get(module):
        return ()
    if not (counts.dtype == torch.int32 and offsets.dtype == torch.int32 and dst2src.dtype == torch.int32):
        return ()
    out = []
    for name in ("w13", "w2"):
        v = _band_variant(name, tokens)
        if v is not None and (counts.device.index, name, v) in _S.ws:
            out.append(name)
    return tuple(out)


def _route_ids(tokens, n_global, start, num_local, kind, g, top_k):
    if kind == "uniform":
        return torch.rand(tokens, n_global, generator=g).topk(top_k, dim=1).indices.to(torch.int32)
    if kind == "remote":
        others = torch.tensor([e for e in range(n_global) if not start <= e < start + num_local], dtype=torch.int64)
        pick = torch.rand(tokens, others.numel(), generator=g).topk(top_k, dim=1).indices
        return others[pick].to(torch.int32)
    order = torch.randperm(n_global, generator=g)
    local = [int(e) for e in order if start <= int(e) < start + num_local]
    rest = [int(e) for e in order if not start <= int(e) < start + num_local]
    ranked = torch.tensor(local[:4] + rest + local[4:], dtype=torch.int64)
    p = torch.empty(n_global, dtype=torch.float64)
    p[ranked] = 1.0 / torch.arange(1, n_global + 1, dtype=torch.float64) ** MDEC_SKEW
    return torch.multinomial(p.expand(tokens, n_global), top_k, replacement=False, generator=g).to(torch.int32)


def _test_tokens():
    sizes = set()
    for bands in MDEC_BANDS.values():
        for lo, hi, _ in bands:
            lo = max(lo, _GEMV_MAX_TOKENS + 1)
            sizes.update(t for t in MDEC_TEST_TOKENS if lo <= t <= hi)
            sizes.update((lo, hi))
    return sorted(sizes)


def _gate(module, stock):
    m90, x90 = stock.marlin_sm90, stock.experts_sm90
    device = module._marlin["w13"][0].device
    num_local = module.w13_weight.shape[0]
    start = module.ep_rank * num_local
    n_global = module.num_global_experts
    top_k = int(getattr(module, "top_k", 8))
    (_, k13), (_, k2) = _shapes(module)
    g = torch.Generator(device="cpu").manual_seed(MDEC_SEED + start)
    checked = 0
    sizes = _test_tokens()
    cases = [(t, kind) for t in sizes for kind in ("uniform", "skewed")]
    if n_global - num_local >= top_k and sizes:
        cases.append((sizes[0], "remote"))
    for tokens, kind in cases:
        flat = _route_ids(tokens, n_global, start, num_local, kind, g, top_k).flatten().to(device)
        gammas = torch.ones(flat.numel(), dtype=torch.float32, device=device)
        _, dst2src, _, counts, offsets, *_ = stock.route_metadata(flat, gammas, start, num_local, n_global)
        routing = m90.route(counts, offsets, flat.numel(), tokens, dst2src)
        lo, hi = int(offsets[0]), int(offsets[-1])
        local = dst2src[lo:hi].long()
        elsewhere = torch.ones(flat.numel(), dtype=torch.bool, device=device)
        elsewhere[local] = False
        for name, rows_in, rk, width in (("w13", tokens, top_k, k13), ("w2", tokens * top_k, 1, k2)):
            v = _band_variant(name, tokens)
            if v is None:
                continue
            fn, wsp = fn_of(_S.jit, name, v), _wsp(device, name, v)
            x = (torch.randn(rows_in, width, generator=g) * 2).to(torch.bfloat16).to(device)
            xq, _ = x90.fake_quantize(x.contiguous())
            n = module.output_sizes[name]
            got = torch.full((rows_in * rk, n), _SENTINEL, dtype=torch.bfloat16, device=device)
            gemm(fn, xq, module._marlin[name], n, counts, offsets, dst2src, rk, wsp, out=got)
            again = gemm(fn, xq, module._marlin[name], n, counts, offsets, dst2src, rk, wsp)
            if not local.numel():
                torch.cuda.synchronize(device)
            else:
                want = m90.gemm(xq, module._marlin[name], n, routing, rk)
                torch.cuda.synchronize(device)
                if not torch.equal(got[local], want[local]):
                    d = (got[local].float() - want[local].float()).abs()
                    raise ValueError(f"{name}/{v} at {tokens} tokens ({kind}) differs from Marlin: "
                                     f"{int((d > 0).sum())} values, max abs {d.max().item():.3e}")
                if not torch.equal(again[local], got[local]):
                    raise ValueError(f"{name}/{v} at {tokens} tokens ({kind}): a second launch differs")
            if not bool((got[elsewhere] == _SENTINEL).all()):
                raise ValueError(f"{name}/{v} at {tokens} tokens ({kind}) wrote rows routed elsewhere")
            if int(wsp[0].abs().sum()) != 0:
                raise ValueError(f"{name}/{v}: workspace not reset (ticket / split counters)")
            checked += int(local.numel())
    return checked


def prepare(module, agree, say, capturing, stock):
    if not MDEC_BANDS:
        if "bands" not in _S.said:
            _S.said.add("bands")
            say("MDEC own decode expert GEMM OFF: MDEC_BANDS empty")
        return False
    _S.modules += 1
    if capturing():
        _S.verdict[module] = False
        say(f"MDEC own decode expert GEMM OFF for module {_S.modules}: first call under CUDA-graph capture")
        return False
    ok, why = False, ""
    try:
        reason = unsupported(module)
        if reason:
            raise ValueError(reason)
        shapes = _shapes(module)
        if _S.jit is None:
            try:
                _S.jit = load(shapes, {v: MDEC_VARIANTS[v] for v in _variants_used()})
                _S.shapes = shapes
            except Exception as e:
                _S.jit, _S.jit_why = False, f"JIT build: {type(e).__name__}: {str(e)[:300]}"
        if _S.jit is False:
            raise RuntimeError(_S.jit_why)
        if shapes != _S.shapes:
            raise ValueError(f"shapes {shapes} differ from the built module's {_S.shapes}")
        rows = _gate(module, stock)
        ok, why = True, f"bitwise equal to Marlin on {rows} routed rows (sizes {_test_tokens()} x 2 routings)"
    except Exception as e:
        ok, why = False, f"{type(e).__name__}: {str(e)[:300]}"
    agreed = bool(agree(module, ok))
    if ok and not agreed:
        why = "a peer EP rank's gate failed"
    _S.verdict[module] = agreed
    _S.gated += int(agreed)
    if not agreed or _S.modules == 1:
        say(f"MDEC own decode expert GEMM {'ON' if agreed else 'OFF'} for bands {MDEC_BANDS}, variants "
            f"{ {v: MDEC_VARIANTS[v] for v in _variants_used()} } (module {_S.modules}): {why}")
    elif "count" not in _S.said and _S.modules > 1:
        _S.said.add("count")
        say("MDEC further modules gated silently; failures are printed")
    return agreed


def _dual_run(module, name, xq, top_k, counts, offsets, dst2src, tokens, got, stock, say):
    m90 = stock.marlin_sm90
    n = module.output_sizes[name]
    routing = m90.route(counts, offsets, dst2src.numel(), tokens, dst2src)
    want = m90.gemm(xq, module._marlin[name], n, routing, top_k)
    lo, hi = int(offsets[0]), int(offsets[-1])
    local = dst2src[lo:hi].long()
    _S.checks_left -= 1
    _S.checks_done += 1
    if not torch.equal(got[local], want[local]):
        d = (got[local].float() - want[local].float()).abs().max().item()
        _S.off = f"eager dual-run differs from Marlin ({name}, {tokens} tokens, max abs {d:.3e})"
        say(f"MDEC OFF on this rank: {_S.off}" + ("; graphs captured before this check keep MDEC"
                                                 if _S.early_capture else ""))
        return want
    _S.rows_checked += int(local.numel())
    if _S.checks_left == 0:
        say(f"MDEC eager dual-run checks passed: {_S.checks_done} calls, {_S.rows_checked} routed rows bitwise equal "
            f"to Marlin" + ("; NOTE some captures ran before the checks finished" if _S.early_capture else ""))
    return got


def matmul(module, name, xq, top_k, counts, offsets, dst2src, tokens, stock, capturing, say):
    n = module.output_sizes[name]
    if _S.off:
        m90 = stock.marlin_sm90
        return m90.gemm(xq, module._marlin[name], n, m90.route(counts, offsets, dst2src.numel(), tokens, dst2src),
                        top_k)
    v = _band_variant(name, tokens)
    got = gemm(fn_of(_S.jit, name, v), xq, module._marlin[name], n, counts, offsets, dst2src, top_k,
               _S.ws[(xq.device.index, name, v)])
    if _S.checks_left > 0:
        if capturing():
            _S.early_capture = True
        else:
            got = _dual_run(module, name, xq, top_k, counts, offsets, dst2src, tokens, got, stock, say)
    return got
