import os
import threading
import torch

KV8X_ON = False
KV8X_CFG = (3, 2, 1)
KV8X_KVS = {}
KV8_KBITS = 8
KBITS_BY_CACHE = (4, 8, 4, 4, 4, 4, 4, 4)  # r4kw48: shadow key bits a global cache
# Cache 1 (layer 11, first pass) is the most sensitive to key rounding: with 4-bit keys some of its rows reach a 0.15-0.30
# relative error against an FP64 reference where the other caches stay at or under 0.07, and 8-bit keys take the reader's
# p90 row error from 16.5-21 % to 11.3 % (our measurements of 2026-12-04). It keeps 8 bits.
CHECK_LENS = (5000, 9000, 1500, 70000)
_CUH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kv8x.cuh")


class _S:
    mods = {}
    thread = None
    ok = None
    why = ""
    primed = set()
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_kv8x] {msg}", flush=True)


def _key(cfg, kbits=None):
    c, s, b = cfg
    return int(c), int(s), int(b), int(KV8_KBITS if kbits is None else kbits)


def _flags(key):
    c, s, b, k = key
    return ["--use_fast_math", f"-DKV4_CTAS={c}", f"-DKV4_STAGES={s}", f"-DKV8X_BIAS={b}", f"-DKV8X_KBITS={k}"]


def _load(key):
    from sglang.kernels.jit.utils import load_jit
    c, s, b, k = key
    try:
        _S.mods[key] = load_jit("bv_kv8x", f"c{c}s{s}b{b}k{k}", cuda_files=[_CUH],
                                cuda_wrappers=[("run", "bv_kv8x::run"), ("prime", "bv_kv8x::prime"), ("smem_bytes", "bv_kv8x::smem_bytes")],
                                extra_cuda_cflags=_flags(key))
    except Exception as exc:
        _S.mods[key] = exc


def bits_of(cache, caches=None):
    """r4kw48: the shadow key width of a cache of a table with one row a global cache; KV8_KBITS for any other table."""
    n = len(KBITS_BY_CACHE)
    return int(KBITS_BY_CACHE[cache]) if (caches is None or int(caches) == n) and 0 <= int(cache) < n else int(KV8_KBITS)


def widths():
    return sorted({int(b) for b in KBITS_BY_CACHE})


def _keys():
    return [_key(KV8X_CFG, k) for k in widths() if KV8X_ON or k == 8 or len(widths()) > 1]


def _load_all(keys):
    for key in keys:
        _load(key)


def prebuild():
    if _S.thread is not None or not _keys() or not torch.cuda.is_available():
        return
    _S.thread = threading.Thread(target=_load_all, args=(_keys(),), daemon=True, name="bv_kv8x_build")
    _S.thread.start()


def variant(cfg, list_cap, kbits=None):
    """The loaded and primed module of one (CTAs a SM, ring stages, bias) build for 4- or 8-bit shadow keys."""
    key = _key(cfg, kbits)
    if key in _keys() and _S.thread is not None:
        _S.thread.join()
    if key not in _S.mods:
        _load(key)
    m = _S.mods[key]
    if isinstance(m, Exception):
        raise m
    if key not in _S.primed:
        m.prime(int(list_cap))
        _S.primed.add(key)
    return m


def module(kbits=None):
    return _S.mods.get(_key(KV8X_CFG, kbits)) if _S.ok is True else None


def reader(native, kbits=None):
    """The far-KV reader of this forward for a cache of `kbits`-bit keys: ours when checked; the record's only for its own
    4-bit key format."""
    m = module(kbits)
    if m is not None:
        return m
    if (KV8_KBITS if kbits is None else int(kbits)) != 4:
        raise RuntimeError(f"KV8X: {KV8_KBITS}-bit shadow keys need the KV8X reader ({_S.why or 'not checked'})")
    return native()


def splits(batch, default):
    return KV8X_KVS.get(batch, default) if _S.ok is True else default


def k_cols(d=128, kbits=None):
    return d * int(KV8_KBITS if kbits is None else kbits) // 8


def synthetic(lens, dev, seed=91, kv_heads=4, kbits=None):
    """A one-cache shadow arena with random key / value words and scales, the page tables, and q for len(lens) requests."""
    page = 128
    per = [-(-n // page) for n in lens]
    pages = sum(per)
    g = torch.Generator(device=dev).manual_seed(seed)
    k8 = torch.randint(-128, 128, (pages, page, kv_heads, k_cols(128, kbits)), generator=g, device=dev, dtype=torch.int8)
    v8 = torch.randint(-128, 128, (pages, kv_heads, 128, page // 2), generator=g, device=dev, dtype=torch.int8)
    ks = torch.rand((pages, kv_heads, page), generator=g, device=dev) * 0.05 + 1e-3
    vs = torch.rand((pages, kv_heads, page), generator=g, device=dev) * 0.05 + 1e-3
    spt = torch.full((len(lens), max(per)), -1, dtype=torch.int32, device=dev)
    at = 0
    for b, n in enumerate(per):
        spt[b, :n] = torch.arange(at, at + n, dtype=torch.int32, device=dev)
        at += n
    seq = torch.tensor(lens, dtype=torch.int32, device=dev)
    prefix = (seq - 8).contiguous()
    cov = (prefix // page).to(torch.int32).contiguous()
    q = (torch.randn((8 * len(lens), 12, 128), generator=g, device=dev) * 0.5).to(torch.bfloat16)
    table = torch.tensor([[0, 0, k8.data_ptr(), v8.data_ptr(), ks.data_ptr(), vs.data_ptr()]], dtype=torch.int64, device=dev)
    return dict(k8=k8, v8=v8, ks=ks, vs=vs, spt=spt, seq=seq, prefix=prefix, cov=cov, q=q, table=table, batch=len(lens))


def run(mod, c, s8, n8, list_cap, scale=128 ** -0.5, pdl=False, out=None):
    tokens = c["q"].shape[0]
    if out is None:
        out = (torch.full((n8, tokens, 1, 12, 128), float("nan"), device=c["q"].device),
               torch.full((n8, tokens, 1, 12), float("nan"), device=c["q"].device),
               torch.full((n8, tokens, 1, 12), float("nan"), device=c["q"].device))
    o8, m8, l8 = out
    q = c["q"]
    mod.run(c["seq"], q.data_ptr(), int(q.stride(0)), int(q.stride(1)), 0, 0, 0, 0, c["table"].data_ptr(), 0, c["spt"].data_ptr(), int(c["spt"].stride(0)),
            c["prefix"].data_ptr(), c["cov"].data_ptr(), o8.data_ptr(), m8.data_ptr(), l8.data_ptr(), int(c["batch"]), int(s8), int(list_cap), float(scale),
            int(bool(pdl)), 1, int(m8.shape[0]))
    return out


def check(device, native, list_cap):
    """kv8a.warm's eager point (the record loads its own reader there). 4-bit keys: our build against the record's
    reader on synthetic shadows, every output word, PDL off and on. 8-bit keys: the record's reader cannot read the
    format, so the build is loaded, primed and run here, and KV8's own boot check (kernel vs the dequantised float
    reference, its TOL) judges the numbers before KV8 turns on."""
    from bv_core import kv8a
    if _S.ok is not None:
        return _S.ok
    ok, why = False, "off"
    try:
        if not KV8X_ON and widths() == [4]:
            raise ValueError("switch KV8X_ON off")
        n = 0
        for kb, lens in ((kb, lens) for kb in widths() for lens in (CHECK_LENS[:3], CHECK_LENS)):
            mine = variant(KV8X_CFG, list_cap, kb)
            c = synthetic(list(lens), device, kbits=kb)
            b = c["batch"]
            s8 = kv8a.splits8(b, 4)
            n8 = kv8a.slots8(b, s8)
            cap = kv8a.list_pages(c["spt"].shape[1], s8)
            for pdl in (False, True):
                got = run(mine, c, s8, n8, cap, pdl=pdl)
                if kb == 4:
                    want = run(native, c, s8, n8, cap, pdl=pdl)
                    for w, g in zip(want, got):
                        n += 1
                        if not torch.equal(w.view(torch.int32), g.view(torch.int32)):
                            raise ValueError(f"{len(lens)} requests, PDL {pdl}: {int((w.view(torch.int32) != g.view(torch.int32)).sum())} words differ from the record's reader")
                else:
                    n += 1
                    if not bool(torch.isfinite(got[1][:s8]).any()):
                        raise ValueError("the 8-bit key reader wrote no partials")
        torch.cuda.synchronize(device)
        ok = True
        why = (f"key widths {widths()} (by cache {list(KBITS_BY_CACHE)}): {n} checks; 4-bit keys bit-equal to the record's reader, "
               f"8-bit keys loaded and run (KV8's boot check judges the numbers); build {KV8X_CFG}, splits {'record table' if not KV8X_KVS else KV8X_KVS}")
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:200]}"
    _S.ok, _S.why = ok, why
    say(f"KV8X {'ON' if ok else 'OFF'}: {why}")
    return ok
