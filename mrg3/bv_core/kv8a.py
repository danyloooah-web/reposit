from __future__ import annotations
import os
import threading
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from bv_core import kv8x

BLOCK_N, WARPS, STAGES = 128, 4, 3
EXTENT = 1024
TARGET_CTAS, MAX_SPLITS = 1536, 64
TARGET_CTAS8 = 1584
WARP_RING = True
EARLY_ON = True  # r4kvp: the INT8 partials kernel's PDL wait below its prologue, where kv8.py's boot found it bit-equal
KVS16 = {1: 16, 2: 16, 3: 12, 4: 12, 5: 12, 6: 12, 7: 12, 8: 12}
KVS = {3: 33, 4: 24, 5: 19, 6: 16, 7: 14, 8: 12}
SLOTS8 = {3: 48, 4: 30, 5: 24, 6: 20, 7: 16, 8: 16}
LIST_CAP = 4096
INV127 = 0.007874015718698502
TABLE_COLS = 6
QUANT_WARPS = 8
COMBINE_WARPS = 2
CUDA_FLAGS = ["--use_fast_math"]
_CUH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kv8.cuh")


class _N:
    mod = None
    early = False  # r4kvp: set by kv8._check_early after the bit-equality check
    thread = None
    primed = False


def _load():
    from sglang.kernels.jit.utils import load_jit
    try:
        _N.mod = load_jit("bv_kv4s", "", cuda_files=[_CUH], cuda_wrappers=[("run", "bv_kv8::run"), ("prime", "bv_kv8::prime"), ("smem_bytes", "bv_kv8::smem_bytes")], extra_cuda_cflags=list(CUDA_FLAGS))
    except Exception as exc:
        _N.mod = exc


def prebuild():
    if _N.thread is not None or _N.mod is not None or not torch.cuda.is_available():
        return
    _N.thread = threading.Thread(target=_load, daemon=True, name="bv_kv8_build")
    _N.thread.start()
    kv8x.prebuild()


def native(prime=False):
    if _N.thread is not None:
        _N.thread.join()
    if _N.mod is None:
        _load()
    if isinstance(_N.mod, Exception):
        raise _N.mod
    if prime and not _N.primed:
        _N.mod.prime(LIST_CAP)
        _N.primed = True
    _require(_N.primed, "the native kernel is not primed")
    return _N.mod


@triton.jit(do_not_specialize=["PageTable", "SeqLens", "Bias", "Prefix", "CovLen", "batch", "SP"])
def _partials_bf16(
    Q, K, V, PageTable, SeqLens, Bias, OPartial, MPartial, LPartial, scale, batch, Prefix, CovLen,
    SQ0: tl.constexpr, SQ1: tl.constexpr, SK0: tl.constexpr, SK1: tl.constexpr, SK2: tl.constexpr,
    SP, SB0: tl.constexpr, SB1: tl.constexpr, HEADS_K: tl.constexpr, QLEN: tl.constexpr,
    GROUP: tl.constexpr, ROWS: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr, EXTENT: tl.constexpr,
    BLOCK_N: tl.constexpr, ENTRY_WAIT: tl.constexpr,
):
    if ENTRY_WAIT:
        tl.extra.cuda.gdc_wait()
    b = tl.program_id(0) // HEADS_K
    hk = tl.program_id(0) % HEADS_K
    splits = tl.num_programs(1)
    seqlen = tl.load(SeqLens + b)
    prow = PageTable + b * SP
    first = 0
    tiles = tl.cdiv(seqlen - first // BLOCK_N * BLOCK_N, BLOCK_N)
    far_end = tl.maximum(seqlen - QLEN - EXTENT + 1, 0) // BLOCK_N
    t8 = tl.minimum(tl.minimum(far_end, tl.load(Prefix + b) // BLOCK_N), tl.load(CovLen + b))
    split = tl.program_id(1)
    per_split = tl.cdiv(tiles - t8, splits)
    tile_lo = t8 + split * per_split
    tile_hi = tl.minimum(tile_lo + per_split, tiles)
    lo16 = tile_lo
    rows = tl.arange(0, ROWS)
    head_mask = rows < QLEN * GROUP
    token = b * QLEN + rows // GROUP
    qh = hk * GROUP + rows % GROUP
    q_pos = seqlen - QLEN + rows // GROUP
    d = tl.arange(0, D)
    q = tl.load(Q + token[:, None] * SQ0 + qh[:, None] * SQ1 + d[None, :], head_mask[:, None], other=0)
    m = tl.full((ROWS,), float("-inf"), tl.float32)
    l = tl.zeros((ROWS,), tl.float32)
    acc = tl.zeros((ROWS, D), tl.float32)
    cols = tl.arange(0, BLOCK_N)
    zero = tl.zeros((ROWS, BLOCK_N), tl.float32)
    for tile in range(lo16, tile_hi):
        pos = tile * BLOCK_N + cols
        valid = (pos < seqlen) & (pos >= first)
        page = tl.load(prow + (tile * BLOCK_N) // PAGE).to(tl.int64)
        slot = (tile * BLOCK_N) % PAGE + cols
        kv_offset = page * SK0 + slot[:, None] * SK1 + hk * SK2 + d[None, :]
        k = tl.load(K + kv_offset, valid[:, None], other=0)
        raw = tl.dot(q, tl.trans(k))
        if tile >= far_end:
            s = raw * scale
            dist = q_pos[:, None] - pos[None, :]
            keep = valid[None, :] & (dist >= 0)
            bias = tl.load(Bias + token[:, None] * SB0 + qh[:, None] * SB1 + dist,
                           head_mask[:, None] & keep & (dist < EXTENT), other=0).to(tl.float32)
            s = tl.where(keep, s + bias, float("-inf"))
        else:
            s = raw * scale + zero
        m_new = tl.maximum(m, tl.max(s, 1))
        m_ref = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2((m - m_ref) * 1.4426950408889634)
        p = tl.exp2((s - m_ref[:, None]) * 1.4426950408889634)
        l = l * alpha + tl.sum(p, 1)
        v = tl.load(V + kv_offset, valid[:, None], other=0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m = m_new
    if not ENTRY_WAIT:
        if (tl.program_id(0) == 0) & (tl.program_id(1) == 0):
            tl.extra.cuda.gdc_wait()
    tl.extra.cuda.gdc_launch_dependents()
    stat = (split * batch * QLEN + token) * (HEADS_K * GROUP) + qh
    tl.store(MPartial + stat, m, head_mask)
    tl.store(LPartial + stat, l, head_mask)
    tl.store(OPartial + stat[:, None] * D + d[None, :], acc, head_mask[:, None])


@triton.jit(do_not_specialize=["S8", "S16", "rows"])
def _merge_int8(OPartial, MPartial, LPartial, O8, M8, L8, S8, S16, rows, SPL8: tl.constexpr, D: tl.constexpr):
    tl.extra.cuda.gdc_wait()
    row = tl.program_id(0)
    sp = tl.arange(0, SPL8)
    d = tl.arange(0, D)
    j = S16 - 1
    m8 = tl.load(M8 + sp * rows + row, sp < S8, other=float("-inf"))
    mx8 = tl.max(m8, 0)
    if mx8 > float("-inf"):
        mt = tl.load(MPartial + j * rows + row)
        mm = tl.maximum(mx8, mt)
        a8 = m8 > float("-inf")
        w8 = tl.where(a8, tl.exp2((m8 - mm) * 1.4426950408889634), 0.0)
        at = mt > float("-inf")
        wt = tl.where(at, tl.exp2((mt - mm) * 1.4426950408889634), 0.0)
        l8 = tl.load(L8 + sp * rows + row, a8, other=0.0)
        lt = tl.load(LPartial + j * rows + row, at, other=0.0)
        o8 = tl.load(O8 + (sp[:, None] * rows + row) * D + d[None, :], a8[:, None], other=0.0)
        ot = tl.load(OPartial + (j * rows + row) * D + d, at, other=0.0)
        tl.store(OPartial + (j * rows + row) * D + d, tl.sum(o8 * w8[:, None], 0) + ot * wt)
        tl.store(LPartial + j * rows + row, tl.sum(l8 * w8, 0) + lt * wt)
        tl.store(MPartial + j * rows + row, mm)
    tl.extra.cuda.gdc_launch_dependents()


_DIV_ASM = tl.constexpr("""{
.reg .f32 r, e, q, t;
rcp.approx.ftz.f32 r, $2;
neg.f32 t, $2;
fma.rn.ftz.f32 e, t, r, 0f3F800000;
fma.rn.ftz.f32 r, r, e, r;
mul.rn.ftz.f32 q, $1, r;
fma.rn.ftz.f32 e, t, q, $1;
fma.rn.ftz.f32 $0, r, e, q;
}""")


@triton.jit
def _div_q(x, s):
    return tl.inline_asm_elementwise(_DIV_ASM, "=f,f,f", [x, s], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _rot(x, D: tl.constexpr):
    i = tl.arange(0, D)
    b = i[:, None] & i[None, :]
    b = b ^ (b >> 4)
    b = b ^ (b >> 2)
    b = b ^ (b >> 1)
    h = tl.where((b & 1) == 1, -0.08838834764831845, 0.08838834764831845)
    return tl.dot(x, h, input_precision="tf32")


@triton.jit(do_not_specialize=["max_work", "KB8"])
def _quantize_pages(
    Table, WorkPool, WorkShadow, WorkCount, FP, max_work, KB8, AK, AQ, AS,
    SK0: tl.constexpr, SK1: tl.constexpr, SK2: tl.constexpr, CACHES: tl.constexpr, HEADS_K: tl.constexpr,
    D: tl.constexpr, PAGE: tl.constexpr, FPW: tl.constexpr,
):
    # r4kw48: KB8 bit c set = cache c stores 8-bit keys (scale absmax / 127, one int8 a value), clear = 4-bit (absmax / 7)
    PER: tl.constexpr = CACHES * 2 * HEADS_K
    pid = tl.program_id(0)
    grid = tl.num_programs(0)
    count = tl.minimum(tl.load(WorkCount), max_work)
    t = tl.arange(0, PAGE)
    d = tl.arange(0, D)
    dh = tl.arange(0, D // 2)
    th = tl.arange(0, PAGE // 2)
    for u in range(pid, count * PER, grid):
        w = u // PER
        rem = u % PER
        c = rem // (2 * HEADS_K)
        kv = (rem // HEADS_K) % 2
        h = rem % HEADS_K
        k8 = ((KB8 >> c) & 1) == 1
        page = tl.load(WorkPool + w).to(tl.int64)
        spg = tl.load(WorkShadow + w).to(tl.int64)
        row = Table + c * 6
        src = AK + tl.multiple_of((tl.load(row + kv) - AK.to(tl.int64)) // 2, 8)
        dst = AQ + tl.multiple_of(tl.load(row + 2 + kv) - AQ.to(tl.int64), 16)
        sdst = AS + tl.multiple_of((tl.load(row + 4 + kv) - AS.to(tl.int64)) // 4, 4)
        x = _rot(tl.load(src + page * SK0 + t[:, None] * SK1 + h * SK2 + d[None, :]).to(tl.float32), D)
        s = tl.maximum(tl.max(tl.abs(x), 1), 1e-12) * tl.where((kv == 0) & k8, 0.007874015718698502, 0.1428571492433548)
        qv = libdevice.rint(_div_q(x, s[:, None]))
        qu = (tl.minimum(tl.maximum(qv, -7.0), 7.0) + 8.0).to(tl.int32)
        if kv == 0:
            if k8:
                tl.store(dst + spg * (PAGE * HEADS_K * D) + t[:, None] * (HEADS_K * D) + h * D + d[None, :],
                         tl.minimum(tl.maximum(qv, -127.0), 127.0).to(tl.int8))
            else:
                lo, hi = tl.split(tl.reshape(qu, (PAGE, D // 2, 2)))
                tl.store(dst + spg * (PAGE * HEADS_K * D // 2) + t[:, None] * (HEADS_K * D // 2) + h * (D // 2) + dh[None, :],
                         (lo | (hi << 4)).to(tl.int8))
        else:
            lo, hi = tl.split(tl.reshape(tl.trans(qu), (D, PAGE // 2, 2)))
            tl.store(dst + spg * (HEADS_K * D * PAGE // 2) + h * (D * PAGE // 2) + d[:, None] * (PAGE // 2) + th[None, :],
                     (lo | (hi << 4)).to(tl.int8))
        tl.store(sdst + spg * (HEADS_K * PAGE) + h * PAGE + t, s)
        if FPW > 0:
            if h == 0:
                f = tl.arange(0, 8)
                words = (src + page * SK0).to(tl.pointer_type(tl.int32))
                fv = tl.load(words + tl.where(f < 4, 0, (PAGE - 1) * (SK1 // 2)) + f % 4)
                tl.store(FP + spg * FPW + (c * 2 + kv) * 8 + f, fv)


def splits_for(batch: int, heads_k: int, target_ctas: int = TARGET_CTAS) -> int:
    return min(MAX_SPLITS, triton.next_power_of_2(triton.cdiv(target_ctas, max(1, batch * heads_k))))


def splits8(batch: int, heads_k: int, target_ctas8: int = TARGET_CTAS8) -> int:
    if heads_k == 4 and target_ctas8 == TARGET_CTAS8 and batch in KVS:
        return KVS[batch]
    return max(1, min(MAX_SPLITS, target_ctas8 // max(1, batch * heads_k)))


def slots8(batch: int, s8: int) -> int:
    return max(s8, min(MAX_SPLITS, SLOTS8.get(batch, s8 + triton.cdiv(s8, 3))))


def list_pages(cols: int, s8: int) -> int:
    return triton.cdiv(cols, max(1, s8 - 1))


def _require(ok: bool, why: str) -> None:
    if not ok:
        raise RuntimeError(f"bv_kv8 attention: {why}")


def make_table(pool_k, pool_v, k8, v8, ks, vs, out: torch.Tensor | None = None) -> torch.Tensor:
    caches = len(pool_k)
    _require(caches == len(pool_v) == len(k8) == len(v8) == len(ks) == len(vs) and caches > 0, "cache lists differ")
    pages, page, heads_k, d = pool_k[0].shape
    shadow = k8[0].shape[0]
    for c in range(caches):
        for t in (pool_k[c], pool_v[c]):
            _require(t.dtype == torch.bfloat16 and t.shape == pool_k[0].shape and t.stride() == pool_k[0].stride(),
                     f"cache {c}: pool {tuple(t.shape)} {t.dtype} {t.stride()} differs from cache 0's")
        _require(k8[c].dtype == torch.int8 and tuple(k8[c].shape) == (shadow, page, heads_k, kv8x.k_cols(d, kv8x.bits_of(c, caches)))
                 and k8[c].is_contiguous(), f"cache {c}: K8 {tuple(k8[c].shape)} is not int8 [{shadow}, {page}, "
                 f"{heads_k}, {d}]")
        _require(v8[c].dtype == torch.int8 and tuple(v8[c].shape) == (shadow, heads_k, d, page // 2)
                 and v8[c].is_contiguous(), f"cache {c}: V8T {tuple(v8[c].shape)} is not int8 [{shadow}, {heads_k}, "
                 f"{d}, {page}]")
        for t in (ks[c], vs[c]):
            _require(t.dtype == torch.float32 and tuple(t.shape) == (shadow, heads_k, page) and t.is_contiguous(),
                     f"cache {c}: scales {tuple(t.shape)} {t.dtype} are not fp32 [{shadow}, {heads_k}, {page}]")
        for t in (pool_k[c], pool_v[c], k8[c], v8[c], ks[c], vs[c]):
            _require(t.data_ptr() % 16 == 0, f"cache {c}: a tensor is not 16-byte aligned")
    rows = [[t[c].data_ptr() for t in (pool_k, pool_v, k8, v8, ks, vs)] for c in range(caches)]
    host = torch.tensor(rows, dtype=torch.int64)
    if out is None:
        return host.to(pool_k[0].device)
    _require(out.dtype == torch.int64 and tuple(out.shape) == (caches, TABLE_COLS), f"table {tuple(out.shape)}")
    out.copy_(host)
    return out


def warm(device) -> None:
    native(prime=True)
    kv8x.check(device, native(), LIST_CAP)
    q = torch.zeros((8, 12, 128), dtype=torch.bfloat16, device=device)
    table = torch.zeros((1, TABLE_COLS), dtype=torch.int64, device=device)
    spt = torch.full((1, 1), -1, dtype=torch.int32, device=device)
    zero = torch.zeros(1, dtype=torch.int32, device=device)
    seqlens = torch.full((1,), 8, dtype=torch.int32, device=device)
    o = torch.zeros((1, 8, 1, 12, 128), dtype=torch.float32, device=device)
    m = torch.full((1, 8, 1, 12), float("-inf"), dtype=torch.float32, device=device)
    l = torch.zeros_like(m)
    launch_int8(q, table, 0, spt, zero, seqlens, zero, o, m, l, 1, 1, 1, 1.0, False)
    _merge_int8[(96,)](o, m, l, o, m, l, 1, 1, 96, MAX_SPLITS, 128, num_warps=4, launch_pdl=True)
    torch.cuda.synchronize(device)


def launch_int8(q, table, cache, spt, prefix_len, seqlens, cov_len, o8, m8, l8, batch, s8, list_cap, scale, pdl):
    mod = kv8x.reader(native, kv8x.bits_of(cache, table.shape[0]))
    early = 2 if (pdl and EARLY_ON and _N.early) else 1  # r4kvp: pdl 2 = the kEarly instance (kv8.cuh and kv8x.cuh)
    mod.run(seqlens, q.data_ptr(), int(q.stride(0)), int(q.stride(1)), 0, 0, 0, 0, table.data_ptr(), int(cache), spt.data_ptr(), int(spt.stride(0)), prefix_len.data_ptr(), cov_len.data_ptr(), o8.data_ptr(), m8.data_ptr(), l8.data_ptr(),
                 int(batch), int(s8), int(list_cap), float(scale), int(bool(pdl)) * early, int(bool(WARP_RING)), int(m8.shape[0]))


def verify_partials(q, k_cache, v_cache, page_table, seqused_k, rel_bias, softmax_scale, spt, prefix_len, cov_len, *, table, cache: int, merge: bool = True):
    tokens, heads_q, head_dim = q.shape
    batch = seqused_k.shape[0]
    qlen = tokens // max(batch, 1)
    _, page_size, heads_k, _ = k_cache.shape
    group = heads_q // heads_k
    _require(qlen * batch == tokens and qlen == 8 and group == 3 and heads_k == 4 and head_dim == 128,
             f"{tokens} rows / {batch} sequences, {heads_q} / {heads_k} heads, d {head_dim}: the native kernel is built for qlen 8, 4 KV heads x 3, d 128")
    _require(page_size == BLOCK_N, f"{page_size}-token pages: the kernels read one page a {BLOCK_N}-key tile")
    _require(rel_bias.shape[-1] == EXTENT, f"relative bias reach {rel_bias.shape[-1]}: both launches' far-page rule is built for {EXTENT}")
    _require(q.dtype == torch.bfloat16 and q.stride(2) == 1 and q.stride(0) % 8 == 0 and q.stride(1) % 8 == 0 and q.data_ptr() % 16 == 0, "q is not BF16 with 16-byte aligned rows")
    _require(spt.dtype == torch.int32 and spt.shape[0] == batch and spt.stride(1) == 1, "SPT is not int32 [batch, pages]")
    _require(prefix_len.dtype == torch.int32 and prefix_len.shape == (batch,) and prefix_len.is_contiguous(), "prefix_len is not contiguous int32 [batch]")
    _require(cov_len.dtype == torch.int32 and cov_len.shape == (batch,) and cov_len.is_contiguous(), "cov_len is not contiguous int32 [batch]")
    _require(seqused_k.dtype == torch.int32 and seqused_k.is_contiguous(), "seqused_k is not contiguous int32")
    _require(table.dtype == torch.int64 and table.shape[1] == TABLE_COLS and table.is_contiguous() and 0 <= cache < table.shape[0], "the descriptor table")
    s8, s16 = kv8x.splits(batch, splits8(batch, heads_k)), KVS16.get(batch, splits_for(batch, heads_k)) if heads_k == 4 else splits_for(batch, heads_k)
    list_cap, n8 = list_pages(page_table.shape[1], s8), slots8(batch, s8)
    _require(list_cap <= LIST_CAP, f"{list_cap} pages a split over the primed {LIST_CAP}")
    native()
    o, o8 = (torch.empty((n, tokens, 1, heads_q, head_dim), dtype=torch.float32, device=q.device) for n in (s16, n8))
    m, l, m8, l8 = (torch.empty((n, tokens, 1, heads_q), dtype=torch.float32, device=q.device) for n in (s16, s16, n8, n8))
    launch_int8(q, table, cache, spt, prefix_len, seqused_k, cov_len, o8, m8, l8, batch, s8, list_cap, softmax_scale, True)
    _partials_bf16[(batch * heads_k, s16)](
        q, k_cache, v_cache, page_table, seqused_k, rel_bias, o, m, l, softmax_scale, batch, prefix_len, cov_len,
        q.stride(0), q.stride(1), k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), page_table.stride(0),
        rel_bias.stride(0), rel_bias.stride(1), heads_k, qlen, group, max(16, triton.next_power_of_2(qlen * group)),
        head_dim, page_size, rel_bias.shape[-1], BLOCK_N, False, num_warps=WARPS, num_stages=STAGES, launch_pdl=True)
    if not merge:
        return o, m, l, o8, m8, l8, n8, s16
    rows = tokens * heads_q
    _merge_int8[(rows,)](o, m, l, o8, m8, l8, n8, s16, rows, MAX_SPLITS, head_dim, num_warps=4, launch_pdl=True)
    return o, m, l


class _CombineAtWarps:
    def __init__(self, kernel):
        self.kernel = kernel

    def __getitem__(self, grid):
        launch = self.kernel[grid]
        return lambda *args, **kwargs: launch(*args, num_warps=COMBINE_WARPS, **kwargs)


def combine(epilogue, partials):
    from sglang.kernels.ops.attention import inkling2_attn
    kernel = inkling2_attn._combine_gate_sink_kernel
    inkling2_attn._combine_gate_sink_kernel = _CombineAtWarps(kernel)
    try:
        return epilogue(*partials)
    finally:
        inkling2_attn._combine_gate_sink_kernel = kernel


def quantize_grid(device) -> int:
    return 4 * torch.cuda.get_device_properties(device).multi_processor_count


def quantize_pages(table, pool_k0, work_pool, work_shadow, work_count, fp=None, max_work: int | None = None,
                   grid: int | None = None, warps: int = QUANT_WARPS):
    caches = table.shape[0]
    _, page, heads_k, d = pool_k0.shape
    maxw = work_pool.shape[0] if max_work is None else max_work
    _require(work_shadow.shape[0] >= maxw and work_pool.shape[0] >= maxw and work_pool.dtype == work_shadow.dtype
             == torch.int32 and work_count.dtype == torch.int32 and work_count.numel() == 1, "work list")
    _require(fp is None or (fp.dtype == torch.int32 and fp.dim() == 2 and fp.shape[1] == 16 * caches
                            and fp.is_contiguous()), f"fingerprint buffer is not int32 [P + 1, {16 * caches}]")
    _require(pool_k0.stride(1) % 2 == 0 and d >= 8, "fingerprint words need an even row stride and d >= 8")
    aq, as_ = table.view(torch.int8), table.view(torch.float32)
    kb8 = sum(1 << c for c in range(caches) if kv8x.bits_of(c, caches) == 8)
    _quantize_pages[(grid or quantize_grid(pool_k0.device),)](
        table, work_pool, work_shadow, work_count, fp if fp is not None else work_count, maxw, kb8,
        pool_k0, aq, as_, pool_k0.stride(0), pool_k0.stride(1), pool_k0.stride(2), caches, heads_k, d, page,
        0 if fp is None else fp.shape[1], num_warps=warps)


def quantize_reference(x: torch.Tensor):
    xf = x.float()
    s = xf.abs().amax(-1, keepdim=True).clamp_min(1e-12) * INV127
    return torch.round(xf / s).clamp(-127, 127).to(torch.int8), s


def hadamard(d: int, device) -> torch.Tensor:
    i = torch.arange(d, device=device)
    b, par = i[:, None] & i[None, :], torch.zeros((d, d), dtype=torch.int64, device=device)
    for k in range(d.bit_length()):
        par ^= (b >> k) & 1
    return torch.where(par == 1, -1.0, 1.0) * d ** -0.5


def _unpack4(x: torch.Tensor) -> torch.Tensor:
    u = x.to(torch.int16) & 0xFF
    return torch.stack(((u & 0xF) - 8, (u >> 4) - 8), -1).flatten(-2)


def dequant_k(k4: torch.Tensor, ks: torch.Tensor, kbits: int | None = None) -> torch.Tensor:
    x = (k4.float() if (kv8x.KV8_KBITS if kbits is None else kbits) == 8 else _unpack4(k4).float()) * ks.transpose(1, 2)[..., None]
    return x @ hadamard(x.shape[-1], x.device)


def dequant_v(v4t: torch.Tensor, vs: torch.Tensor) -> torch.Tensor:
    x = (_unpack4(v4t).float() * vs[:, :, None, :]).permute(0, 3, 1, 2)
    return x @ hadamard(x.shape[-1], x.device)
