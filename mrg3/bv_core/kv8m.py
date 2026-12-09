from __future__ import annotations
from dataclasses import dataclass
import torch
import triton
import triton.language as tl

PAGE = 128
CACHES = 8
FP_UNIT = 8
NEVER = -(1 << 30)
NO_LEVEL = 1 << 30
FOREVER = (1 << 31) - 1


def fp_words(caches: int = CACHES) -> int:
    return 2 * caches * FP_UNIT


@dataclass
class ShadowState:
    npool: int
    pages: int
    nreq: int
    max_work: int
    page_map: torch.Tensor
    owner: torch.Tensor
    fp: torch.Tensor
    last_ref: torch.Tensor
    req_id: torch.Tensor
    req_cov: torch.Tensor
    vfwd: torch.Tensor
    level: torch.Tensor
    work_pool: torch.Tensor
    work_shadow: torch.Tensor
    work_count: torch.Tensor
    budget: torch.Tensor

    @staticmethod
    def create(npool: int, pages: int, nreq: int, max_work: int, device="cpu", caches: int = CACHES, live: int | None = None) -> "ShadowState":
        i32 = dict(dtype=torch.int32, device=device)
        st = ShadowState(
            npool, pages, nreq, max_work,
            page_map=torch.full((npool + 1,), -1, **i32), owner=torch.full((pages + 1,), -1, **i32),
            fp=torch.zeros((pages + 1, fp_words(caches)), **i32), last_ref=torch.full((pages + 1,), NEVER, **i32),
            req_id=torch.full((nreq + 1,), -1, **i32), req_cov=torch.zeros((nreq + 1,), **i32),
            vfwd=torch.zeros((1,), **i32), level=torch.full((1,), NO_LEVEL, **i32), work_pool=torch.full((max_work + 1,), -1, **i32),
            work_shadow=torch.full((max_work + 1,), -1, **i32), work_count=torch.zeros((1,), **i32), budget=torch.full((1,), NO_LEVEL, **i32))
        if live is not None:
            st.reserve(live, pages)
        return st

    def reserve(self, first: int, last: int) -> None:
        self.owner[first:last].fill_(self.npool)
        self.last_ref[first:last].fill_(FOREVER)

    def restart(self, live: int) -> None:
        self.page_map.fill_(-1)
        self.owner.fill_(-1)
        self.fp.zero_()
        self.last_ref.fill_(NEVER)
        self.req_id.fill_(-1)
        self.req_cov.zero_()
        self.work_count.zero_()
        self.reserve(live, self.pages)


EPOCH_TOP = (1 << 53) - 1
CHUNK = 256
VCHUNK = 32
VWARPS = 4
EVICT_LAG = 0
CB = 256


@triton.jit
def _level(lens, sub, bs, budget, level, VERIFY: tl.constexpr, BS: tl.constexpr):
    if VERIFY:
        bi = tl.arange(0, BS)
        n = tl.maximum((tl.load(lens + bi, mask=bi < bs, other=0) - sub) // 128, 0).to(tl.int32)
        lo = 0
        bud = tl.load(budget)
        for s in tl.static_range(13):
            mid = lo + (1 << (12 - s))
            lo = tl.where(tl.sum(tl.minimum(n, mid), 0) <= bud, mid, lo)
        c = lo
    else:
        c = tl.load(level)
    return c


@triton.jit
def _held(table, ts, rows, req_id, req_cov, b, npool):
    row = tl.load(rows + b)
    page0 = tl.minimum(tl.maximum(tl.load(table + b * ts), 0), npool - 1)
    return ((tl.load(req_id + row) == page0) & (tl.load(req_cov + row) == 1)).to(tl.int64)


_FIXED = ["table", "ts", "lens", "sub", "rows"]


@triton.jit(do_not_specialize=_FIXED + ["prefix_out", "spt", "desc", "bs", "budget"])
def _validate(table, ts, lens, sub, prefix_out, rows, req_id, req_cov, page_map, owner, fp, last_ref, kpool, kps, spt,
              sts, claim, pstate, ps, vfwd, epoch_ptr, npool, first_bad, fbs, desc, bs, budget, level, VERIFY: tl.constexpr,
              EPOCH_TOP: tl.constexpr, CHUNK: tl.constexpr, PREFIX_OUT: tl.constexpr, ARRAYS: tl.constexpr, LBS: tl.constexpr):
    b = tl.program_id(0)
    prefix = tl.load(lens + b) - sub
    if PREFIX_OUT:
        if tl.program_id(1) == 0:
            tl.store(prefix_out + b, prefix.to(tl.int32))
    i = tl.program_id(1) * CHUNK + tl.arange(0, CHUNK)
    c = _level(lens, sub, bs, budget, level, VERIFY, LBS)
    m = i < tl.minimum(prefix // 128, c)
    now = tl.load(vfwd) + VERIFY
    held = _held(table, ts, rows, req_id, req_cov, b, npool)
    enc = (EPOCH_TOP - (tl.load(epoch_ptr) + 1)) * 512 + (1 - held) * 256 + b
    pp = tl.minimum(tl.maximum(tl.load(table + b * ts + i, mask=m, other=0), 0), npool - 1)
    sp = tl.load(page_map + pp, mask=m, other=-1)
    spc = tl.maximum(sp, 0)
    own = tl.load(owner + spc, mask=m & (sp >= 0), other=-2)
    mapped = m & (sp >= 0) & (own == pp)
    w = tl.arange(0, 8)
    rows8 = pp.to(tl.int64)[:, None] * kps + (w[None, :] // 4) * (127 * (kps // 128)) + (w[None, :] % 4)
    bad = tl.zeros([CHUNK], dtype=tl.int32)
    for a in tl.static_range(ARRAYS):
        pool = kpool + tl.multiple_of((tl.load(desc + (a // 2) * 6 + a % 2) - kpool.to(tl.int64)) // 4, 4)
        stored = tl.load(fp + spc[:, None] * (8 * ARRAYS) + a * 8 + w[None, :], mask=mapped[:, None], other=0)
        cur = tl.load(pool + rows8, mask=mapped[:, None], other=1)
        bad += tl.sum((stored != cur).to(tl.int32), 1)
    valid = mapped & (bad == 0)
    tl.store(spt + b * sts + i, tl.where(valid, sp, -1), mask=m)
    if PREFIX_OUT:
        ncomp = tl.minimum(tl.maximum(prefix // 128, 0), c)
        tl.store(first_bad + b * fbs + tl.program_id(1),
                 tl.minimum(tl.min(tl.where(m & ~valid, i, 1 << 30), 0), ncomp).to(tl.int32))
    tl.store(last_ref + spc, tl.zeros_like(spc) + now, mask=mapped)
    stale = m & ~valid
    tl.atomic_min(claim + pp, tl.zeros_like(pp).to(tl.int64) + enc, mask=stale)
    tl.store(pstate + b * ps + i, tl.where(stale, tl.where(mapped, 1, 2), 0).to(tl.int8), mask=m)


@triton.jit(do_not_specialize=_FIXED + ["nwork", "nch", "bs", "budget"])
def _collect(table, ts, lens, sub, rows, req_id, req_cov, page_map, owner, last_ref, claim, pstate, ps, lists, ls,
             lstride, counts, cb, cstride, cands, ccounts, vfwd, epoch_ptr, npool, P, nwork, nch, bs, budget, level,
             VERIFY: tl.constexpr, EPOCH_TOP: tl.constexpr, CHUNK: tl.constexpr, CB: tl.constexpr, LBS: tl.constexpr, LAG: tl.constexpr):
    pid = tl.program_id(0)
    if pid < nwork:
        b = pid // nch
        c = pid % nch
        i = c * CHUNK + tl.arange(0, CHUNK)
        m = i < tl.minimum((tl.load(lens + b) - sub) // 128, _level(lens, sub, bs, budget, level, VERIFY, LBS))
        held = _held(table, ts, rows, req_id, req_cov, b, npool)
        enc = (EPOCH_TOP - (tl.load(epoch_ptr) + 1)) * 512 + (1 - held) * 256 + b
        st = tl.load(pstate + b * ps + i, mask=m, other=0).to(tl.int32)
        pp = tl.minimum(tl.maximum(tl.load(table + b * ts + i, mask=m, other=0), 0), npool - 1)
        mine = m & (st > 0) & (tl.load(claim + pp, mask=m & (st > 0), other=0) == enc)
        pos = c * CHUNK + tl.cumsum(mine.to(tl.int32), 0) - 1
        sp = tl.load(page_map + pp, mask=mine & (st == 1), other=-1)
        tl.store(lists + b * ls + pos, pp, mask=mine)
        tl.store(lists + lstride + b * ls + pos, tl.where(st == 1, sp, -1), mask=mine)
        tl.store(counts + b * cb + c, tl.sum(mine.to(tl.int32), 0))
        tl.store(counts + cstride + b * cb + c, tl.sum((mine & (st == 2)).to(tl.int32), 0))
    else:
        blk = pid - nwork
        j = blk * CB + tl.arange(0, CB)
        jm = j < P
        own = tl.load(owner + j, mask=jm, other=0)
        free = jm & (own < 0)
        ev = jm & (own >= 0) & (tl.load(last_ref + j, mask=jm, other=0) < tl.load(vfwd) + VERIFY - LAG)
        tl.store(cands + blk * CB + tl.cumsum(free.to(tl.int32), 0) - 1, j, mask=free)
        tl.store(cands + P + blk * CB + tl.cumsum(ev.to(tl.int32), 0) - 1, j, mask=ev)
        tl.store(ccounts + blk, tl.sum(free.to(tl.int32), 0))
        tl.store(ccounts + (P + CB - 1) // CB + blk, tl.sum(ev.to(tl.int32), 0))


@triton.jit(do_not_specialize=_FIXED + ["bs", "nch", "nvch", "max_work",
                                       "cov_len", "budget"])
def _allocate(table, ts, lens, sub, rows, bs, req_id, req_cov, page_map, owner, fp, last_ref, lists, ls, lstride,
              counts, cb, cstride, nch, cands, ccounts, vfwd, epoch_ptr, work_pool, work_shadow, work_count, P, npool,
              margin, max_work, first_bad, fbs, nvch, cov_len, budget, level, COV_LEN: tl.constexpr, VERIFY: tl.constexpr,
              BS: tl.constexpr, NC: tl.constexpr, NCV: tl.constexpr, NB: tl.constexpr, CHUNK: tl.constexpr, CB: tl.constexpr,
              BLOCK: tl.constexpr, FPW: tl.constexpr):
    now = tl.load(vfwd) + VERIFY
    lev = _level(lens, sub, bs, budget, level, VERIFY, BS)
    bi = tl.arange(0, BS)
    bm = bi < bs
    act = bm & ((tl.load(lens + bi, mask=bm, other=0) - sub) // 128 > 0)
    ci = tl.arange(0, NC)
    row = tl.load(rows + bi, mask=bm, other=0)
    page0 = tl.minimum(tl.maximum(tl.load(table + bi * ts, mask=bm, other=0), 0), npool - 1)
    cov = tl.where(act & (tl.load(req_id + row, mask=bm, other=-1) == page0), tl.load(req_cov + row, mask=bm, other=0),
                   0)
    cmask = bm[:, None] & (ci[None, :] < nch)
    n_items = tl.sum(tl.load(counts + bi[:, None] * cb + ci[None, :], mask=cmask, other=0), 1)
    demand = tl.sum(tl.load(counts + cstride + bi[:, None] * cb + ci[None, :], mask=cmask, other=0), 1)
    nb = (P + CB - 1) // CB
    k_i = tl.arange(0, NB)
    fcnt = tl.load(ccounts + k_i, mask=k_i < nb, other=0)
    ecnt = tl.load(ccounts + nb + k_i, mask=k_i < nb, other=0)
    fend = tl.cumsum(fcnt, 0)
    eend = tl.cumsum(ecnt, 0)
    n_free = tl.sum(fcnt, 0)
    n_cand = n_free + tl.sum(ecnt, 0)
    held = act & (cov == 1)
    used = tl.sum(tl.where(held, demand, 0), 0)
    ask = tl.where(held | ~act, 0, demand + margin)
    fits = (used + tl.cumsum(ask, 0)) <= n_cand
    cov = tl.where(act, tl.where(held, 1, tl.where(fits, 1, -1)), 0)
    tl.store(req_cov + row, cov, mask=act)
    tl.store(req_id + row, page0, mask=act)
    if COV_LEN:
        cv = tl.arange(0, NCV)
        lead = tl.min(tl.load(first_bad + bi[:, None] * fbs + cv[None, :], mask=bm[:, None] & (cv[None, :] < nvch), other=1 << 30), 1)
        tl.store(cov_len + bi, tl.minimum(lead, tl.minimum(tl.maximum((tl.load(lens + bi, mask=bm, other=0) - sub) // 128, 0), lev)),
                 mask=bm)
    n_b = tl.where(cov == 1, n_items, 0)
    ends = tl.cumsum(n_b, 0)
    total = tl.sum(n_b, 0)
    k = 0
    a = 0
    start = 0
    while (start < total) & (k < max_work):
        t = start + tl.arange(0, BLOCK)
        tm = t < total
        b_of = tl.sum((ends[None, :] <= t[:, None]).to(tl.int32), 1)
        idx = t - tl.sum(tl.where(bi[None, :] < b_of[:, None], n_b[None, :], 0), 1)
        cnt = tl.load(counts + b_of[:, None] * cb + ci[None, :], mask=tm[:, None] & (ci[None, :] < nch), other=0)
        c_of = tl.sum((tl.cumsum(cnt, 1) <= idx[:, None]).to(tl.int32), 1)
        pos = c_of * CHUNK + idx - tl.sum(tl.where(ci[None, :] < c_of[:, None], cnt, 0), 1)
        pp = tl.load(lists + b_of * ls + pos, mask=tm, other=0)
        sp = tl.load(lists + lstride + b_of * ls + pos, mask=tm, other=-1)
        is_alloc = tm & (sp < 0)
        arank = a + tl.cumsum(is_alloc.to(tl.int32), 0) - 1
        ok = tm & (~is_alloc | (arank < n_cand))
        wrank = k + tl.cumsum(ok.to(tl.int32), 0) - 1
        keep = ok & (wrank < max_work)
        got = keep & is_alloc
        isf = arank < n_free
        r = tl.where(isf, arank, arank - n_free)
        ends_k = tl.where(isf[:, None], fend[None, :], eend[None, :])
        cnt_k = tl.where(isf[:, None], fcnt[None, :], ecnt[None, :])
        blk = tl.sum((ends_k <= r[:, None]).to(tl.int32), 1)
        off = r - tl.sum(tl.where(k_i[None, :] < blk[:, None], cnt_k, 0), 1)
        c = tl.load(cands + tl.where(isf, 0, P) + blk * CB + off, mask=got, other=0)
        tgt = tl.where(got, c, sp)
        old = tl.load(owner + c, mask=got, other=-1)
        tl.store(page_map + old, tl.zeros_like(old) - 1, mask=got & (old >= 0))
        tl.store(page_map + pp, tgt, mask=got)
        tl.store(owner + tgt, pp, mask=got)
        for w in tl.static_range(FPW):
            tl.store(fp + tgt * FPW + w, tl.zeros_like(tgt) - 1, mask=keep)
        tl.store(last_ref + tgt, tl.zeros_like(tgt) + now, mask=keep)
        tl.store(work_pool + wrank, pp, mask=keep)
        tl.store(work_shadow + wrank, tgt, mask=keep)
        k += tl.sum(keep.to(tl.int32), 0)
        a += tl.sum(got.to(tl.int32), 0)
        start += BLOCK
    tl.store(work_count, k)
    tl.store(epoch_ptr, tl.load(epoch_ptr) + 1)
    if VERIFY:
        tl.store(vfwd, now)
        tl.store(level, lev)


@triton.jit(do_not_specialize=["loc", "n"])
def _invalidate(loc, n, page_map, owner, npool, BLOCK: tl.constexpr):
    j = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    jm = j < n
    page = tl.minimum(tl.maximum(tl.load(loc + j, mask=jm, other=0) // 128, 0), npool - 1)
    sp = tl.load(page_map + page, mask=jm, other=-1)
    hit = jm & (sp >= 0)
    tl.store(owner + tl.maximum(sp, 0), tl.zeros_like(sp) - 1, mask=hit)
    tl.store(page_map + page, tl.zeros_like(sp) - 1, mask=hit)


class Fused:
    def __init__(self, st: ShadowState, max_bs: int, max_pages: int):
        dev = st.owner.device
        self.st = st
        self.nch_max = triton.cdiv(max_pages, CHUNK)
        self.ncb = triton.cdiv(st.pages, CB)
        self.claim = torch.full((st.npool + 1,), (1 << 62), dtype=torch.int64, device=dev)
        self.pstate = torch.zeros((max_bs, max_pages), dtype=torch.int8, device=dev)
        self.lists = torch.full((2, max_bs, max_pages), -1, dtype=torch.int32, device=dev)
        self.counts = torch.zeros((2, max_bs, self.nch_max), dtype=torch.int32, device=dev)
        self.cands = torch.zeros((2 * st.pages + 1,), dtype=torch.int32, device=dev)
        self.ccounts = torch.zeros((2, self.ncb), dtype=torch.int32, device=dev)
        self.epoch = torch.zeros((1,), dtype=torch.int64, device=dev)
        self.nvch_max = triton.cdiv(max_pages, VCHUNK)
        self.first_bad = torch.zeros((max_bs, self.nvch_max), dtype=torch.int32, device=dev)
        self.max_bs, self.max_pages = max_bs, max_pages
        self.caches = st.fp.shape[1] // (2 * FP_UNIT)
        assert st.fp.shape[1] == fp_words(self.caches)

    def warmup(self, k_pool, spt, prefix_out, cov_len) -> None:
        dev = k_pool.device
        cols = spt.shape[1]
        table = torch.zeros((1, cols), dtype=torch.int32, device=dev)
        lens = torch.zeros((1,), dtype=torch.int32, device=dev)
        rows = torch.zeros((1,), dtype=torch.int64, device=dev)
        desc = torch.zeros((self.caches, 6), dtype=torch.int64, device=dev)
        self.invalidate(torch.zeros((1,), dtype=torch.int64, device=dev))
        self.plan(table, lens, rows, k_pool, True, 0, spt[:1], sub=8, prefix_out=prefix_out[:1],
                  cov_len=cov_len[:1], desc=desc)
        self.plan(table, lens, rows, k_pool, False, 0, spt[:1], desc=desc)

    def invalidate(self, out_cache_loc: torch.Tensor) -> None:
        n = out_cache_loc.numel()
        if n:
            _invalidate[(triton.cdiv(n, 1024),)](out_cache_loc, n, self.st.page_map, self.st.owner, self.st.npool,
                                                 BLOCK=1024, num_warps=4)

    def plan(self, page_table, lens, req_rows, k_pool, verify: bool, margin: int = 64, spt=None, sub: int = 0,
             prefix_out=None, cap: int | None = None, cov_len=None, desc=None, budget=None):
        st = self.st
        bud = budget if isinstance(budget, torch.Tensor) else st.budget
        if verify and not isinstance(budget, torch.Tensor):
            st.budget.fill_(NO_LEVEL if budget is None else int(budget))
        bs, maxp = page_table.shape
        assert bs <= self.max_bs and maxp <= self.max_pages
        assert desc is not None and desc.dtype == torch.int64 and tuple(desc.shape) == (self.caches, 6)
        out = spt if spt is not None else torch.empty((bs, maxp), dtype=torch.int32, device=page_table.device)
        kw = k_pool.view(torch.int32)
        kps = kw.stride(0)
        assert kw.stride(1) * 128 == kps and kw.is_contiguous()
        V = 1 if verify else 0
        table = page_table.contiguous()
        lens, rows = lens.contiguous(), req_rows.contiguous()
        assert prefix_out is None or (prefix_out.dtype == torch.int32 and prefix_out.shape == (bs,))
        assert cov_len is None or (prefix_out is not None and cov_len.dtype == torch.int32 and cov_len.shape == (bs,))
        nch, nvch = triton.cdiv(maxp, CHUNK), triton.cdiv(maxp, VCHUNK)
        lbs = max(16, triton.next_power_of_2(self.max_bs))
        _validate[(bs, nvch)](table, table.stride(0), lens, sub, prefix_out if prefix_out is not None else lens, rows,
                             st.req_id, st.req_cov, st.page_map, st.owner, st.fp, st.last_ref, kw, kps, out,
                             out.stride(0), self.claim, self.pstate, self.pstate.stride(0), st.vfwd, self.epoch,
                             st.npool, self.first_bad, self.first_bad.stride(0), desc, bs, bud, st.level, VERIFY=V, EPOCH_TOP=EPOCH_TOP,
                             CHUNK=VCHUNK, PREFIX_OUT=prefix_out is not None, ARRAYS=2 * self.caches, LBS=lbs, num_warps=VWARPS)
        _collect[(bs * nch + self.ncb,)](table, table.stride(0), lens, sub, rows, st.req_id, st.req_cov, st.page_map,
                                         st.owner, st.last_ref, self.claim, self.pstate, self.pstate.stride(0),
                                         self.lists, self.lists.stride(1), self.lists.stride(0), self.counts,
                                         self.counts.stride(1), self.counts.stride(0), self.cands, self.ccounts,
                                         st.vfwd, self.epoch, st.npool, st.pages, bs * nch, nch, bs, bud, st.level, VERIFY=V,
                                         EPOCH_TOP=EPOCH_TOP, CHUNK=CHUNK, CB=CB, LBS=lbs, LAG=EVICT_LAG, num_warps=4)
        _allocate[(1,)](table, table.stride(0), lens, sub, rows, bs, st.req_id, st.req_cov, st.page_map, st.owner,
                        st.fp, st.last_ref, self.lists, self.lists.stride(1), self.lists.stride(0), self.counts,
                        self.counts.stride(1), self.counts.stride(0), nch, self.cands, self.ccounts, st.vfwd,
                        self.epoch, st.work_pool, st.work_shadow, st.work_count, st.pages, st.npool, margin,
                        st.max_work if cap is None else min(cap, st.max_work), self.first_bad,
                        self.first_bad.stride(0), nvch, cov_len if cov_len is not None else lens, bud, st.level, COV_LEN=cov_len is not None,
                        VERIFY=V,
                        BS=lbs,
                        NC=max(2, triton.next_power_of_2(self.nch_max)), NCV=max(2, triton.next_power_of_2(self.nvch_max)), NB=max(2, triton.next_power_of_2(self.ncb)),
                        CHUNK=CHUNK, CB=CB, BLOCK=128, FPW=st.fp.shape[1], num_warps=8)
        return out
