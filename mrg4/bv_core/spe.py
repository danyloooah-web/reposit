import contextlib
import torch
import triton
import triton.language as tl

SPE_ON = True
PUSHY_ON = True   # r4spx: the peer's partial rows arrive by a copy-engine push (no SM pull over NVLink); prepare-checked, else the pull
PREPUSH_ON = True # r4spx: _spc3 combines the tokens the peer needs first; their push overlaps the rest (prepare-checked + timed)
WIDTH = 2304
MAX_ROWS = 32768
CAPACITY = 1 << ((MAX_ROWS * WIDTH - 1).bit_length())
MIN_ROWS = (CAPACITY >> 1) // WIDTH + 1
STAGE_ROWS = MAX_ROWS // 2 + 64
R, BN, WARPS = 32, 256, 2
ROWS_BN = 256
CH_Y, CH_P = 0, 1
TIMEOUT_MS = 60000
CHECK_ROWS = (MIN_ROWS + 40, MAX_ROWS)
REPEATS = 3
MIN_GAIN = 1.0


class _S:
    ok = None
    eq = False
    why = ""
    name = None
    rank = 0
    buf = peer = hdl = None
    stage = stage_peer = shdl = None
    recv = recv_peer = rhdl = None
    pushy = False
    pushy_why = ""
    side = None
    prepush = False
    prepush_why = ""
    prepushed = False
    split = 0
    key = None
    armed = None
    held = None
    served = 0
    released = 0
    off = 0
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_spe] {msg}", flush=True)


def own(rows, rank):
    edge = rows // 2 // 16 * 16
    return (0, edge) if rank == 0 else (edge, rows)


@triton.jit
def _z(Ym, Yp, row, cols, ok, D: tl.constexpr):
    m = ok & (row >= 0)
    at = tl.maximum(row, 0).to(tl.int64) * D + cols
    a = tl.load(Ym + at, m, other=0).to(tl.float32)
    b = tl.load(Yp + at, m, other=0).to(tl.float32)
    return (a + b).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _zy(Ym, Yp, row, yo, cols, ok, D: tl.constexpr):
    """_z with the peer's partial row at row - yo of Yp (yo 0: the peer's buffer; else this rank's receive rows)."""
    m = ok & (row >= 0)
    at = tl.maximum(row, 0).to(tl.int64) * D + cols
    a = tl.load(Ym + at, m, other=0).to(tl.float32)
    b = tl.load(Yp + (at - yo.to(tl.int64) * D), m, other=0).to(tl.float32)
    return (a + b).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _pre(Cache, slot, has, src, bos, cols, ok, SC0, SC1, SC2):
    m = ok & has & (src < bos)
    return tl.load(Cache + slot * SC0 + (src - bos + 3) * SC1 + cols.to(tl.int64) * SC2, m, other=0).to(tl.float32)


@triton.jit(do_not_specialize=["n_rows", "lo", "yo", "SC0", "SC1", "SC2"])
def _spe_roll(Ym, Yp, Weight, Cache, Indices, Mask, Cu, Seq, P, A, Out, Stage, n_rows, lo, yo, SC0, SC1, SC2,
              SW0: tl.constexpr, SW1: tl.constexpr,
              D: tl.constexpr, SCALE: tl.constexpr, EPI: tl.constexpr, RR: tl.constexpr, BNN: tl.constexpr):
    i0 = tl.program_id(0) * RR
    cols = tl.program_id(1) * BNN + tl.arange(0, BNN)
    ok = cols < D
    w0 = tl.load(Weight + cols * SW0 + 0 * SW1, ok, other=0).to(tl.bfloat16).to(tl.float32)
    w1 = tl.load(Weight + cols * SW0 + 1 * SW1, ok, other=0).to(tl.bfloat16).to(tl.float32)
    w2 = tl.load(Weight + cols * SW0 + 2 * SW1, ok, other=0).to(tl.bfloat16).to(tl.float32)
    w3 = tl.load(Weight + cols * SW0 + 3 * SW1, ok, other=0).to(tl.bfloat16).to(tl.float32)
    h1 = _zy(Ym, Yp, lo + i0 - 1, yo, cols, ok, D)
    h2 = _zy(Ym, Yp, lo + i0 - 2, yo, cols, ok, D)
    h3 = _zy(Ym, Yp, lo + i0 - 3, yo, cols, ok, D)
    for i in range(RR):
        rl = i0 + i
        live = rl < n_rows
        r = lo + tl.minimum(rl, n_rows - 1)
        seq = tl.load(Seq + r)
        bos = tl.load(Cu + seq)
        slot = tl.load(Indices + seq).to(tl.int64)
        has = (tl.load(Mask + seq) != 0) & (slot > 0)
        cur = _zy(Ym, Yp, r, yo, cols, ok, D)
        v1 = tl.where(r - 1 >= bos, h1, _pre(Cache, slot, has, r - 1, bos, cols, ok, SC0, SC1, SC2))
        v2 = tl.where(r - 2 >= bos, h2, _pre(Cache, slot, has, r - 2, bos, cols, ok, SC0, SC1, SC2))
        v3 = tl.where(r - 3 >= bos, h3, _pre(Cache, slot, has, r - 3, bos, cols, ok, SC0, SC1, SC2))
        acc = tl.fma(v3, w0, tl.zeros_like(v3))
        acc = tl.fma(v2, w1, acc)
        acc = tl.fma(v1, w2, acc)
        acc = tl.fma(cur, w3, acc)
        acc = acc + cur
        acc = acc * SCALE
        b = acc.to(tl.bfloat16).to(tl.float32)
        at = r.to(tl.int64) * D + cols
        keep = ok & live
        if EPI == 1:
            s = tl.load(P + at, keep, other=0).to(tl.float32)
            s = s + tl.load(A + at, keep, other=0).to(tl.float32)
            res = s + b
        else:
            res = tl.load(A + at, keep, other=0).to(tl.float32) + b
        tl.store(Out + at, res, keep)
        tl.store(Stage + rl.to(tl.int64) * D + cols, res, keep)
        h3 = h2
        h2 = h1
        h1 = cur


@triton.jit(do_not_specialize=["n"])
def _spe_rows(Ym, Yp, Src, Dst, E, n, D: tl.constexpr, BNN: tl.constexpr):
    i = tl.program_id(0)
    cols = tl.program_id(1) * BNN + tl.arange(0, BNN)
    ok = cols < D
    src = tl.load(Src + i)
    dst = tl.load(Dst + i).to(tl.int64)
    z = _z(Ym, Yp, src, cols, ok, D)
    tl.store(E + dst * D + cols, z, ok)


def _tables(qsl, track, rows, device):
    b = qsl.shape[0] - 1
    q = qsl.to(torch.int64)
    m = (q[1:] - q[:-1]).clamp(min=0, max=3)
    qsl2 = torch.zeros(b + 1, dtype=qsl.dtype, device=device)
    qsl2[1:] = m.cumsum(0).to(qsl.dtype)
    j = torch.arange(3, dtype=torch.int64, device=device)
    valid = j[None, :] < m[:, None]
    src = torch.where(valid, q[1:, None] - m[:, None] + j[None, :], torch.full_like(valid, -1, dtype=torch.int64))
    dst = torch.where(valid, qsl2[:-1, None].to(torch.int64) + j[None, :], torch.full_like(valid, 3 * b, dtype=torch.int64))
    srcs, dsts, n3 = [src.reshape(-1)], [dst.reshape(-1)], 0
    idx3 = None
    if track is not None:
        n3 = track.numel()
        srcs.append(track.reshape(-1).to(torch.int64).clamp(min=0, max=rows - 1))
        dsts.append(torch.arange(3 * b + 1, 3 * b + 1 + n3, dtype=torch.int64, device=device))
        idx3 = torch.arange(n3, dtype=torch.int32, device=device).view(track.shape)
    return torch.cat(srcs), torch.cat(dsts), qsl2, idx3, 3 * b + 1 + n3, 3 * b + 1


def _signal(ch):
    _S.shdl.put_signal(1 - _S.rank, ch, TIMEOUT_MS)


def _wait(ch):
    _S.shdl.wait_signal(1 - _S.rank, ch, TIMEOUT_MS)


def run(y, yp, weight, cache, safe_idx, mask, cu, si, qsl, track, track_fn, update_fn, partial, attention, out, scale):
    rows, dev = y.shape[0], y.device
    lo, hi = own(rows, _S.rank)
    plo, phi = own(rows, 1 - _S.rank)
    src, dst, qsl2, idx3, n_e, at3 = _tables(qsl, track, rows, dev)
    e = torch.empty((n_e, WIDTH), dtype=y.dtype, device=dev)
    ypl, yo = yp, 0
    if _S.prepushed:
        # r4spx: split_combine pushed those rows on the side stream while _spc3 combined the rest; join it before the signal
        _S.prepushed = False
        torch.cuda.current_stream(dev).wait_stream(_S.side)
    elif _S.pushy:
        # r4spx: this rank's partial of the peer's rows (and the three above the peer's edge) into the peer's receive rows by
        # the copy engine, then the signal; the peer read its receive rows of the last visit before its CH_P signal, which
        # this rank waited for. The roll then reads the peer's partial of its own rows locally (row r at r - yo).
        a = max(plo - 3, 0)
        _S.recv_peer[: (phi - a) * WIDTH].view(phi - a, WIDTH).copy_(y[a:phi])
    if _S.pushy:
        yo = max(lo - 3, 0)
        ypl = _S.recv[: (hi - yo) * WIDTH].view(hi - yo, WIDTH)
    _signal(CH_Y)
    _wait(CH_Y)
    _spe_rows[(src.numel(), triton.cdiv(WIDTH, ROWS_BN))](y, yp, src, dst, e, src.numel(), WIDTH, ROWS_BN, num_warps=2, enable_fp_fusion=False)
    if track is not None:
        track_fn(e[at3:], idx3)
    stage = _S.stage_peer[: (hi - lo) * WIDTH].view(hi - lo, WIDTH)
    _spe_roll[(triton.cdiv(hi - lo, R), triton.cdiv(WIDTH, BN))](
        y, ypl, weight, cache, safe_idx, mask, cu, si, attention if partial is None else partial, attention, out, stage, hi - lo, lo, yo,
        cache.stride(0), cache.stride(1), cache.stride(2), weight.stride(0), weight.stride(1), WIDTH, scale, 2 if partial is None else 1, R, BN,
        num_warps=WARPS, enable_fp_fusion=False)
    _signal(CH_P)
    update_fn(e, qsl2)
    _wait(CH_P)
    out[plo:phi].copy_(_S.stage[: (phi - plo) * WIDTH].view(phi - plo, WIDTH))
    return out


def _stock_group():
    from sglang.srt.models.inkling_common import inkling2_moe
    return inkling2_moe.get_parallel().moe_ep_group


def defers(x, group):
    rows = _S.armed
    if rows is None or _S.held is not None or _S.buf is None:
        return False
    if not (x.dim() == 2 and tuple(x.shape) == (rows, WIDTH) and x.dtype is torch.bfloat16 and x.is_contiguous()
            and x.data_ptr() == _S.buf.data_ptr() and group.device_group.group_name == _S.name):
        return False
    _S.held = x
    return True


def split_combine(out, tokens, launch):
    """r4spx, cut.sorted_partial's _spc3 on a visit SPE will take with the push: launch(t0, n) combines tokens t0..t0+n-1.
    First the tokens whose rows the peer's roll needs (its rows and the three above its edge), then their push to the
    peer's receive rows on a side stream while the rest are combined; run() joins the side stream before its signal.
    Every token is combined once by the same kernel: the sum buffer's bits are today's."""
    rows = _S.armed
    if not (PREPUSH_ON and _S.prepush and _S.pushy and rows is not None and _S.held is None and not _S.prepushed and _S.side is not None
            and tokens == rows and out.dim() == 2 and tuple(out.shape) == (rows, WIDTH) and out.dtype is torch.bfloat16
            and out.is_contiguous() and out.data_ptr() == _S.buf.data_ptr()):
        return False
    plo, phi = own(rows, 1 - _S.rank)
    a = max(plo - 3, 0)
    main = torch.cuda.current_stream(out.device)
    launch(a, phi - a)
    _S.side.wait_stream(main)
    with torch.cuda.stream(_S.side):
        _S.recv_peer[: (phi - a) * WIDTH].view(phi - a, WIDTH).copy_(out[a:phi])
    if a > 0:
        launch(0, a)
    if phi < rows:
        launch(phi, rows - phi)
    _S.prepushed = True
    _S.split += 1
    return True


def _unpush():
    """A split visit whose epilogue SPE does not run: join the side stream (no signal was sent; the receive rows are scratch)."""
    if _S.prepushed:
        _S.prepushed = False
        torch.cuda.current_stream(_S.buf.device).wait_stream(_S.side)


def _release():
    _unpush()
    x, _S.held = _S.held, None
    if x is not None:
        _S.released += 1
        torch.ops.symm_mem.two_shot_all_reduce_(x.view(-1), "sum", _S.name)


@contextlib.contextmanager
def armed(x, routed, mode):
    from bv_core import levlog
    rows = x.shape[0] if isinstance(x, torch.Tensor) and x.dim() == 2 else 0
    on = (SPE_ON and _S.ok is True and not routed and not mode.is_decode() and not mode.is_target_verify()
          and MIN_ROWS <= rows <= MAX_ROWS and levlog.arm("SPE") is not False)
    _unpush()
    _S.armed, _S.held = (rows if on else None), None
    try:
        yield
    except BaseException:
        _release()
        raise
    finally:
        _S.armed = None
        if _S.held is None:
            _unpush()


def pending(mlp):
    x = _S.held
    if x is None:
        return False
    if isinstance(mlp, torch.Tensor) and mlp.data_ptr() == x.data_ptr() and mlp.shape == x.shape and mlp.dtype == x.dtype and mlp.is_contiguous():
        return True
    _release()
    _S.ok, _S.off = False, _S.off + 1
    say("SPE OFF: the MoE output was not the deferred sum buffer (the two-shot ran late)")
    return False


def _fits(module, y, partial, attention):
    weight = module._weight_2d()
    rows = y.shape[0]
    full = lambda t: t is not None and tuple(t.shape) == (rows, WIDTH) and t.dtype is torch.bfloat16 and t.is_contiguous() and t.data_ptr() % 16 == 0
    return (not getattr(module, "is_dynamic", False) and getattr(module, "use_residual", True) is True
            and tuple(weight.shape) == (WIDTH, 4) and full(attention) and (partial is None or full(partial))), weight


def epilogue(module, y, positions, forward_batch, partial, attention):
    from bv_core import levlog, scf
    _S.held = None
    fits, weight = _fits(module, y, partial, attention)
    meta = module._conv_state(forward_batch) if fits else None
    cache = module._sconv_cache() if fits else None
    pre = meta.precomputed if fits else None
    key = None if not fits else (weight.dtype, weight.stride(), cache.dtype, cache.shape[1:], pre["safe_idx"].dtype, pre["cache_mask"].dtype, pre["cu"].dtype, pre["si"].dtype, meta.query_start_loc.dtype)
    if key != _S.key:
        _S.held = y
        _release()
        levlog.count("SPE", False)
        return scf.epilogue(module, y, positions, forward_batch, partial, attention)
    from sglang.srt.models.inkling_common import inkling2_sconv as m2
    rows = y.shape[0]
    yp = _S.peer[: rows * WIDTH].view(rows, WIDTH)
    out = torch.empty((rows, WIDTH), dtype=torch.bfloat16, device=y.device)
    track = meta.track_conv_indices
    run(y, yp, weight, cache, pre["safe_idx"], pre["cache_mask"], pre["cu"], pre["si"], meta.query_start_loc, track,
        lambda e, idx: module._prepare_extend_sconv_cache(forward_batch, cache, e, idx),
        lambda e, qsl2: m2.update_sconv_cache(x=e, sconv_cache=cache, cache_indices=meta.cache_indices, has_initial_state=meta.has_initial_state, query_start_loc=qsl2),
        partial, attention, out, (4 + 1) ** -0.5)
    _S.served += 1
    levlog.count("SPE", True)
    return out


class _Case:
    def __init__(self, rows, weight, dev, seed):
        g = torch.Generator(device=dev).manual_seed(seed)
        rnd = lambda *s: (torch.randn(s, generator=g, device=dev) * torch.exp(torch.rand((*s[:-1], 1), generator=g, device=dev) * 3 - 1)).to(torch.bfloat16)
        self.rows = rows
        lens = [1, 2, 5, 4001, rows - 4009]
        b = len(lens)
        self.qsl = torch.tensor([0] + list(torch.tensor(lens).cumsum(0).tolist()), dtype=torch.int32, device=dev)
        self.cu = self.qsl.to(torch.int64)
        self.si = torch.repeat_interleave(torch.arange(b, device=dev), torch.tensor(lens, device=dev)).to(torch.int32)
        self.slots = 12
        self.cache0 = rnd(self.slots, 3, WIDTH)
        self.safe_idx = torch.tensor([3, 1, 0, 5, 7], dtype=torch.int64, device=dev)
        self.mask = torch.tensor([True, True, False, True, True], device=dev).view(b, 1, 1)
        self.cache_indices = self.safe_idx.to(torch.int32)
        self.has_init = self.mask.view(-1).clone()
        ends = self.qsl[1:].to(torch.int64)
        self.track = torch.stack([ends - 3 + k for k in range(3)], 1).clamp(min=0).to(torch.int64)
        self.track_mask = torch.tensor([False, True, False, True, True], device=dev)
        self.track_dst = torch.tensor([8, 9, 10, 11, 2], dtype=torch.int64, device=dev)
        self.weight = weight
        self.partial = rnd(rows, WIDTH)
        self.attention = rnd(rows, WIDTH)
        g2 = torch.Generator(device=dev).manual_seed(seed * 7 + 1 + _S.rank)
        self.y = (torch.randn((rows, WIDTH), generator=g2, device=dev) * 2).to(torch.bfloat16)


def _stock_ref(c, z, partial):
    from sglang.kernels.ops.mamba import inkling2_sconv as k
    from sglang.srt.models.inkling_common.sconv import fused_gather_scatter_to_sconv_cache as fgs
    from sglang.srt.models.inkling_common.kernels.sconv import update_sconv_cache as upd
    from sglang.kernels.ops.elementwise.inkling2_residual_add import residual_add
    cache = c.cache0.clone()
    fgs(z, cache, c.track, c.track_mask, c.track_dst)
    conv = torch.empty_like(z)
    w = c.weight
    k._sconv_prefill_kernel[(triton.cdiv(c.rows, 16), triton.cdiv(WIDTH, 128))](
        z, w, None, cache, c.safe_idx, c.mask, c.cu, c.si, conv, c.rows, z.stride(0), *w.stride(), *cache.stride(),
        WIDTH, 4, WIDTH, False, True, (4 + 1) ** -0.5, 16, 128, enable_fp_fusion=False)
    upd(z, cache, c.cache_indices, c.has_init, c.qsl)
    out = c.attention + conv if partial is None else residual_add(partial, c.attention, conv)
    return out, cache


def _mine(c, partial):
    from sglang.srt.models.inkling_common.sconv import fused_gather_scatter_to_sconv_cache as fgs
    from sglang.srt.models.inkling_common.kernels.sconv import update_sconv_cache as upd
    cache = c.cache0.clone()
    rows = c.rows
    y = _S.buf[: rows * WIDTH].view(rows, WIDTH)
    yp = _S.peer[: rows * WIDTH].view(rows, WIDTH)
    out = torch.empty((rows, WIDTH), dtype=torch.bfloat16, device=y.device)
    run(y, yp, c.weight, cache, c.safe_idx, c.mask, c.cu, c.si, c.qsl, c.track,
        lambda e, idx: fgs(e, cache, idx, c.track_mask, c.track_dst),
        lambda e, qsl2: upd(e, cache, c.cache_indices, c.has_init, qsl2),
        partial, c.attention, out, (4 + 1) ** -0.5)
    return out, cache


def _sync(dev):
    torch.cuda.synchronize(dev)
    _S.hdl.barrier(0, TIMEOUT_MS)
    torch.cuda.synchronize(dev)


def _reference(c, dev):
    rows = c.rows
    y = _S.buf[: rows * WIDTH].view(rows, WIDTH)
    y.copy_(c.y)
    _sync(dev)
    torch.ops.symm_mem.two_shot_all_reduce_(y.view(-1), "sum", _S.name)
    z = y.clone()
    _sync(dev)
    y.copy_(c.y)
    _sync(dev)
    return z


def _bits(weight, dev):
    n, first = 0, ""
    for rows in CHECK_ROWS:
        c = _Case(rows, weight, dev, 61 + rows % 97)
        z = _reference(c, dev)
        for partial in (c.partial, None):
            want, want_cache = _stock_ref(c, z, partial)
            for rep in range(REPEATS):
                _S.stage.fill_(float("nan"))
                if _S.recv is not None:
                    _S.recv.fill_(float("nan"))
                _sync(dev)
                got, got_cache = _mine(c, partial)
                _sync(dev)
                bad = int((got.view(torch.int16) != want.view(torch.int16)).sum())
                badc = int((got_cache.view(torch.int16) != want_cache.view(torch.int16)).sum())
                kept = torch.equal(_S.buf[: rows * WIDTH].view(rows, WIDTH), c.y)
                if (bad or badc or not kept) and not first:
                    first = f"{rows} rows, partial {partial is not None}, repeat {rep}: {bad} output / {badc} cache values differ from two-shot + stock conv + residual add, sum buffer kept {kept}"
                n += 1
        del c, z
    if first:
        raise ValueError(first)
    return n


def _times(weight, dev):
    from bv_core import gbench
    rows = MAX_ROWS
    c = _Case(rows, weight, dev, 5)
    y = _S.buf[: rows * WIDTH].view(rows, WIDTH)
    y.copy_(c.y)
    _sync(dev)
    def base():
        torch.ops.symm_mem.two_shot_all_reduce_(y.view(-1), "sum", _S.name)
        _stock_ref(c, y, c.partial)
    def mine():
        _mine(c, c.partial)
    tb = gbench.graph_us(base, dev)  # prefill chunks run inside CUDA graphs: time both paths that way (eager favours the two-shot)
    _sync(dev)
    y.copy_(c.y)
    _sync(dev)
    tm = gbench.graph_us(mine, dev)
    _sync(dev)
    del c
    return tb, tm


def _combine(rows, dev, seed):
    """r4spx check case: a top-8-of-128 MoE combine for _spc3 on this rank's 64 experts (its own routes and products);
    returns launch(out, t0=0, n=None)."""
    from bv_moe import spc3
    top_k, e0 = 8, 64 * _S.rank
    g = torch.Generator(device=dev).manual_seed(seed * 2 + _S.rank)
    ids = torch.rand((rows, 128), generator=g, device=dev).topk(top_k, dim=1).indices.to(torch.int32).reshape(-1)
    order = torch.sort(ids.long(), stable=True).indices
    src2dst = torch.empty_like(ids)
    src2dst[order] = torch.arange(ids.numel(), device=dev, dtype=torch.int32)
    off = torch.searchsorted(ids[order].contiguous(), torch.arange(129, device=dev, dtype=torch.int32)).to(torch.int32)
    offsets = off[e0: e0 + 65].contiguous()
    res = (torch.randn((int(offsets[-1] - offsets[0]), WIDTH), generator=g, device=dev) * 0.4).to(torch.bfloat16)
    amax, w_amax, den = torch.rand(ids.numel(), generator=g, device=dev) * 3 + 0.5, torch.rand(64, generator=g, device=dev) + 0.5, torch.tensor([1.7], device=dev)
    return lambda out, t0=0, n=None: spc3.launch(res, src2dst, offsets, ids, amax, w_amax, den, out, e0, 64, top_k, t0, n)


def _split(rows, k, y):
    _S.armed = rows
    try:
        took = split_combine(y, rows, lambda t0, n: k(y, t0, n))
    finally:
        _S.armed = None
    if not took:
        k(y)
    return took


def _split_bits(weight, dev):
    """Both ranks: split combine + push epilogue against the unsplit combine + push epilogue (sum buffer, out, caches);
    every visit runs the whole protocol on both ranks, a difference raises after the last one."""
    n, first = 0, ""
    for rows in CHECK_ROWS:
        c = _Case(rows, weight, dev, 61 + rows % 97)
        k = _combine(rows, dev, 29 + rows % 89)
        y = _S.buf[: rows * WIDTH].view(rows, WIDTH)
        for partial in (c.partial, None):
            for rep in range(2):
                y.fill_(float("nan"))
                k(y)
                want_y = y.clone()
                _S.stage.fill_(float("nan"))
                _S.recv.fill_(float("nan"))
                _sync(dev)
                want, want_cache = _mine(c, partial)
                _sync(dev)
                y.fill_(float("nan"))
                _S.stage.fill_(float("nan"))
                _S.recv.fill_(float("nan"))
                _sync(dev)
                took = _split(rows, k, y)
                got, got_cache = _mine(c, partial)
                _sync(dev)
                bad = int((got.view(torch.int16) != want.view(torch.int16)).sum())
                badc = int((got_cache.view(torch.int16) != want_cache.view(torch.int16)).sum())
                bady = int((y.view(torch.int16) != want_y.view(torch.int16)).sum())
                if (not took or bad or badc or bady) and not first:
                    first = f"{rows} rows, partial {partial is not None}, repeat {rep}: split {took}, {bad} output / {badc} cache / {bady} sum buffer values differ from the unsplit combine's"
                n += 1
        del c, k, y
    if first:
        raise ValueError(first)
    return n


def _split_times(weight, dev):
    from bv_core import gbench
    rows = MAX_ROWS
    c = _Case(rows, weight, dev, 5)
    k = _combine(rows, dev, 5)
    y = _S.buf[: rows * WIDTH].view(rows, WIDTH)
    def full():
        k(y)
        _mine(c, c.partial)
    def split():
        _split(rows, k, y)
        _mine(c, c.partial)
    _sync(dev)
    tf = gbench.graph_us(full, dev)
    _sync(dev)
    ts = gbench.graph_us(split, dev)
    _sync(dev)
    del c, k
    return tf, ts


def prepare(layer, agree, capturing, agreed):
    if _S.ok is not None or not SPE_ON or capturing():
        return
    from bv_core import gbench, levlog, symm
    dev = layer.controller_weights[0].device
    state = [True, ""]
    def stage(fn):
        if not state[0]:
            return None
        got = None
        try:
            got = fn()
        except Exception as exc:
            state[0], state[1] = False, f"{type(exc).__name__}: {str(exc)[:240]}"
        state[0], state[1] = agreed(state[0], state[1], agree, dev)
        return got
    def bind():
        import torch.distributed._symmetric_memory as symm_mem
        from sglang.kernels.ops.communication import inkling2_comm as comm
        group = _stock_group()
        if group.world_size != 2:
            raise ValueError(f"EP {group.world_size}: written for two ranks")
        if not hasattr(torch.ops.symm_mem, "two_shot_all_reduce_"):
            raise ValueError("no two_shot_all_reduce_")
        name = group.device_group.group_name
        view = comm._multicast_view(group, comm._device(), torch.bfloat16, MAX_ROWS * WIDTH)
        base = comm._multicast_buffer(name, comm._device(), torch.bfloat16, CAPACITY)
        if view.data_ptr() != base.data_ptr() or base.numel() != CAPACITY:
            raise ValueError("stock's BF16 sum buffer is not where the restatement expects it")
        hdl = symm_mem.rendezvous(base, name)
        _S.name, _S.rank, _S.buf, _S.hdl = name, int(hdl.rank), base, hdl
        _S.peer = hdl.get_buffer(1 - _S.rank, (CAPACITY,), torch.bfloat16)
        with torch.inference_mode(False), torch.no_grad():
            _S.stage = symm_mem.empty(STAGE_ROWS * WIDTH, dtype=torch.bfloat16, device=dev)
        with symm.no_multicast():
            _S.shdl = symm_mem.rendezvous(_S.stage, name)
        _S.stage_peer = _S.shdl.get_buffer(1 - _S.rank, (STAGE_ROWS * WIDTH,), torch.bfloat16)
    def bind_recv():
        import torch.distributed._symmetric_memory as symm_mem
        with torch.inference_mode(False), torch.no_grad():
            _S.recv = symm_mem.empty(STAGE_ROWS * WIDTH, dtype=torch.bfloat16, device=dev)
        with symm.no_multicast():
            _S.rhdl = symm_mem.rendezvous(_S.recv, _S.name)
        _S.recv_peer = _S.rhdl.get_buffer(1 - _S.rank, (STAGE_ROWS * WIDTH,), torch.bfloat16)
    weight = layer.mlp_sconv._weight_2d().detach()
    stage(bind)
    if PUSHY_ON and state[0]:
        stage(bind_recv)
        _S.pushy = bool(state[0])
        if not state[0]:
            _S.pushy_why = f"receive rows: {state[1]}"
            state[0], state[1] = True, ""
    said = stage(lambda: _bits(weight, dev))
    if _S.pushy and not state[0]:
        # the push failed its two-rank bits on some rank (both ranks agree): the bundle's pull, checked again
        _S.pushy, _S.pushy_why = False, f"bits: {state[1]}"
        state[0], state[1] = True, ""
        said = stage(lambda: _bits(weight, dev))
    if not _S.pushy:
        _S.recv = _S.recv_peer = _S.rhdl = None
    _S.eq = bool(state[0])
    t = stage(lambda: _times(weight, dev)) if state[0] else None
    take = False
    if t is not None:
        total = gbench.agree_sum([t[0], t[1], 1.0], agree, dev)
        take = total is not None and total[0] >= MIN_GAIN * total[1]
        t = total if total is not None else t
    _S.key = (weight.dtype, weight.stride(), torch.bfloat16, torch.Size([3, WIDTH]), torch.int64, torch.bool, torch.int64, torch.int32, torch.int32)
    _S.ok = bool(state[0] and take)
    _S.why = state[1] if not state[0] else f"{said} visits bit-equal to two-shot + stock conv + residual add (rows {CHECK_ROWS}, both epilogues, caches too); {MAX_ROWS} rows: two-shot + stock {t[0] / t[2]:.0f} us / split {t[1] / t[2]:.0f} us"
    _S.why += f"; peer rows {'pushed (copy engine)' if _S.pushy else 'pulled' + (f' (push off: {_S.pushy_why})' if PUSHY_ON else '')}"
    gbench._empty()
    if _S.ok and _S.pushy and PREPUSH_ON:
        # r4spx: the split combine (_spc3 the peer's tokens first, their push on a side stream) - its own two-rank bits
        # against the unsplit combine + this push epilogue, then graph timings; ranks agree on each step, else unsplit
        def trial(fn):
            ok, why, got = True, "", None
            try:
                got = fn()
            except Exception as exc:
                ok, why = False, f"{type(exc).__name__}: {str(exc)[:240]}"
            ok, why = agreed(ok, why, agree, dev)
            return ok, why, got
        _S.prepush, _S.prepushed, _S.armed = True, False, None
        from bv_core import gbench as _gb  # r4st: a registered side stream
        ok, why, _ = trial(lambda: setattr(_S, "side", _gb.side(dev, "SPE")))
        said2 = ts = None
        if ok:
            ok, why, said2 = trial(lambda: _split_bits(weight, dev))
        if ok:
            ok, why, ts = trial(lambda: _split_times(weight, dev))
        if ok:
            total = gbench.agree_sum([ts[0], ts[1], 1.0], agree, dev)
            ok = total is not None and total[0] >= MIN_GAIN * total[1]
            why = "timing agreement failed" if total is None else (
                f"{said2} split visits bit-equal to the unsplit combine + epilogue (sum buffer, out, caches); {MAX_ROWS} rows "
                f"combine + epilogue: unsplit {total[0] / total[2]:.0f} us / split {total[1] / total[2]:.0f} us")
        _S.prepush, _S.prepush_why, _S.prepushed, _S.armed = bool(ok), why, False, None
        if not _S.prepush:
            _S.side = None
        gbench._empty()
    _S.why += f"; split combine {'ON' if _S.prepush else 'OFF'}" + (f" ({_S.prepush_why})" if _S.prepush_why else "")
    if not _S.ok and _S.stage is not None and not (levlog.AB_ON and _S.eq):
        _S.stage = _S.stage_peer = _S.shdl = None
        _S.recv = _S.recv_peer = _S.rhdl = None
        _S.pushy = _S.prepush = False
        _S.side = None
    levlog.line("SPE", "verdict", ok=_S.ok, bits=_S.eq, why=_S.why)
    say(f"SPE {'ON' if _S.ok else 'OFF (two-shot + conv on every row)'} for {MIN_ROWS}..{MAX_ROWS} rows: {_S.why}")


def status():
    return f"on {_S.ok} ({_S.why}); push {_S.pushy}, split combine {_S.prepush} ({_S.split} visits); served {_S.served}, released {_S.released}, off {_S.off}"
