import contextlib
import torch
import triton
import triton.language as tl
from bv_core import gbench, levlog

CSR_ON = True
PAD_ON = True
BLOCK, EXPERTS, MIN_IDS, MAX_IDS = None, 128, 4097, 262144
MIN_GAIN, REPEATS = 1.05, 4
SIZES = (4608, 8192, 14336, 28672, 131072, 262144)


class _S:
    ok = None
    eq = False
    why = ""
    wins = ()
    served = 0
    live = None
    pad_ok = None
    padded = 0
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_csr] {msg}", flush=True)


@triton.jit
def _csr_hist(Ids, Hist, Live, n, BLOCK: tl.constexpr, E: tl.constexpr, PAD: tl.constexpr):
    b = tl.program_id(0)
    at = b * BLOCK + tl.arange(0, BLOCK)
    if PAD:
        n = tl.minimum(n, tl.load(Live) * 8)
    ids = tl.load(Ids + at, at < n, other=0).to(tl.int32)
    h = tl.histogram(ids, E, mask=at < n)
    tl.store(Hist + b * E + tl.arange(0, E), h)


@triton.jit
def _csr_scan(Hist, Counts, Offsets, Start, blocks, BLOCKS: tl.constexpr, E: tl.constexpr):
    b = tl.arange(0, BLOCKS)[:, None]
    e = tl.arange(0, E)
    h = tl.load(Hist + b * E + e[None, :], b < blocks, other=0)
    counts = tl.sum(h, 0)
    ends = tl.cumsum(counts, 0)
    tl.store(Counts + e, counts)
    tl.store(Offsets, 0)
    tl.store(Offsets + 1 + e, ends)
    before = tl.cumsum(h, 0) - h
    smaller = tl.cumsum(h, 1) - h
    tl.store(Start + b * E + e[None, :], (ends - counts)[None, :] + before - smaller, b < blocks)


@triton.jit
def _csr_scatter(Ids, Start, Perm, Live, n, BLOCK: tl.constexpr, E: tl.constexpr, PAD: tl.constexpr):
    b = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    at = b * BLOCK + i
    if PAD:
        last = n
        n = tl.minimum(n, tl.load(Live) * 8)
        tl.store(Perm + at, at, (at >= n) & (at < last))
    ids = tl.load(Ids + at, at < n, other=0).to(tl.int32)
    keys = tl.sort(tl.where(at < n, (ids << 12) | i, 0x7FFFFFFF))
    ok = keys != 0x7FFFFFFF
    v = keys >> 12
    src = b * BLOCK + (keys & 0xFFF)
    pos = tl.load(Start + b * E + v, ok, other=0) + i
    tl.store(Perm + pos, src, ok)


def block_of(n):
    return 512 if n <= 16384 else 1024 if n <= 65536 else 2048


def launch(ids, live=None):
    n, dev = ids.numel(), ids.device
    size = BLOCK or block_of(n)
    blocks = triton.cdiv(n, size)
    hist = torch.empty((blocks, EXPERTS), dtype=torch.int32, device=dev)
    start = torch.empty_like(hist)
    counts = torch.empty(EXPERTS, dtype=torch.int32, device=dev)
    offsets = torch.empty(EXPERTS + 1, dtype=torch.int32, device=dev)
    perm = torch.empty(n, dtype=torch.int32, device=dev)
    at = counts if live is None else live
    _csr_hist[(blocks,)](ids, hist, at, n, size, EXPERTS, live is not None, num_warps=4)
    cap = max(4, triton.next_power_of_2(blocks))
    _csr_scan[(1,)](hist, counts, offsets, start, blocks, cap, EXPERTS, num_warps=8 if cap <= 64 else 16)
    _csr_scatter[(blocks,)](ids, start, perm, at, n, size, EXPERTS, live is not None, num_warps=4 if size < 2048 else 8)
    return counts, offsets, perm


def fits(ids):
    return ids.dim() == 1 and ids.is_contiguous() and ids.dtype in (torch.int16, torch.int32) and MIN_IDS <= ids.numel() <= MAX_IDS


def takes(n):
    return _S.ok is True and min(SIZES, key=lambda s: abs(s - n)) in _S.wins


def real_rows(x, forward_batch, capturing):
    if not PAD_ON or _S.pad_ok is not True or not capturing():
        return None
    try:
        mode = forward_batch.forward_mode
        if mode.is_decode() or mode.is_target_verify() or x.shape[0] != forward_batch.input_ids.shape[0]:
            return None
        from bv_core import kv8
        cu = kv8._backend().forward_metadata.cu_seqlens_q
        if cu.dtype != torch.int32 or cu.dim() != 1 or cu.numel() < 2 or cu.device != x.device:
            return None
        return cu[-1:]
    except Exception:
        return None


@contextlib.contextmanager
def real(live):
    saved, _S.live = _S.live, live if live is None or levlog.arm("PAD") is not False else None
    if live is not None:
        levlog.count("PAD", _S.live is not None)
        _S.padded += _S.live is not None
    try:
        yield
    finally:
        _S.live = saved


def check_pad(device):
    g = torch.Generator(device=device).manual_seed(142)
    n_cases = 0
    for n in (4104, 8192, 24576, 49152, 262144):
        for rows in (0, 1, 7, n // 16, n // 8 - 1, n // 8):
            w = torch.rand(EXPERTS, generator=g, device=device) ** 3
            flat = torch.multinomial(w, n, replacement=True, generator=g).to(torch.int16)
            live = torch.tensor([rows], dtype=torch.int32, device=device)
            counts = torch.bincount(flat[: 8 * rows].to(torch.int64), minlength=EXPERTS).to(torch.int32)
            offsets = torch.zeros(EXPERTS + 1, dtype=torch.int32, device=device)
            offsets[1:] = torch.cumsum(counts, 0)
            perm = torch.cat([torch.sort(flat[: 8 * rows], stable=True).indices.to(torch.int32), torch.arange(8 * rows, n, dtype=torch.int32, device=device)])
            for _ in range(REPEATS):
                torch.empty(n, dtype=torch.int32, device=device).random_()
                got = launch(flat, live)
                if not all(torch.equal(a.to(torch.int32), b) for a, b in zip((counts, offsets, perm), got)):
                    return False, f"{n} ids, {rows} real rows: differs"
            n_cases += 1
    return True, f"{n_cases} cases equal to the sort of the real ids, the rest in place"


@contextlib.contextmanager
def routed(m, experts, n):
    on = CSR_ON and experts == EXPERTS and MIN_IDS <= n <= MAX_IDS and m.ROUTE_MAX_IDS < MIN_IDS and (_S.ok is True or (levlog.AB_ON and _S.eq))
    if on:
        arm = levlog.arm("CSR")
        on = arm is not False and (takes(n) or (arm is True and _S.eq))
        levlog.count("CSR", on)
    if not on:
        yield
        return
    limit, real = m.ROUTE_MAX_IDS, m.route_metadata
    def route_metadata(flat, gammas, start, num_local, num_global, *args, **kwargs):
        if flat.numel() <= limit:
            return real(flat, gammas, start, num_local, num_global, *args, **kwargs)
        counts, offsets, perm = launch(flat, _S.live if flat.numel() == n else None) if num_global == EXPERTS and fits(flat) else stock_chain(m, flat, num_global)
        return None, perm, None, counts[start:start + num_local], offsets[start:start + num_local + 1]
    m.ROUTE_MAX_IDS, m.route_metadata = MAX_IDS, route_metadata
    _S.served += 1
    try:
        yield
    finally:
        m.ROUTE_MAX_IDS, m.route_metadata = limit, real


def stock_chain(m, flat, experts=EXPERTS):
    s, p = torch.sort(flat.to(torch.int16), stable=True)
    counts, offsets, _, _ = m.compute_grouped_gemm_metadata(s, experts, block_size_m=128)
    return counts, offsets, p.to(torch.int32)


def prepare(m, device, capturing):
    if _S.ok is not None or not CSR_ON or capturing():
        return
    ok, why, cases, wins = False, "", [], []
    try:
        g = torch.Generator(device=device).manual_seed(581)
        for n in (4104, 8192, 24583, 28671, 49152, 131072, 262144):
            for skew in (0.0, 1.5):
                w = torch.rand(EXPERTS, generator=g, device=device) ** (1 + 4 * skew)
                w[:7] = 0.0
                flat = torch.multinomial(w, n, replacement=True, generator=g).to(torch.int32)
                want = stock_chain(m, flat)
                for _ in range(REPEATS):
                    for x in (flat + 0, flat.to(torch.int16)):
                        junk = [torch.empty(k, dtype=torch.int32, device=device).random_() for k in (n, EXPERTS, EXPERTS + 1, triton.cdiv(n, BLOCK or block_of(n)) * EXPERTS, triton.cdiv(n, BLOCK or block_of(n)) * EXPERTS)]
                        del junk
                        got = launch(x)
                        if not all(torch.equal(a.to(torch.int32), b) for a, b in zip(want, got)):
                            raise ValueError(f"{n} ids, skew {skew}: differs from stock's sort")
        _S.eq = True
        try:
            _S.pad_ok, pad_why = check_pad(device)
        except Exception as exc:
            _S.pad_ok, pad_why = False, f"{type(exc).__name__}: {str(exc)[:200]}"
        levlog.line("PAD", "verdict", ok=bool(_S.pad_ok), bits=bool(_S.pad_ok), why=pad_why)
        say(f"PAD {'ON' if _S.pad_ok else 'OFF (every row of a bucket is routed)'}: {pad_why}")
        for n in SIZES:
            flat = torch.randint(0, EXPERTS, (n,), generator=g, device=device, dtype=torch.int32)
            a = gbench.graph_us(lambda: stock_chain(m, flat), device)
            b = gbench.graph_us(lambda: launch(flat.to(torch.int16)), device)
            take = a >= MIN_GAIN * b
            wins += [n] if take else []
            cases.append([[n], round(a, 1), round(b, 1), take])
        _S.wins, ok = tuple(wins), bool(wins)
        why = "stock's counts, offsets and permutation; ids: stock / own us " + ", ".join(f"{c[0][0]}: {c[1]} / {c[2]}" for c in cases) + f"; serves near {_S.wins}"
        levlog.line("CSR", "timing", cases=cases, failed="")
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:200]}"
    _S.ok, _S.why = ok, why
    levlog.line("CSR", "verdict", ok=bool(ok), bits=_S.eq, why=why)
    say(f"CSR {'ON' if ok else 'OFF (stock sort)'} from {MIN_IDS} ids: {why}")
