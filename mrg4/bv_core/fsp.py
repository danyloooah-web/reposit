import torch
import triton
import triton.language as tl
from bv_core import levlog

FSP_ON = True
PAGE, CHUNK = 128, 256
INTERPRET = False


class _S:
    ok = None
    why = ""
    served = 0


@triton.jit(do_not_specialize=["Table", "Lens", "Cu", "Far", "Near", "Out", "pages", "ST", "SO"])
def _plan(Table, Lens, Cu, Far, Near, Out, pages, ST, SO, EXTENT: tl.constexpr, PAGE: tl.constexpr, CHUNK: tl.constexpr):
    b = tl.program_id(0)
    n = tl.load(Lens + b)
    q = tl.load(Cu + b + 1) - tl.load(Cu + b)
    shift = tl.maximum((n - q - EXTENT) // PAGE, 0)
    i = tl.program_id(1) * CHUNK + tl.arange(0, CHUNK)
    m = i < pages
    at = tl.minimum(i + shift, pages - 1)
    tl.store(Out + b * SO + i, tl.load(Table + b * ST + at, m, other=0), m)
    if tl.program_id(1) == 0:
        tl.store(Far + b, shift * PAGE)
        tl.store(Near + b, n - shift * PAGE)


def by_ops(table, lens, cu, extent):
    q_lens = (cu[1:] - cu[:-1]).to(torch.int32)
    cached = lens - q_lens
    far = torch.clamp((cached - extent) // PAGE, min=0).to(torch.int32) * PAGE
    shift = far // PAGE
    pages = table.shape[1]
    idx = torch.clamp(torch.arange(pages, device=table.device, dtype=torch.int32)[None, :] + shift[:, None], max=pages - 1)
    return far, torch.gather(table, 1, idx.long()).to(table.dtype), lens - far


def by_kernel(table, lens, cu, extent):
    b, pages = table.shape
    far, near = torch.empty((b,), dtype=torch.int32, device=table.device), torch.empty((b,), dtype=torch.int32, device=table.device)
    out = torch.empty((b, pages), dtype=torch.int32, device=table.device)
    _plan[(b, triton.cdiv(pages, CHUNK))](table, lens, cu, far, near, out, pages, table.stride(0), out.stride(0), EXTENT=int(extent), PAGE=PAGE, CHUNK=CHUNK, num_warps=1)
    return far, out, near


def fits(table, lens, cu):
    return (table.dim() == 2 and table.dtype == lens.dtype == cu.dtype == torch.int32 and lens.dim() == cu.dim() == 1 and lens.shape[0] == table.shape[0] == cu.shape[0] - 1 and lens.is_contiguous() and cu.is_contiguous() and table.stride(1) == 1 and table.shape[1] > 0)


def plan(table, lens, cu, extent):
    arm = levlog.arm("FSP")
    on = FSP_ON and _S.ok is True and arm is not False and fits(table, lens, cu)
    levlog.count("FSP", on)
    if not on:
        return by_ops(table, lens, cu, extent)
    _S.served += 1
    return by_kernel(table, lens, cu, extent)


def _case(b, pages, seed, device):
    g = torch.Generator().manual_seed(1320 + seed)
    n = min(b, 1 + seed % 5)
    ql = torch.zeros(b, dtype=torch.int64)
    ql[:n] = torch.randint(1, 700, (n,), generator=g)
    lens = torch.zeros(b, dtype=torch.int64)
    for i in range(n):
        hi = pages * PAGE - int(ql[i])
        lens[i] = int(ql[i]) + (0, min(700, hi), min(1024, hi), min(1024 + 127, hi), min(1024 + 128, hi), hi)[(i + seed) % 6]
    table = torch.randint(0, 1 << 20, (b, pages), dtype=torch.int32, generator=g)
    cu = torch.cat([torch.zeros(1, dtype=torch.int64), ql.cumsum(0)])
    return table.to(device), lens.to(torch.int32).to(device), cu.to(torch.int32).to(device)


def prepare(device, capturing):
    if _S.ok is not None or capturing():
        return
    ok, why, n = False, "off", 0
    try:
        if FSP_ON:
            for b, pages in ((1, 9), (64, 600), (16, 257), (64, 1032), (3, 8)):
                for seed in range(12):
                    x = _case(b, pages, seed, device)
                    want, got = by_ops(*x, 1024), by_kernel(*x, 1024)
                    if not all(torch.equal(u, v) and u.dtype == v.dtype for u, v in zip(want, got)):
                        raise ValueError(f"{b} slots, {pages} pages, case {seed}: differs from the tensor ops")
                    n += 1
            ok, why = True, f"{n} batches equal to the tensor ops"
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:200]}"
    _S.ok, _S.why = ok, why
    levlog.line("FSP", "verdict", ok=ok, bits=ok, why=why)
    print(f"[bv_fsp] FSP {'ON' if ok else 'OFF (the tensor ops)'}: {why}", flush=True)
