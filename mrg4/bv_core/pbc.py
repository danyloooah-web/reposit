from __future__ import annotations
import contextlib
import torch
import triton
import triton.language as tl
from bv_base import prefill_split, rel_proj_shear
from bv_core import rik

PBC_ON = True
PBC_SAY = 16
EXTENT, PAD, TILE = rel_proj_shear.EXTENT, rel_proj_shear.PAD, rel_proj_shear.TILE


class _S:
    ok = None
    why = ""
    served = 0
    fallback = 0
    eager = 0
    said = set()
    warmed = set()


def say(msg):
    print(f"[bv_pbc] {msg}", flush=True)


def _require(ok: bool, why: str) -> None:
    if not ok:
        raise RuntimeError(f"ink PBC (N21 captured presheared bias): {why}")


@triton.jit
def _proj_shear_rows(R, PSH, OUT, CU_Q, SEQK, R_S0, R_S1, O_S0, O_S1, total_q, nreq, window_left,
                     HAS_WINDOW: tl.constexpr, HP: tl.constexpr, HEADS: tl.constexpr, DREL: tl.constexpr,
                     EXT: tl.constexpr, NCB: tl.constexpr, ROWS: tl.constexpr, PW: tl.constexpr,
                     SEARCH: tl.constexpr):
    hh = tl.arange(0, HP)
    kk = tl.arange(0, DREL)
    n = tl.arange(0, 128)
    real = tl.load(CU_Q + nreq)
    for rr in range(ROWS):
        row = tl.program_id(0) * ROWS + rr
        ok = (row < real) & (row < total_q)
        rc = tl.maximum(tl.minimum(row, real - 1), 0)
        lo = 0
        hi = nreq - 1
        for _ in tl.static_range(SEARCH):
            mid = (lo + hi + 1) // 2
            take = tl.load(CU_Q + mid) <= rc
            lo = tl.where(take, mid, lo)
            hi = tl.where(take, hi, mid - 1)
        req = lo
        q0 = tl.load(CU_Q + req)
        q_len = tl.load(CU_Q + req + 1) - q0
        k_len = tl.load(SEQK + req)
        offset = k_len - q_len
        p = rc - q0 + offset
        m_block = (rc - q0) // 128
        nbm = tl.minimum((k_len + 127) // 128, ((m_block + 1) * 128 + offset + 127) // 128)
        right = (EXT // 128 + 2 - nbm) * 128 + p + 1
        if HAS_WINDOW:
            reach = tl.minimum(p + 1 - tl.maximum(p - window_left, 0), EXT)
            left_pad = float("-inf")
        else:
            reach = tl.minimum(p + 1, EXT)
            left_pad = 0.0
        a = tl.load(R + rc * R_S0 + hh[:, None] * R_S1 + kk[None, :], mask=hh[:, None] < HEADS, other=0.0)
        out_row = OUT + rc * O_S0 + hh[:, None] * O_S1
        smask = (hh[:, None] < HEADS) & ok
        for cb in range(NCB):
            c0 = cb * 128
            x0 = tl.minimum(tl.maximum(EXT - right + c0 + 256, 0), PW - 136)  # r4w4h: real rows give [c0, c0 + 254]
            sh = x0 % 8
            base = tl.multiple_of(x0 - sh, 8)
            b = tl.load(PSH + sh * (DREL * PW) + kk[:, None] * PW + base + n[None, :])
            val = tl.dot(a, b, out_dtype=tl.float32).to(tl.bfloat16).to(tl.float32)
            d = right - 1 - c0 - n
            res = tl.where(d[None, :] < 0, float("-inf"), tl.where(d[None, :] >= reach, left_pad, val))
            tl.store(out_row + (c0 + n)[None, :], res.to(tl.bfloat16), mask=smask)


def proj_presheared_rows(r: torch.Tensor, prev: torch.Tensor, cu_seqlens_q: torch.Tensor,
                         cache_seqlens: torch.Tensor, window_left: int | None = None, rows: int = 1,
                         warps: int = 2) -> torch.Tensor:
    total_q, heads, d_rel = r.shape
    assert prev.shape == (8, d_rel, rel_proj_shear.SHIFT_W) and prev.is_contiguous() and r.stride(-1) == 1
    assert cu_seqlens_q.dim() == 1 and cu_seqlens_q.numel() >= 2 and cu_seqlens_q.dtype == torch.int32
    nreq = cu_seqlens_q.numel() - 1
    out = torch.empty((-(-total_q // TILE) * TILE, heads, EXTENT + PAD), dtype=r.dtype, device=r.device)
    _proj_shear_rows[(triton.cdiv(total_q, rows),)](
        r, prev, out, cu_seqlens_q, cache_seqlens, r.stride(0), r.stride(1), out.stride(0), out.stride(1),
        total_q, nreq, -1 if window_left is None else window_left, HAS_WINDOW=window_left is not None,
        HP=max(16, triton.next_power_of_2(heads)), HEADS=heads, DREL=d_rel, EXT=EXTENT, NCB=(EXTENT + PAD) // 128,
        ROWS=rows, PW=rel_proj_shear.SHIFT_W, SEARCH=max(1, int(nreq).bit_length()), num_warps=warps)
    return out


def _slots() -> int:
    try:
        from sglang.srt.runtime_context import get_exec, get_schedule
        n = get_exec().graph.cuda_graph_config.prefill.full_prefill_max_req
        if n is None:
            n = max(int(get_schedule().chunked_prefill_size) // 512, 1)
        return max(1, int(n))
    except Exception:
        return 16


def _self_test(psh: torch.Tensor, heads: int) -> str:
    device = psh.device
    gen = torch.Generator(device=device).manual_seed(20261129)
    d_rel, slots = psh.shape[1], _slots()
    cases = ((2304, (700, 1, 300), (30000, 9000, 0)), (512, (512,), (0,)), (1024, (130, 257, 1), (4100, 70, 9000)))
    for t, q_lens, cached in cases:
        q_lens, cached = q_lens[:slots], cached[:slots]
        ql = list(q_lens) + [0] * (slots - len(q_lens))
        pf = list(cached) + [0] * (slots - len(cached))
        real = sum(ql)
        cu = torch.tensor([0, *torch.tensor(ql).cumsum(0).tolist()], dtype=torch.int32, device=device)
        seqk = torch.tensor([c + q for c, q in zip(pf, ql)], dtype=torch.int32, device=device)
        r = torch.randn((t, heads, d_rel), generator=gen, device=device).to(torch.bfloat16)
        for window in (None, 1023):
            want = rel_proj_shear.proj_presheared(r[:real], psh, cu, seqk,
                                                  rel_proj_shear.row_requests(cu, real), window_left=window)
            got = proj_presheared_rows(r, psh, cu, seqk, window_left=window)
            if not torch.equal(got[:real], want[:real]):
                bad = (got[:real] != want[:real]) & ~(got[:real].isnan() & want[:real].isnan())
                return f"T {t} q_lens {q_lens} cached {cached} window {window}: {int(bad.sum())} values differ"
    torch.cuda.synchronize(device)
    return ""


def prepare(module) -> None:
    if not PBC_ON or _S.ok is not None:
        return
    psh = getattr(module, "_bv_psh", None)
    if psh is None or not psh.is_cuda or torch.cuda.is_current_stream_capturing():
        return
    heads = getattr(module, "num_tp_heads", None)
    try:
        heads = int(heads)
        why = _self_test(psh, heads)
    except Exception as exc:
        why = f"self-test error {type(exc).__name__}: {exc}"
    _S.ok, _S.why = not why, why
    say(f"captured presheared bias {'ON' if _S.ok else 'OFF'}: self-test vs the base's kernel "
        f"{'bitwise on every real row (3 capture-shaped batches x 2 windows)' if _S.ok else why} "
        f"(heads {heads}, {_slots()} request slots)")


def _graph_state() -> str:
    compiler = getattr(torch, "compiler", None)
    if compiler is not None and compiler.is_compiling():
        return ""
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import is_in_breakable_cuda_graph
    from sglang.srt.model_executor.runner_utils.prefill_graph import is_in_full_prefill_graph
    capturing = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
    if is_in_breakable_cuda_graph():
        return ""
    if is_in_full_prefill_graph():
        return "capture" if capturing else "warm"
    return "" if capturing else "eager"


@contextlib.contextmanager
def _eager_route(record: bool):
    base_nodes = rel_proj_shear.proj_presheared
    def impl(r, prev, cu, seqk, row_req, window_left=None, **kw):
        if kw or cu.dim() != 1 or cu.dtype != torch.int32:
            return base_nodes(r, prev, cu, seqk, row_req, window_left=window_left, **kw)
        if record:
            _S.warmed.add((r.shape[0], cu.numel() - 1, -1 if window_left is None else window_left, r.shape[1]))
        _S.eager += 1
        return rik.sheared(r, prev, cu, seqk, window_left, proj_presheared_rows)
    rel_proj_shear.proj_presheared = impl
    try:
        yield
    finally:
        rel_proj_shear.proj_presheared = base_nodes


@contextlib.contextmanager
def routed(module, forward_batch):
    if (not PBC_ON or not _S.ok or forward_batch is None
            or getattr(forward_batch.forward_mode, "name", None) != "EXTEND"):
        yield
        return
    state = _graph_state()
    if state in ("eager", "warm"):
        with _eager_route(record=state == "warm"):
            yield
        return
    if state != "capture":
        yield
        return
    psh = getattr(module, "_bv_psh", None)
    _require(psh is not None, "the presheared bias prepare() did not run for this block")
    proj_mod = module.rel_logits_proj
    _require(not getattr(proj_mod, "_bv_presheared", False) and not getattr(proj_mod, "_bv_pbc", False),
             "rel_logits_proj is already routed at entry")
    held = []
    def project(r, log_scaling_tau=None):
        _require(log_scaling_tau is None, "the prefill projection got a log-scaling tau (not this branch)")
        _require(not held, "a second relative-bias projection in one node call")
        _require(r.dim() == 3 and r.stride(-1) == 1 and r.dtype == torch.bfloat16,
                 f"r is {tuple(r.shape)} strides {r.stride()} {r.dtype}")
        placeholder = torch.empty((), dtype=r.dtype, device=r.device).expand(r.shape[0], r.shape[1], EXTENT)
        held.append([placeholder, r, 0])
        return placeholder
    kernels = prefill_split._fa_backend()._fa_kernels
    _require(4 in kernels, f"the FA4 kernel table has versions {sorted(kernels)}, not 4")
    varlen, kvcache = kernels[4]
    def presheared(*args, **kw):
        bias = kw.get("rel_bias")
        if bias is None or kw.get("rel_bias_presheared"):
            return kvcache(*args, **kw)
        _require(bool(held), "a biased FA4 call before this block's projection")
        placeholder, r, _ = held[0]
        mine = (isinstance(bias, torch.Tensor) and bias.stride() == (0, 0, 0)
                and bias.untyped_storage().data_ptr() == placeholder.untyped_storage().data_ptr())
        q = kw["q"]
        rows = q.shape[0]
        _require(bias.dim() == 3 and rows <= r.shape[0] and tuple(bias.shape) == (rows, *placeholder.shape[1:]),
                 f"rel_bias {tuple(bias.shape)} / q {tuple(q.shape)} against the placeholder {tuple(placeholder.shape)}")
        held[0][2] += 1
        cu, seqk = kw.get("cu_seqlens_q"), kw.get("cache_seqlens")
        left, right = tuple(kw.get("window_size") or (-1, -1))
        contract = bool(not args and kw.get("causal") and isinstance(cu, torch.Tensor) and cu.dim() == 1
                        and cu.dtype == torch.int32 and isinstance(seqk, torch.Tensor) and kw.get("score_mod") is None
                        and kw.get("pack_gqa") in (None, False) and right in (-1, 0) and q.shape[1] == r.shape[1])
        key = (rows, cu.numel() - 1, left, q.shape[1]) if contract else None
        if not mine or not contract or key not in _S.warmed:
            _S.fallback += 1
            if _S.fallback <= PBC_SAY:
                why = ("the bias is a copy of the placeholder" if not mine else
                       "outside the caller-sheared contract" if not contract else "no eager warmup compiled it")
                say(f"captured call {key or (rows, 'no key')} -> stock's bias (N20 path): {why}")
            stock_bias = type(proj_mod).forward(proj_mod, r)[:rows]
            call = {k: v for k, v in kw.items() if k != "rel_bias"}
            return kvcache(*args, **call, rel_bias=stock_bias)
        sheared = rik.sheared(r[:rows], psh, cu, seqk, None if left < 0 else left, proj_presheared_rows)
        if rows not in _S.said and len(_S.said) < PBC_SAY:
            _S.said.add(rows)
            say(f"captured bucket {rows} rows: presheared ({'window %d' % left if left >= 0 else 'global'}, "
                f"{kw['cu_seqlens_q'].numel() - 1} request slots)")
        _S.served += 1
        call = {k: v for k, v in kw.items() if k not in ("rel_bias", "rel_bias_prep_cache")}
        return kvcache(**call, rel_bias=sheared, rel_bias_presheared=True)
    presheared._bv_pbc = True
    proj_mod.forward = project
    proj_mod._bv_pbc = True
    kernels[4] = (varlen, presheared)
    try:
        yield
        _require(not held or held[0][2] > 0, "the placeholder never reached FA4's kvcache kernel")
    finally:
        kernels[4] = (varlen, kvcache)
        del proj_mod.forward
        del proj_mod._bv_pbc
