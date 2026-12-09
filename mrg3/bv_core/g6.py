import time
import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None
G6_FAR = "off"
G6_TOL = 1e-2
G6_MIN_GAIN = 1.05
G6_MAX_FRESH_LOSS = 1.03


class _State:
    ok = None
    far = ""
    fa3 = None
    fa4 = None
    reason = ""
    served = 0
    declined = 0


def active():
    return bool(_State.ok)


if triton is not None:
    @triton.jit
    def _g6_merge(o_ptr, of_ptr, ln_ptr, lf_ptr, lo_ptr, ok_ptr,
                  s_o0, s_o1, s_f0, s_f1, s_n0, s_n1, s_l0, s_l1, s_q0, s_q1,
                  H: tl.constexpr, D: tl.constexpr, BH: tl.constexpr):
        r = tl.program_id(0).to(tl.int64)
        h = tl.arange(0, BH)
        d = tl.arange(0, D)
        hm = h < H
        ok = tl.load(ok_ptr + r) != 0
        ln = tl.load(ln_ptr + r * s_n0 + h * s_n1, mask=hm, other=0.0)
        if ok:
            lf = tl.load(lf_ptr + r * s_l0 + h * s_l1, mask=hm, other=float("-inf"))
            m = tl.maximum(ln, lf)
            wn = tl.exp(ln - m)
            wf = tl.exp(lf - m)
            s = wn + wf
            tl.store(lo_ptr + r * s_q0 + h * s_q1, m + tl.log(s), mask=hm)
            offs = h[:, None] * s_o1 + d[None, :]
            on = tl.load(o_ptr + r * s_o0 + offs, mask=hm[:, None], other=0.0)
            of = tl.load(of_ptr + r * s_f0 + h[:, None] * s_f1 + d[None, :], mask=hm[:, None], other=0.0)
            o = on * (wn / s)[:, None] + of.to(tl.float32) * (wf / s)[:, None]
            tl.store(o_ptr + r * s_o0 + offs, o, mask=hm[:, None])
        else:
            tl.store(lo_ptr + r * s_q0 + h * s_q1, ln, mask=hm)


def _lse_strides(lse, heads, tokens):
    if lse.dim() == 3 and lse.shape[0] == 1:
        lse = lse[0]
    if tuple(lse.shape) == (heads, tokens):
        return lse, lse.stride(1), lse.stride(0)
    if tuple(lse.shape) == (tokens, heads):
        return lse, lse.stride(0), lse.stride(1)
    raise ValueError(f"unexpected LSE shape {tuple(lse.shape)}")


def merge(o, o_far, lse_near, lse_far, far_ok, lse_out):
    tokens, heads, d = o.shape
    lse_near, n0, n1 = _lse_strides(lse_near, heads, tokens)
    lse_far, l0, l1 = _lse_strides(lse_far, heads, tokens)
    _g6_merge[(tokens,)](o, o_far, lse_near, lse_far, lse_out, far_ok,
                         o.stride(0), o.stride(1), o_far.stride(0), o_far.stride(1), n0, n1, l0, l1,
                         lse_out.stride(0), lse_out.stride(1),
                         H=heads, D=d, BH=triton.next_power_of_2(heads), num_warps=4)


def plan(cache_seqlens, cu_seqlens_q, page_table, tokens, extent, page):
    dev = cache_seqlens.device
    seqlens = cache_seqlens.to(torch.int64)
    cu = cu_seqlens_q.to(torch.int64)
    qlen = cu[1:] - cu[:-1]
    prefix = seqlens - qlen
    far = torch.clamp(torch.div(prefix - extent + 1, page, rounding_mode="floor") * page, min=0)
    near = seqlens - far
    width = page_table.shape[1]
    idx = (torch.div(far, page, rounding_mode="floor")[:, None]
           + torch.arange(width, device=dev, dtype=torch.int64)[None, :]).clamp_(max=width - 1)
    near_pt = torch.gather(page_table, 1, idx.to(torch.int64)).to(page_table.dtype)
    rows = torch.arange(tokens, device=dev, dtype=torch.int64)
    seq_of = torch.searchsorted(cu[1:].contiguous(), rows, right=True)
    real = rows < cu[-1]
    seq_c = seq_of.clamp(max=seqlens.shape[0] - 1)
    far_ok = (real & (far[seq_c] > 0)).to(torch.int8)
    return far.to(torch.int32), near.to(torch.int32), near_pt, far_ok


def _far_call(name, call4, q, k_cache, v_cache, page_table, far_lens, cu_q, max_q, scale):
    if name == "fa3":
        res = _State.fa3(q=q, k_cache=k_cache, v_cache=v_cache, page_table=page_table, cache_seqlens=far_lens,
                         cu_seqlens_q=cu_q, max_seqlen_q=max_q, softmax_scale=scale, causal=False,
                         return_softmax_lse=True)
        return res[0], res[1]
    out = torch.empty(q.shape, dtype=torch.float32, device=q.device)
    res = call4(q=q, k_cache=k_cache, v_cache=v_cache, page_table=page_table, cache_seqlens=far_lens,
                cu_seqlens_q=cu_q, max_seqlen_q=max_q, softmax_scale=scale, causal=False, window_size=(-1, -1),
                return_softmax_lse=True, num_splits=1, pack_gqa=False, out=out)
    return res[0], res[1]


def split_attention(name, call4, q, k_cache, v_cache, page_table, cache_seqlens, cu_q, max_q, scale, rel_bias, out,
                    strided_lse, page):
    tokens, heads, _ = q.shape
    extent = rel_bias.shape[-1]
    far_lens, near_lens, near_pt, far_ok = plan(cache_seqlens, cu_q, page_table, tokens, extent, page)
    o_far, lse_far = _far_call(name, call4, q, k_cache, v_cache, page_table, far_lens, cu_q, max_q, scale)
    kw = dict(q=q, k_cache=k_cache, v_cache=v_cache, page_table=near_pt, cache_seqlens=near_lens, cu_seqlens_q=cu_q,
              max_seqlen_q=max_q, softmax_scale=scale, causal=True, window_size=(-1, -1), return_softmax_lse=True,
              num_splits=1, pack_gqa=False, out=out, rel_bias=rel_bias, rel_bias_prep_cache=None)
    res = call4(**kw)
    o, lse_near = res[0], res[1]
    o = o.view(tokens, heads, -1)
    if strided_lse:
        lse_out = torch.empty(heads, tokens, dtype=torch.float32, device=q.device).T
    else:
        lse_out = torch.empty(tokens, heads, dtype=torch.float32, device=q.device)
    merge(o, o_far.view(tokens, heads, -1), lse_near, lse_far, far_ok, lse_out)
    return o, lse_out


def layer_ok(fa, layer, q, rel_bias, forward_batch):
    if getattr(layer, "out_dtype", None) is not torch.float32 or getattr(layer, "pack_gqa", None):
        return False
    if getattr(layer, "is_cross_attention", False) or getattr(layer, "window_anchor_at_start", False):
        return False
    if layer.head_dim != layer.v_head_dim or layer.head_dim > 256 or getattr(layer, "logit_cap", 0):
        return False
    if rel_bias is None or rel_bias.dim() != 3 or rel_bias.shape[0] != q.shape[0] or rel_bias.shape[-1] % 128:
        return False
    meta = fa.forward_metadata
    if getattr(meta, "cu_seqlens_q", None) is None or getattr(meta, "max_seq_len_q", None) is None:
        return False
    try:
        if fa._ver_for(layer) != 4:
            return False
    except Exception:
        return False
    if getattr(fa, "page_size", 0) != 128:
        return False
    return True


def _paged(g, seqlens, heads_k, d, page, device):
    max_pages = max(1, max(-(-s // page) for s in seqlens))
    num_pages = len(seqlens) * max_pages + 2
    pt = torch.randperm(num_pages, generator=g)[: len(seqlens) * max_pages].view(len(seqlens), max_pages)
    kc = (torch.randn(num_pages, page, heads_k, d, generator=g) * 0.5).to(torch.bfloat16).to(device)
    vc = torch.randn(num_pages, page, heads_k, d, generator=g).to(torch.bfloat16).to(device)
    return pt.to(torch.int32).to(device), kc, vc


def _case(g, prefixes, chunks, pad, device, heads_q=12, heads_k=4, d=128, page=128, extent=1024):
    seqlens = [p + c for p, c in zip(prefixes, chunks)]
    pt, kc, vc = _paged(g, seqlens, heads_k, d, page, device)
    tokens = sum(chunks) + pad
    q = (torch.randn(tokens, heads_q, d, generator=g) * 0.5).to(torch.bfloat16).to(device)
    rb = (torch.randn(tokens, heads_q, extent, generator=g) * 0.7).to(torch.bfloat16).to(device)
    cu = torch.tensor([0] + list(torch.tensor(chunks).cumsum(0).tolist()), dtype=torch.int32, device=device)
    seq = torch.tensor(seqlens, dtype=torch.int32, device=device)
    return dict(q=q, kc=kc, vc=vc, pt=pt, seq=seq, cu=cu, max_q=max(chunks), rb=rb, scale=d ** -0.5, real=sum(chunks))


def _stock(c):
    out = torch.empty(c["q"].shape, dtype=torch.float32, device=c["q"].device)
    res = _State.fa4(q=c["q"], k_cache=c["kc"], v_cache=c["vc"], page_table=c["pt"], cache_seqlens=c["seq"],
                     cu_seqlens_q=c["cu"], max_seqlen_q=c["max_q"], softmax_scale=c["scale"], causal=True,
                     window_size=(-1, -1), return_softmax_lse=True, num_splits=1, pack_gqa=False, out=out,
                     rel_bias=c["rb"], rel_bias_prep_cache=None)
    lse, s0, s1 = _lse_strides(res[1], c["q"].shape[1], c["q"].shape[0])
    return res[0].view(c["q"].shape), lse.as_strided((c["q"].shape[0], c["q"].shape[1]), (s0, s1))


def _own(name, c):
    out = torch.empty(c["q"].shape, dtype=torch.float32, device=c["q"].device)
    return split_attention(name, lambda **kw: _State.fa4(**kw), c["q"], c["kc"], c["vc"], c["pt"], c["seq"], c["cu"],
                           c["max_q"], c["scale"], c["rb"], out, True, 128)


def _err(c, name):
    o_s, l_s = _stock(c)
    o_g, l_g = _own(name, c)
    torch.cuda.synchronize()
    n = c["real"]
    a, b = o_g[:n].float(), o_s[:n].float()
    if not torch.isfinite(a).all() or not torch.isfinite(l_g[:n]).all():
        return float("inf"), float("inf")
    row = ((a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-6)).max().item()
    dl = (l_g[:n] - l_s[:n]).abs().max().item()
    return row, dl


def _time(fn, reps=5):
    fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b))
    return sorted(ts)[len(ts) // 2]


def _check(name, device):
    g = torch.Generator(device="cpu").manual_seed(66)
    worst_row = worst_lse = 0.0
    for prefixes, chunks, pad in (((20480, 0, 3000, 1100), (2048, 777, 129, 64), 8), ((131072,), (1024,), 0),
                                  ((1023, 1024, 1025, 2047), (8, 1, 300, 128), 3)):
        row, dl = _err(_case(g, prefixes, chunks, pad, device), name)
        worst_row, worst_lse = max(worst_row, row), max(worst_lse, dl)
    if not (worst_row <= G6_TOL and worst_lse <= G6_TOL):
        return False, f"{name}: row err {worst_row:.1e} / dLSE {worst_lse:.1e} vs stock"
    long_c = _case(g, (65536,), (8192,), 0, device)
    fresh_c = _case(g, (0,), (8192,), 0, device)
    t_sl, t_ol = _time(lambda: _stock(long_c)), _time(lambda: _own(name, long_c))
    t_sf, t_of = _time(lambda: _stock(fresh_c)), _time(lambda: _own(name, fresh_c))
    gain, loss = t_sl / t_ol, t_of / t_sf
    msg = (f"{name}: row err {worst_row:.1e}, dLSE {worst_lse:.1e}; P 64K T 8K {t_sl:.2f} -> {t_ol:.2f} ms "
           f"(x{gain:.2f}), fresh 8K {t_sf:.2f} -> {t_of:.2f} ms (x{1 / loss:.2f})")
    return gain >= G6_MIN_GAIN and loss <= G6_MAX_FRESH_LOSS, msg, gain


def ensure(device):
    if _State.ok is not None:
        return _State.ok
    _State.ok = False
    if G6_FAR not in ("auto", "fa3", "fa4"):
        _State.reason = f"switch G6_FAR={G6_FAR!r}"
    elif triton is None or not torch.cuda.is_available() or torch.cuda.get_device_capability(device) != (9, 0):
        _State.reason = "not sm90 / no triton"
    else:
        t0 = time.monotonic()
        try:
            from sglang.kernels.ops.attention.flash_attention_v4 import flash_attn_with_kvcache as fa4
            _State.fa4 = fa4
            names = ["fa3", "fa4"] if G6_FAR == "auto" else [G6_FAR]
            if "fa3" in names:
                try:
                    from sglang.kernels.ops.attention.flash_attention_v3 import flash_attn_with_kvcache as fa3
                    _State.fa3 = fa3
                except Exception as e:
                    names.remove("fa3")
                    _State.reason = f"fa3 unavailable ({type(e).__name__}); "
            best, notes = None, []
            with torch.cuda.device(device):
                for name in names:
                    try:
                        res = _check(name, device)
                    except Exception as e:
                        notes.append(f"{name}: raised {type(e).__name__}: {str(e)[:120]}")
                        continue
                    notes.append(res[1])
                    if res[0] and (best is None or res[2] > best[1]):
                        best = (name, res[2])
                torch.cuda.empty_cache()
            _State.reason += "; ".join(notes) + f" ({time.monotonic() - t0:.1f} s)"
            if best is not None:
                _State.ok, _State.far = True, best[0]
        except Exception as e:
            _State.ok, _State.reason = False, f"boot check raised {type(e).__name__}: {str(e)[:160]}"
    print(f"[bv_g6] G6 long-prefix prefill split {'ON (far keys: ' + _State.far + ')' if _State.ok else 'OFF'}: "
          f"{_State.reason}", flush=True)
    return _State.ok
