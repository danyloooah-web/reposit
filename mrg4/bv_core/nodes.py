import copy
import functools
import torch
from torch import nn
from bv_core import g6
from bv_core import gattn_kernels as gk
from bv_core import lattn

try:
    from bv_core import kv8
except ImportError:
    kv8 = None
try:
    from bv_core import v2c
except ImportError:
    v2c = None
TUNED_CFG = dict(block_n=128, num_warps=4, num_stages=2, ctas_per_sm=16, min_chunk=4, g8_t=0.0)
TUNED_CFG_SMALL = ((11, dict(ctas_per_sm=8, min_chunk=16)),)
SELF_TEST_TOL = 1e-2
G5_BF16_PARTIALS = False
OWN_PDL = True
G7_EXTEND_SPLITS = ((1, 767, 8), (768, 1535, 4), (1536, 3583, 2))


class _State:
    ok = None
    sms = None
    served = 0
    declined = 0
    reason = ""
    g5 = False
    g8 = False
    pdl = False
    g7 = 0


G8_T = 0.0
G8_AB_T = 18.0


def _ab():
    from bv_core import levlog
    return levlog.AB_ON


def _armed(c):
    from bv_core import levlog
    arm = levlog.arm("G8")
    on = arm is True or (arm is None and _State.g8)
    levlog.count("G8", on)
    c["g8_t"] = (G8_T or G8_AB_T) if on else 0.0
    return c


def _cfg(batch=None):
    c = dict(gk.DEFAULT_CFG)
    c.update(TUNED_CFG)
    c["bf16_partials"] = bool(_State.g5)
    c["pdl"] = bool(_State.pdl)
    if batch is not None:
        for max_batch, over in TUNED_CFG_SMALL:
            if batch <= max_batch:
                c.update(over)
                break
    return c


def _row_rel_err(a, b, d):
    a = a.float().view(a.shape[0], -1, d)
    b = b.float().view(b.shape[0], -1, d)
    num = (a - b).norm(dim=-1)
    den = b.norm(dim=-1).clamp_min(1e-6)
    return (num / den).max().item()


def _self_test(device):
    from sglang.kernels.ops.attention.inkling2_attn import combine_gate_sink
    from sglang.kernels.ops.attention.inkling2_decode_attention_sm90 import decode_partials
    g = torch.Generator(device="cpu").manual_seed(1234)
    worst = 0.0
    for seqlens in ((4100, 77, 1031), (20000,), (9, 600, 12345, 3000, 8, 130),
                    (9, 600, 12345, 3000, 8, 130, 4100, 77, 1031, 20000, 512, 129, 7)):
        qlen, heads_k, group, d, page, extent = 8, 4, 3, 128, 128, 1024
        batch = len(seqlens)
        heads_q = heads_k * group
        tokens = batch * qlen
        max_pages = max(-(-s // page) for s in seqlens)
        num_pages = batch * max_pages + 2
        page_table = torch.randperm(num_pages, generator=g)[: batch * max_pages].view(batch, max_pages)
        page_table = page_table.to(torch.int32).to(device)
        kc = (torch.randn(num_pages, page, heads_k, d, generator=g) * 0.5).to(torch.bfloat16).to(device)
        vc = torch.randn(num_pages, page, heads_k, d, generator=g).to(torch.bfloat16).to(device)
        q = (torch.randn(tokens, heads_q, d, generator=g) * 0.5).to(torch.bfloat16).to(device)
        rb = (torch.randn(tokens, heads_q, extent, generator=g) * 0.7).to(torch.bfloat16).to(device)
        proj = torch.randn(tokens, heads_q * d + heads_q + 8, generator=g).to(torch.bfloat16).to(device)
        gate, sinks = proj[:, : heads_q * d], proj[:, heads_q * d: heads_q * d + heads_q]
        seq = torch.tensor(seqlens, dtype=torch.int32, device=device)
        scale = d ** -0.5
        stock = combine_gate_sink(*decode_partials(q, kc, vc, page_table, seq, rb, scale), gate=gate, sinks=sinks)
        impl = gk.balanced_rel_bias_attention(q, kc, vc, page_table, seq, rb, scale, gate, sinks,
                                              sms=_State.sms, cfg=_cfg(batch))
        torch.cuda.synchronize(device)
        if not torch.isfinite(impl.float()).all():
            return False, "non-finite output"
        worst = max(worst, _row_rel_err(impl, stock, d))
    return worst <= SELF_TEST_TOL, f"max row rel err {worst:.3e} vs stock"


def _g8_check(device, t):
    heads_k, group, qlen, d, page, extent = 4, 3, 8, 128, 128, 1024
    g = torch.Generator(device="cpu").manual_seed(57)
    worst = 0.0
    for peaked in (False, True):
        for seqlens in ((20000,), (4100, 9000, 1031, 600, 30000, 2500, 12345, 7)):
            batch, heads_q = len(seqlens), heads_k * group
            tokens = batch * qlen
            pages = [-(-s // page) for s in seqlens]
            pt = torch.zeros((batch, max(pages)), dtype=torch.int32)
            at = 0
            for b, n in enumerate(pages):
                pt[b, :n] = torch.arange(at, at + n, dtype=torch.int32)
                at += n
            kc = (torch.randn(at, page, heads_k, d, generator=g) * 0.5).to(torch.bfloat16)
            vc = torch.randn(at, page, heads_k, d, generator=g).to(torch.bfloat16)
            q = (torch.randn(tokens, heads_q, d, generator=g) * 0.5).to(torch.bfloat16)
            if peaked:
                u = torch.ones(d) / d ** 0.5
                q = (u * 30 + torch.randn(tokens, heads_q, d, generator=g) * 0.2).to(torch.bfloat16)
                far = (u * -10 + torch.randn(at, page, heads_k, d, generator=g) * 0.2).to(torch.bfloat16)
                near = (u * 20 + torch.randn(at, page, heads_k, d, generator=g) * 0.2).to(torch.bfloat16)
                for b, s in enumerate(seqlens):
                    pos = torch.arange(pages[b] * page).view(pages[b], page)
                    sel = (pos >= s - 512)[:, :, None, None]
                    kc[pt[b, : pages[b]].long()] = torch.where(sel, near[: pages[b]], far[: pages[b]])
            rb = (torch.randn(tokens, heads_q, extent, generator=g) * 0.3).to(torch.bfloat16)
            proj = torch.randn(tokens, heads_q * d + heads_q + 8, generator=g).to(torch.bfloat16)
            kc, vc, q, rb, proj, pt = (x.to(device) for x in (kc, vc, q, rb, proj, pt))
            gate, sinks = proj[:, : heads_q * d], proj[:, heads_q * d: heads_q * d + heads_q]
            seq = torch.tensor(seqlens, dtype=torch.int32, device=device)
            run = lambda v, x: gk.balanced_rel_bias_attention(q, kc, v, pt, seq, rb, d ** -0.5, gate, sinks, sms=_State.sms, cfg=dict(_cfg(batch), g8_t=x))
            want = run(vc, 0.0)
            v = vc
            if peaked:
                v = vc.clone()
                for b, s in enumerate(seqlens):
                    for p in range(pages[b]):
                        if (p + 1) * page <= s - 512 - 128 - extent:
                            v[int(pt[b, p])] = float("nan")
            got = run(v, t)
            torch.cuda.synchronize(device)
            if not bool(torch.isfinite(got.float()).all()):
                return False, f"non-finite output (peaked {peaked})"
            worst = max(worst, _row_rel_err(got, want, d))
    return worst <= 4e-3, f"max row rel err {worst:.1e} vs the unskipped kernel (random and peaked data)"


def _pdl_supported():
    if not OWN_PDL:
        return False
    try:
        from sglang.kernels.jit.utils import is_arch_support_pdl
        return bool(is_arch_support_pdl())
    except Exception:
        return False


def _ensure_route(device):
    if _State.ok is None:
        try:
            if torch.cuda.get_device_capability(device) != (9, 0):
                _State.ok, _State.reason = False, "not sm90"
            else:
                _State.sms = torch.cuda.get_device_properties(device).multi_processor_count
                _State.g5 = G5_BF16_PARTIALS
                _State.pdl = _pdl_supported()
                try:
                    _State.ok, _State.reason = _self_test(device)
                except Exception as e:
                    if not _State.pdl:
                        raise
                    _State.ok, _State.reason = False, f"PDL self-test raised {type(e).__name__}: {str(e)[:120]}"
                if not _State.ok and _State.pdl:
                    _State.pdl = False
                    _State.ok, _State.reason = _self_test(device)
                    _State.reason += " (P1 PDL off: the PDL self-test failed)"
                g5_why = _State.reason if G5_BF16_PARTIALS else "switch G5_BF16_PARTIALS off"
                if not _State.ok and _State.g5:
                    _State.g5 = False
                    _State.ok, _State.reason = _self_test(device)
                    g5_why = f"G1 self-test with G5 missed the bar ({g5_why}); G1 retried without it"
        except Exception as e:
            _State.ok, _State.g5, _State.reason = False, False, f"self-test raised {type(e).__name__}: {e}"
            g5_why = "G1 off"
        _State.g8, g8_why = False, "off"
        if _State.ok and (G8_T > 0 or _ab()):
            try:
                g8_ok, g8_why = _g8_check(device, G8_T or G8_AB_T)
            except Exception as e:
                g8_ok, g8_why = False, f"{type(e).__name__}: {str(e)[:160]}"
            _State.g8 = bool(g8_ok) and G8_T > 0
            from bv_core import levlog
            levlog.line("G8", "verdict", ok=_State.g8, bits=bool(g8_ok), why=f"T {G8_T or G8_AB_T}: {g8_why}")
        print(f"[bv_gattn] G8 V-tile skip {'ON' if _State.g8 else 'OFF'}: {g8_why}", flush=True)
        print(f"[bv_gattn] G1 route {'ON' if _State.ok else 'OFF'}: {_State.reason}", flush=True)
        print(f"[bv_gattn] G5 bf16 partials {'ON' if _State.ok and _State.g5 else 'OFF'}: {g5_why}", flush=True)
        print(f"[bv_gattn] P1 G1 PDL launches {'ON' if _State.ok and _State.pdl else 'OFF'}", flush=True)
        print(f"[bv_gattn] G2 small-batch config {'ON' if _State.ok and TUNED_CFG_SMALL else 'OFF'}: "
              f"{TUNED_CFG_SMALL}", flush=True)
    return _State.ok


class _Prepared:
    def __init__(self, module):
        self.module = module


def prepare_gattn(module):
    if type(module).__name__ != "Inkling2Attention":
        raise TypeError(f"bv_gattn serves Inkling2Attention, got {type(module).__name__}")
    if module.is_local:
        raise TypeError("bv_gattn serves the full-attention layers only")
    _ensure_route(next(module.parameters()).device)
    return _Prepared(module)


def _full_backend(backend):
    return getattr(backend, "full_attn_backend", backend)


def _backend_supported(fa, layer, forward_batch):
    meta = getattr(fa, "forward_metadata", None)
    if meta is None or not hasattr(fa, "kv_layers") or not hasattr(fa, "get_paged_mha_kv_cache"):
        return False
    if getattr(fa, "use_mla", False) or getattr(fa, "fa_skip_kv_cache", False):
        return False
    if getattr(fa, "kv_cache_dtype_str", None) != "auto" or getattr(fa, "kv_cache_is_mxfp8", False):
        return False
    if getattr(fa, "topk", 1) > 1 or getattr(fa, "local_attn_builder", None) is not None:
        return False
    if getattr(meta, "image_token_ranges", None) is not None:
        return False
    if getattr(forward_batch, "dcp_kv_mask", None) is not None:
        return False
    sw = getattr(layer, "sliding_window_size", -1)
    if sw is not None and sw > -1:
        return False
    if getattr(layer, "window_anchor_at_start", False) or getattr(layer, "is_cross_attention", False):
        return False
    return getattr(meta, "page_table", None) is not None and getattr(meta, "cache_seqlens_int32", None) is not None


class _BalancedAttn:
    _COMPACT_KEYS = frozenset(("rel_bias", "rel_bias_compact_decode", "rel_bias_decode_epilogue"))

    def __init__(self, attn, stock=None):
        self.attn = attn
        self.stock = attn if stock is None else stock
        self._g7_copies = {}

    def __call__(self, q, k, v, forward_batch, **kwargs):
        layer = self.attn
        if g6.active() and self._g6_candidate(forward_batch, kwargs):
            out = self._g6_extend(q, k, v, forward_batch, kwargs["rel_bias"])
            if out is not None:
                return out
        if not _State.ok:
            return self.stock(q, k, v, forward_batch, **kwargs)
        mode = forward_batch.forward_mode
        if (G7_EXTEND_SPLITS and mode.is_extend() and not mode.is_target_verify()
                and not getattr(mode, "is_draft_extend", lambda: False)() and not kwargs.get("rel_bias_compact_decode")):
            splits = next((sp for lo, hi, sp in G7_EXTEND_SPLITS if lo <= q.shape[0] <= hi), None)
            if splits:
                return self._stock_at_splits(q, k, v, forward_batch, splits, kwargs)
        epilogue = kwargs.get("rel_bias_decode_epilogue")
        if not (kwargs.get("rel_bias_compact_decode") and set(kwargs) == self._COMPACT_KEYS
                and forward_batch.forward_mode.is_target_verify() and k is not None
                and isinstance(epilogue, functools.partial) and getattr(epilogue.func, "__name__", "") ==
                "combine_gate_sink" and set(epilogue.keywords) == {"gate", "sinks"} and not epilogue.args):
            _State.declined += 1
            return self.stock(q, k, v, forward_batch, **kwargs)
        try:
            from sglang.srt.mem_cache.memory_pool import KVWriteLoc, window_write_locs
            from sglang.srt.model_executor.forward_context import get_attn_backend
            fa = _full_backend(get_attn_backend())
            supported = _backend_supported(fa, layer, forward_batch)
            if supported:
                store = fa.kv_layers.layer(layer.layer_id).store
                loc = KVWriteLoc.for_layer(
                    forward_batch,
                    layer,
                    window_locs=window_write_locs(fa.runner_ids, fa.forward_metadata.swa_out_cache_loc),
                )
                key_cache, value_cache = fa.get_paged_mha_kv_cache(layer)
        except (ImportError, AttributeError, TypeError) as e:
            _State.ok, _State.reason = False, f"backend API: {type(e).__name__}: {e}"
            print(f"[bv_gattn] G1 route OFF: {_State.reason}", flush=True)
            supported = False
        if not supported:
            _State.declined += 1
            return self.stock(q, k, v, forward_batch, **kwargs)
        k = k.view(-1, layer.tp_k_head_num, layer.qk_head_dim)
        v = v.view(-1, layer.tp_v_head_num, layer.v_head_dim)
        store(layer, loc, k, v, layer.k_scale, layer.v_scale)
        meta = fa.forward_metadata
        if kv8 is not None and kv8.active():
            out = kv8.attention(q.view(-1, layer.tp_q_head_num, layer.head_dim), key_cache, value_cache, meta.page_table, meta.cache_seqlens_int32, kwargs["rel_bias"], layer.scaling, epilogue)
            if out is not None:
                return out
        if v2c is not None:
            out = v2c.serve(q.view(-1, layer.tp_q_head_num, layer.head_dim), key_cache, value_cache, meta.page_table, meta.cache_seqlens_int32, kwargs["rel_bias"], layer.scaling, epilogue,
                            lambda x, gate, sinks: gk.balanced_rel_bias_attention(*x, gate, sinks, sms=_State.sms, cfg=_cfg(x[4].shape[0])), torch.cuda.is_current_stream_capturing)
            if out is not None:
                return out
        _State.served += 1
        return gk.balanced_rel_bias_attention(
            q.view(-1, layer.tp_q_head_num, layer.head_dim),
            key_cache,
            value_cache,
            meta.page_table,
            meta.cache_seqlens_int32,
            kwargs["rel_bias"],
            layer.scaling,
            epilogue.keywords["gate"],
            epilogue.keywords["sinks"],
            sms=_State.sms,
            cfg=_armed(_cfg(meta.cache_seqlens_int32.shape[0])),
        )

    @staticmethod
    def _g6_candidate(forward_batch, kwargs):
        mode = forward_batch.forward_mode
        return (mode.is_extend() and not mode.is_target_verify()
                and not getattr(mode, "is_draft_extend", lambda: False)()
                and set(kwargs) == {"return_lse", "rel_bias"} and kwargs["return_lse"] is True)

    def _g6_extend(self, q, k, v, forward_batch, rel_bias):
        layer = self.attn
        try:
            from sglang.srt.mem_cache.memory_pool import KVWriteLoc, window_write_locs
            from sglang.srt.model_executor.forward_context import get_attn_backend
            fa = _full_backend(get_attn_backend())
            if not (_backend_supported(fa, layer, forward_batch) and g6.layer_ok(fa, layer, q, rel_bias, forward_batch)):
                g6._State.declined += 1
                return None
            meta = fa.forward_metadata
            key_cache, value_cache = fa.get_paged_mha_kv_cache(layer)
            store = loc = None
            if k is not None:
                store = fa.kv_layers.layer(layer.layer_id).store
                loc = KVWriteLoc.for_layer(
                    forward_batch,
                    layer,
                    window_locs=window_write_locs(fa.runner_ids, meta.swa_out_cache_loc),
                )
        except (ImportError, AttributeError, TypeError) as e:
            g6._State.ok, g6._State.reason = False, f"backend API: {type(e).__name__}: {e}"
            print(f"[bv_g6] G6 OFF: {g6._State.reason}", flush=True)
            return None
        if store is not None:
            store(layer, loc, k.view(-1, layer.tp_k_head_num, layer.qk_head_dim),
                  v.view(-1, layer.tp_v_head_num, layer.v_head_dim), layer.k_scale, layer.v_scale)
        heads, d = layer.tp_q_head_num, layer.head_dim
        qv = q.contiguous().view(-1, heads, d)
        buf = getattr(forward_batch, "_attn_output", None)
        if buf is not None:
            out = buf.view(-1, heads, layer.v_head_dim)
        else:
            out = torch.empty((qv.shape[0], heads, layer.v_head_dim), dtype=torch.float32, device=q.device)
        o, lse = g6.split_attention(g6._State.far, functools.partial(fa.flash_attn_with_kvcache, ver=4), qv,
                                    key_cache, value_cache, meta.page_table, meta.cache_seqlens_int32,
                                    meta.cu_seqlens_q, meta.max_seq_len_q, layer.scaling, rel_bias, out,
                                    bool(getattr(layer, "strided_lse", False)), fa.page_size)
        g6._State.served += 1
        return o.view(-1, heads * layer.v_head_dim), lse

    def _stock_at_splits(self, q, k, v, forward_batch, splits, kwargs):
        c = self._g7_copies.get(splits)
        if c is None:
            c = copy.copy(self.attn)
            c.num_splits = splits
            self._g7_copies[splits] = c
        _State.g7 += 1
        return type(self.attn).forward(c, q, k, v, forward_batch, **kwargs)


def forward_gattn(prepared, hidden_states, positions, forward_batch, *, pass_idx=0):
    module = prepared.module
    if not (_State.ok and forward_batch.forward_mode.is_target_verify()):
        return module.forward(hidden_states, positions, forward_batch, pass_idx=pass_idx)
    index = module.pass_attn_index[pass_idx]
    attn = module.attn[index] if isinstance(module.attn, nn.ModuleList) else module.attn
    attn_padded = None if module.attn_padded is None else module.attn_padded[index]
    conv_layer_id = module.conv_layer_ids[pass_idx]
    with (
        module.k_sconv.state_layer_override(conv_layer_id),
        module.v_sconv.state_layer_override(conv_layer_id),
    ):
        return module._forward(
            hidden_states,
            positions,
            forward_batch,
            attn=_BalancedAttn(attn),
            attn_padded=attn_padded,
        )


def prepare_radix(module):
    if type(module).__name__ != "RadixAttention":
        raise TypeError(f"bv_gattn (radix) serves RadixAttention, got {type(module).__name__}")
    sw = getattr(module, "sliding_window_size", -1)
    if sw is not None and sw > -1:
        raise TypeError("bv_gattn (radix) serves the full-attention visits only")
    device = torch.device("cuda", torch.cuda.current_device())
    _ensure_route(device)
    g6.ensure(device)
    return _BalancedAttn(module, stock=module.forward)


def forward_radix(prepared, q, k, v, forward_batch, *args, **kwargs):
    if args or not (_State.ok or g6.active()):
        return prepared.attn.forward(q, k, v, forward_batch, *args, **kwargs)
    return prepared(q, k, v, forward_batch, **kwargs)


def prepare_lradix(module):
    if type(module).__name__ != "RadixAttention":
        raise TypeError(f"bv_lattn (radix) serves RadixAttention, got {type(module).__name__}")
    sw = getattr(module, "sliding_window_size", -1)
    if sw is None or sw < 0:
        raise TypeError("bv_lattn (radix) serves the sliding-window visits only")
    lattn.ensure(torch.device("cuda", torch.cuda.current_device()), pdl=_pdl_supported())
    return lattn.LocalAttn(module, stock=module.forward)


def forward_lradix(prepared, q, k, v, forward_batch, *args, **kwargs):
    if args or not lattn._State.ok:
        return prepared.attn.forward(q, k, v, forward_batch, *args, **kwargs)
    return prepared(q, k, v, forward_batch, **kwargs)
