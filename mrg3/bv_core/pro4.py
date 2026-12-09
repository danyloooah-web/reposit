import contextlib
import os
import threading
import time
import torch
from sglang.kernels.jit.utils import cache_once, load_jit

try:
    from bv_core import kvf
except ImportError:
    kvf = None
_CUH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pro4.cuh")
_CUDA_TYPES = {torch.float32: "float", torch.bfloat16: "__nv_bfloat16"}
PRO4_ON = True
MIN_GAIN = 1.03


@cache_once
def _module(heads, kv_heads, padded_group, rel_extent, width, dynamic, tau, decode, weight_dtype, scale_dtype):
    flags = (heads, kv_heads, padded_group, rel_extent, width, dynamic, tau, decode)
    args = ", ".join(str(v).lower() if isinstance(v, bool) else str(v) for v in flags)
    return load_jit(
        "bv_pro4",
        *(str(v) for v in flags),
        str(weight_dtype).split(".")[-1],
        str(scale_dtype).split(".")[-1],
        cuda_files=[_CUH],
        cuda_wrappers=[("run", f"bv_pro4::run<{args}, {_CUDA_TYPES[weight_dtype]}, {_CUDA_TYPES[scale_dtype]}>")],
    )


PREBUILD = ((12, 4, 3, 1024, 4, False, False, False), (12, 4, 3, 1024, 4, True, True, False))
_BUILDS = []


def _build(flags):
    try:
        _module(*flags, torch.bfloat16, torch.bfloat16)
    except Exception:
        pass


def prebuild():
    if _BUILDS or not PRO4_ON or not torch.cuda.is_available():
        return
    for flags in PREBUILD:
        t = threading.Thread(target=_build, args=(flags,), daemon=True, name="bv_pro4_build")
        _BUILDS.append(t)
        t.start()


def _joined():
    for t in _BUILDS:
        t.join()


def cuda_prologue4(
    q_in, k_in, v_in, r_in, heads, kv_heads, d_rel, padded_group, k_sconv, v_sconv,
    k_cache, v_cache, metadata, q_scale, r_scale, rel_proj, outputs, windows,
    k_dynamic, v_dynamic, positions, tau_floor, tau_alpha, thresholds, eps, track,
    shear=None, dest=None,
):
    q, k, v, rel = outputs
    decode = windows is None
    k_window, v_window = (k_cache, v_cache) if decode else windows
    track_mask, track_indices = track or (None, None)
    dynamic = k_dynamic is not None
    width = k_sconv.shape[0] if dynamic else k_sconv.shape[1]
    tokens = q_in.shape[0]
    tensors = (q_in, k_in, v_in, r_in, k_cache, v_cache, k_window, v_window)
    if not (
        heads * 8 <= 128
        and kv_heads in (1, 2, 4)
        and heads <= kv_heads * padded_group <= 16
        and heads % kv_heads == 0
        and d_rel == 16
        and width == 4
        and rel_proj.shape[1] % 128 == 0
        and all(t.dtype == torch.bfloat16 for t in (*tensors, rel_proj, *outputs))
        and k_sconv.dtype in _CUDA_TYPES
        and k_sconv.dtype == v_sconv.dtype
        and k_cache.stride(2) == 1
        and k_cache.stride() == v_cache.stride()
        and (
            decode
            or k_window.stride(3) == 1
            and k_window.stride() == v_window.stride()
            and all(stride % 2 == 0 for stride in k_window.stride()[:3])
        )
        and rel_proj.is_contiguous()
        and q_scale.dtype == r_scale.dtype
        and q_scale.dtype in _CUDA_TYPES
        and q_scale.is_contiguous()
        and r_scale.is_contiguous()
        and all(t.is_contiguous() for t in outputs)
        and q_in.stride(0) % 8 == 0
        and all(
            t.data_ptr() % 16 == 0
            for t in (q_in, r_in, q_scale, r_scale, rel_proj, *outputs)
        )
        and all(t.data_ptr() % 4 == 0 for t in (k_in, v_in, k_cache, v_cache))
        and all(t.data_ptr() % 4 == 0 for t in (k_window, v_window))
        and k_cache.stride(0) % 2 == k_cache.stride(1) % 2 == 0
        and metadata["safe_idx"].dtype == torch.int64
        and metadata["cache_mask"].dtype == torch.bool
        and (
            decode
            or metadata["cu"].dtype == torch.int64
            and metadata["si"].dtype == torch.int32
        )
        and (
            track_mask is None
            or track_mask.dtype == torch.bool
            and track_indices.dtype == torch.int64
            and track_mask.is_contiguous()
            and track_indices.is_contiguous()
        )
        and (positions is None or positions.dtype == torch.int64)
        and (
            shear is None or shear[0].dtype == torch.int32 and shear[0].is_contiguous()
        )
        and (
            not dynamic
            or (k_dynamic.dtype in (torch.float32, torch.bfloat16))
            and k_dynamic.is_contiguous()
            and v_dynamic.is_contiguous()
            and k_dynamic.dtype == v_dynamic.dtype
        )
    ):
        return False
    dyn_groups = k_dynamic.shape[0] if dynamic and k_dynamic.ndim == 3 else 0
    ptr = lambda t: 0 if t is None else t.data_ptr()
    _joined()
    _module(
        heads,
        kv_heads,
        padded_group,
        rel_proj.shape[1],
        width,
        dynamic,
        positions is not None,
        decode,
        k_sconv.dtype,
        q_scale.dtype,
    ).run(
        q_in,
        k_in.data_ptr(),
        v_in.data_ptr(),
        r_in.data_ptr(),
        q_in.stride(0),
        k_sconv.data_ptr(),
        v_sconv.data_ptr(),
        *k_sconv.stride(),
        ptr(k_dynamic),
        ptr(v_dynamic),
        dyn_groups,
        k_cache.data_ptr(),
        v_cache.data_ptr(),
        *k_cache.stride()[:2],
        metadata["safe_idx"].data_ptr(),
        metadata["cache_mask"].data_ptr(),
        ptr(track_mask),
        ptr(track_indices),
        0 if decode else metadata["cu"].data_ptr(),
        0 if decode else metadata["si"].data_ptr(),
        ptr(positions),
        q_scale.data_ptr(),
        r_scale.data_ptr(),
        rel_proj.data_ptr(),
        q.data_ptr(),
        k.data_ptr(),
        v.data_ptr(),
        rel.data_ptr(),
        0 if decode else k_window.data_ptr(),
        0 if decode else v_window.data_ptr(),
        *((0, 0, 0) if decode else k_window.stride()[:3]),
        tokens,
        *thresholds,
        *eps,
        1.0 / (tau_floor or 1),
        tau_alpha or 0.0,
        *((0, -1, 0.0) if shear is None else (shear[0].data_ptr(), *shear[1:])),
        *((0, 0, 0, 0) if dest is None else (dest[0].data_ptr(), dest[1].data_ptr(), dest[2].data_ptr(), int(dest[3]))),
    )
    return True


class _S:
    stock = None
    verdict = {}
    said = []


def _say(msg):
    _S.said.append(msg)
    print(f"[bv_pro4] {msg}", flush=True)


def _stock_triton(q_in, k_in, v_in, r_in, heads, kv_heads, d_rel, padded_group, k_sconv, v_sconv, k_cache, v_cache,
                  metadata, q_scale, r_scale, rel_proj, outputs, windows, k_dynamic, v_dynamic, positions, tau_floor,
                  tau_alpha, thresholds, eps, track):
    from sglang.kernels.ops.attention import inkling2_attn_prologue as m
    saved = m._cuda_prologue
    m._cuda_prologue = _S.stock
    try:
        return m.attention_prologue(
            q_in, k_in, v_in, r_in, heads, kv_heads, d_rel, padded_group, k_sconv, v_sconv, k_cache, v_cache,
            metadata, q_scale, r_scale, rel_proj, metadata["si"], False, thresholds[0], thresholds[1], eps[0], eps[1],
            k_dynamic=k_dynamic, v_dynamic=v_dynamic, positions=positions, tau_floor=tau_floor, tau_alpha=tau_alpha,
            track_mask=None if track is None else track[0], track_indices=None if track is None else track[1],
            verify_windows=windows, shear=None)
    finally:
        m._cuda_prologue = saved


def _graph_us(fn, device, reps=16):
    with torch.cuda.device(device):
        from bv_core import gbench as _gb  # r4st: the device's one check stream
        stream = _gb.stream(device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            fn()
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin(capture_error_mode="thread_local")
            try:
                for _ in range(reps):
                    fn()
            finally:
                graph.capture_end()
            graph.replay()
            times = []
            for _ in range(5):
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(stream)
                graph.replay()
                b.record(stream)
                b.synchronize()
                times.append(a.elapsed_time(b) * 1000.0 / reps)
        torch.cuda.current_stream(device).wait_stream(stream)
        del graph
    return sorted(times)[2]


def _bits(t):
    return t.view(torch.int16) if t.element_size() == 2 else t.view(torch.int32)


def _gate(args):
    outputs, windows = args[16], args[17]
    ref = None
    try:
        ref = _stock_triton(*args[:16], outputs, windows, *args[18:26])
        snap = [w.clone() for w in windows]
        if not cuda_prologue4(*args):
            for dst, src in zip(outputs, ref):
                dst.copy_(src)
            _say(f"PRO4 tokens {args[0].shape[0]}: stock (cuda_prologue4 declined these tensors)")
            return False
        same = (all(torch.equal(_bits(a), _bits(b)) for a, b in zip(outputs, ref))
                and all(torch.equal(_bits(a), _bits(b)) for a, b in zip(windows, snap)))
        if not same:
            for dst, src in zip(outputs, ref):
                dst.copy_(src)
            for dst, src in zip(windows, snap):
                dst.copy_(src)
            _say(f"PRO4 OFF at tokens {args[0].shape[0]}: differs from stock's Triton prologue (stock serves)")
            return False
        device = args[0].device
        base = _graph_us(lambda: _stock_triton(*args[:16], outputs, windows, *args[18:26]), device)
        impl = _graph_us(lambda: cuda_prologue4(*args), device)
        take = base >= MIN_GAIN * impl
        _say(f"PRO4 tokens {args[0].shape[0]}: stock {base:.1f} us, own {impl:.1f} us -> "
             f"{'own x%.2f' % (base / impl) if take else 'stock'} (bit-equal: q / k / v / rel + conv windows)")
        return take
    except Exception as e:
        try:
            if ref is not None:
                for dst, src in zip(outputs, ref):
                    dst.copy_(src)
            else:
                filled = _stock_triton(*args[:16], outputs, windows, *args[18:26])
                for dst, src in zip(outputs, filled):
                    dst.copy_(src)
        except Exception:
            pass
        _say(f"PRO4 OFF at tokens {args[0].shape[0]}: {type(e).__name__}: {str(e)[:160]}")
        return False


def _key(tokens, k_dynamic, positions, tau_floor):
    dyn = None if k_dynamic is None else (k_dynamic.dim(), k_dynamic.shape[0] if k_dynamic.dim() == 3 else 0,
                                          k_dynamic.dtype)
    return tokens, dyn, positions is not None, tau_floor is not None


def _dispatch(q_in, k_in, v_in, r_in, heads, kv_heads, d_rel, padded_group, k_sconv, v_sconv, k_cache, v_cache,
              metadata, q_scale, r_scale, rel_proj, outputs, windows, k_dynamic, v_dynamic, positions, tau_floor,
              tau_alpha, thresholds, eps, track, shear=None):
    args = (q_in, k_in, v_in, r_in, heads, kv_heads, d_rel, padded_group, k_sconv, v_sconv, k_cache, v_cache,
            metadata, q_scale, r_scale, rel_proj, outputs, windows, k_dynamic, v_dynamic, positions, tau_floor,
            tau_alpha, thresholds, eps, track)
    if not PRO4_ON or windows is None or shear is not None or kv_heads != 4 or not q_in.shape[0]:
        return _S.stock(*args, shear)
    key = _key(q_in.shape[0], k_dynamic, positions, tau_floor)
    verdict = _S.verdict.get(key)
    if verdict is None:
        if torch.cuda.is_current_stream_capturing():
            return _S.stock(*args, shear)
        _S.verdict[key] = _gate(args)
        return True
    if verdict:
        if kvf is not None and kvf.take(args, key):
            return True
        return cuda_prologue4(*args)
    return _S.stock(*args, shear)


@contextlib.contextmanager
def routed():
    from sglang.kernels.ops.attention import inkling2_attn_prologue as m
    if m._cuda_prologue is _dispatch:
        yield
        return
    if _S.stock is None:
        _S.stock = m._cuda_prologue
    if m._cuda_prologue is not _S.stock:
        raise RuntimeError("inkling2_attn_prologue._cuda_prologue is not stock's at entry")
    m._cuda_prologue = _dispatch
    try:
        yield
    finally:
        m._cuda_prologue = _S.stock
