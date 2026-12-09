import time
import torch
import triton

WS1_ON = True
MIN_GAIN = 1.03
GATE_TOL = 8e-3
BATCHES = tuple(range(1, 17)) + (24, 32)
TILES = (64, 128)
STAGES = 3
SEED = 20261127


class _S:
    table = {}
    said = []


def _say(msg):
    _S.said.append(msg)
    print(f"[bv_ws1] {msg}", flush=True)


def pick(batch, heads_k, heads_q, qlen, window):
    return _S.table.get((batch, heads_k, heads_q, qlen, window))


def launch(q, k_cache, v_cache, page_table, seqused_k, rel_bias, softmax_scale, window, block_n, splits, stages):
    from sglang.kernels.ops.attention.inkling2_decode_attention_sm90 import _decode_partials
    tokens, heads_q, head_dim = q.shape
    batch = seqused_k.shape[0]
    qlen = tokens // max(batch, 1)
    _, page_size, heads_k, _ = k_cache.shape
    group = heads_q // heads_k
    o = torch.empty((splits, tokens, 1, heads_q, head_dim), dtype=torch.float32, device=q.device)
    m = torch.empty((splits, tokens, 1, heads_q), dtype=torch.float32, device=q.device)
    l = torch.empty_like(m)
    _decode_partials[(batch * heads_k, splits)](
        q, k_cache, v_cache, page_table, seqused_k, rel_bias, o, m, l, softmax_scale, batch,
        q.stride(0), q.stride(1), k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), page_table.stride(0),
        rel_bias.stride(0), rel_bias.stride(1), heads_k, qlen, group, max(16, triton.next_power_of_2(qlen * group)),
        head_dim, page_size, rel_bias.shape[-1], window, block_n, num_warps=4, num_stages=stages, launch_pdl=True)
    return o, m, l


def _merge(o, m, l):
    m64, l64, o64 = m.double(), l.double(), o.double()
    mx = m64.max(0).values
    mx = torch.where(torch.isinf(mx), torch.zeros_like(mx), mx)
    w = torch.exp(m64 - mx)
    w = torch.where(torch.isnan(w), torch.zeros_like(w), w)
    num = (o64 * w[..., None]).sum(0)
    den = (l64 * w).sum(0)
    return (num / den.clamp_min(1e-300)[..., None]).squeeze(1)


def _cands(batch, heads_k, sms, max_splits, span=1032):
    out = set()
    for bn in TILES:
        for tiles in {triton.cdiv(span, bn), triton.cdiv(span + bn - 1, bn)}:
            for makespan in range(1, tiles + 1):
                s = triton.cdiv(tiles, makespan)
                if s <= max_splits and batch * heads_k * s <= 4 * sms:
                    out.add((bn, s))
    return sorted(out)


def _like(t, size, gen, scale=1.0):
    out = torch.empty_strided(size, t.stride(), dtype=t.dtype, device=t.device)
    flat = out.as_strided((out.untyped_storage().nbytes() // out.element_size(),), (1,))
    flat.copy_((torch.randn(flat.shape, generator=gen, device=t.device) * scale).to(t.dtype))
    return out


def _inputs(batch, like, qlen, gen):
    q0, k0, b0, pt0 = like
    device = q0.device
    _, page, heads_k, d = k0.shape
    heads_q, extent = q0.shape[1], b0.shape[-1]
    seq = 1032 + (torch.arange(batch, device=device, dtype=torch.int32) * 37) % 512
    seq = seq + torch.randint(0, 2, (batch,), generator=gen, device=device).to(torch.int32) * 128
    max_pages = int(triton.cdiv(int(seq.max()), page))
    if max_pages > pt0.stride(0):
        raise ValueError(f"page table row stride {pt0.stride(0)} < {max_pages} pages a synthetic window")
    pages = batch * max_pages
    page_table = torch.zeros(batch * pt0.stride(0), dtype=pt0.dtype, device=device).view(batch, pt0.stride(0))
    page_table[:, :max_pages] = torch.randperm(pages, generator=gen, device=device).to(pt0.dtype).view(batch, max_pages)
    k = _like(k0, (pages, page, heads_k, d), gen, 0.5)
    v = _like(k0, (pages, page, heads_k, d), gen, 1.0)
    q = _like(q0, (batch * qlen, heads_q, d), gen, 0.5)
    bias = _like(b0, (batch * qlen, heads_q, extent), gen, 0.3)
    return q, k, v, page_table, seq, bias


class _Done:
    flag = False


def prepare_from_call(q, k_cache, rel_bias, page_table, window, qlen, softmax_scale):
    from bv_base import window_attn
    if _Done.flag:
        return
    _Done.flag = True
    _S.table = {}
    if not WS1_ON:
        _say("WS1 OFF: switch WS1_ON off")
        return
    try:
        capturing = torch.cuda.is_current_stream_capturing()
    except Exception:
        capturing = True
    if capturing:
        _say("WS1 OFF: first call under CUDA-graph capture")
        return
    t0 = time.monotonic()
    try:
        from sglang.kernels.ops.attention.inkling2_decode_attention_sm90 import MAX_SPLITS
        device = q.device
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        heads_k, heads_q = k_cache.shape[2], q.shape[1]
        gen = torch.Generator(device=device).manual_seed(SEED)
        scale = float(softmax_scale)
        table, lines = {}, []
        for batch in BATCHES:
            args = _inputs(batch, (q, k_cache, rel_bias, page_table), qlen, gen)
            base_nodes = lambda: window_attn.window_partials(*args, scale, window)
            ref = _merge(*base_nodes())
            tol = GATE_TOL * float(ref.abs().max())
            times = {}
            for bn, s in _cands(batch, heads_k, sms, MAX_SPLITS):
                err = float((_merge(*launch(*args, scale, window, bn, s, STAGES)) - ref).abs().max())
                if not err <= tol:
                    raise ValueError(f"batch {batch} ({bn}, {s}) differs: {err:.3e} > {tol:.3e}")
                times[(bn, s)] = _graph_us(lambda bn=bn, s=s: launch(*args, scale, window, bn, s, STAGES), device)
            base = _graph_us(base_nodes, device)
            best = min(times, key=times.get)
            take = base >= MIN_GAIN * times[best]
            if take:
                table[(batch, heads_k, heads_q, qlen, window)] = (*best, STAGES)
            lines.append(f"batch {batch}: base {base:.1f} us, best (tile, splits) {best} {times[best]:.1f} us"
                         + (f" -> x{base / times[best]:.2f}" if take else " -> base"))
            del args
        _S.table = table
        for line in lines:
            _say("WS1 " + line)
        _say(f"WS1 {'ON at ' + str(len(table)) + ' batch sizes' if table else 'OFF (none faster)'}, "
             f"{time.monotonic() - t0:.1f} s")
    except Exception as e:
        _S.table = {}
        _say(f"WS1 OFF: {type(e).__name__}: {str(e)[:200]}")
    finally:
        torch.cuda.empty_cache()


def _graph_us(fn, device, reps=32):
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
