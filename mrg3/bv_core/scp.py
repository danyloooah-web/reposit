import contextlib
import torch

SCP_ON = True
MIN_GAIN = 1.03
GATE_TOL = 8e-3
ROWS_MAX = 2048
SEED = 20261128


class _S:
    stock = None
    verdict = {}
    streams = {}
    said = []


def _say(msg):
    _S.said.append(msg)
    print(f"[bv_scp] {msg}", flush=True)


def _capturing():
    try:
        return torch.cuda.is_current_stream_capturing()
    except Exception:
        return False


def _on_sm90(x):
    return x.is_cuda and torch.cuda.get_device_capability(x.device)[0] == 9


def _own(x, w):
    return (x.dim() == 2 and w.dim() == 2 and w.shape == (16, 2304) and x.shape[1] == 2304
            and x.dtype == w.dtype == torch.bfloat16 and x.stride(-1) == 1 and w.stride(-1) == 1
            and 0 < x.shape[0] <= ROWS_MAX and _on_sm90(x))


def _graph_us(fn, device, reps=16):
    with torch.cuda.device(device):
        stream = _S.streams.get(device.index)
        if stream is None:
            from bv_core import gbench as _gb  # r4st: the device's one check stream
            stream = _S.streams[device.index] = _gb.stream(device)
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


def _gate(x, w):
    from sglang.kernels.ops.gemm import inkling2_linear as lin
    rows = x.shape[0]
    try:
        gen = torch.Generator(device=x.device).manual_seed(SEED)
        xa = torch.randn(x.shape, generator=gen, device=x.device).to(torch.bfloat16)
        xb = torch.randn(x.shape, generator=gen, device=x.device).to(torch.bfloat16)
        ref_a, ref_b = lin.linear(xa, w), lin.linear(xb, w)
        parts = lin.linear_k_group_partials_pair(xa, w, xb, w)
        if parts.dim() != 4 or parts.shape[:1] != (2,) or parts.shape[2:] != (rows, w.shape[0]):
            raise ValueError(f"paired partials shaped {tuple(parts.shape)}")
        sums = [parts[i, 0].clone() for i in range(2)]
        for g in range(1, parts.shape[1]):
            for i in range(2):
                sums[i] = sums[i] + parts[i, g]
        err = max(float((sums[0] - ref_a.float()).abs().max()), float((sums[1] - ref_b.float()).abs().max()))
        tol = GATE_TOL * max(float(ref_a.float().abs().max()), float(ref_b.float().abs().max()), 1e-6)
        if not err <= tol:
            _say(f"SCP OFF at {rows} rows: paired sums differ from cuBLAS by {err:.3e} > {tol:.3e}")
            return False
        base = _graph_us(lambda: (lin.linear(xa, w), lin.linear(xb, w)), x.device)
        impl = _graph_us(lambda: lin.linear_k_group_partials_pair(xa, w, xb, w), x.device)
        take = base >= MIN_GAIN * impl
        _say(f"SCP {rows} rows: 2 x cuBLAS {base:.2f} us, paired {impl:.2f} us -> "
             f"{'paired x%.2f' % (base / impl) if take else 'cuBLAS'} (max |d| {err:.2e})")
        return take
    except Exception as e:
        _say(f"SCP OFF at {rows} rows: {type(e).__name__}: {str(e)[:160]}")
        return False


def _uses_k_groups(x, weight):
    if not SCP_ON or not _own(x, weight):
        return _S.stock(x, weight)
    key = (x.shape[0], weight.shape[0], weight.shape[1], x.device.index)
    verdict = _S.verdict.get(key)
    if verdict is None:
        if _capturing():
            return _S.stock(x, weight)
        verdict = _S.verdict[key] = _gate(x, weight)
    return verdict or _S.stock(x, weight)


@contextlib.contextmanager
def routed():
    from sglang.srt.models.inkling_common import inkling2_attn as m
    if m.uses_k_groups is _uses_k_groups:
        yield
        return
    if _S.stock is None:
        _S.stock = m.uses_k_groups
    if m.uses_k_groups is not _S.stock:
        raise RuntimeError("inkling2_attn.uses_k_groups is not stock's at entry")
    m.uses_k_groups = _uses_k_groups
    try:
        yield
    finally:
        m.uses_k_groups = _S.stock
