import torch
from bv_core import levlog

REPS, RUNS, MIN_GAIN, BIG = 6, 7, 1.04, 1e9


class _S:
    stream = {}   # r4st: device index -> the one check stream
    side = {}     # r4st: (name, device index) -> side stream
    made = 0      # r4st: pool streams made here


TRIES = 8   # r4st


def _index(device):
    d = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
    return d.index if d.index is not None else torch.cuda.current_device()


def _fresh(idx, name, priority=0):
    """r4st: a new pool stream that is none of the streams this module handed out and not the current stream (bounded
    tries; each try takes the pool's next stream). One boot line a stream: its handle, for the boot gate to compare
    with the scheduler's forward / copy streams (rf2's line)."""
    taken = [*_S.stream.values(), *_S.side.values()]
    try:
        taken.append(torch.cuda.current_stream(idx))
    except Exception:
        pass
    s, n = None, 0
    for n in range(1, TRIES + 1):
        s = torch.cuda.Stream(device=idx, priority=priority)
        _S.made += 1
        if all(s != t for t in taken):
            break
    print(f"[bv_gbench] r4st stream {name} device {idx}: {hex(s.cuda_stream)} (priority {priority}; {n} pool stream(s) "
          f"taken, {_S.made} through gbench in all)", flush=True)
    return s


def stream(device):
    """r4st: the ONE stream of this device for every boot check and timing of the bundle (made once), so the number of
    pool streams the bundle takes does not grow with its checks."""
    idx = _index(device)
    s = _S.stream.get(idx)
    if s is None:
        s = _S.stream[idx] = _fresh(idx, "check")
    return s


def side(device, name, priority=0):
    """r4st: the side stream `name` of this device (made once; its handle is logged)."""
    idx = _index(device)
    s = _S.side.get((name, idx))
    if s is None:
        s = _S.side[(name, idx)] = _fresh(idx, name, priority)
    return s


def graph_us(fn, device):
    s = stream(device)
    s.wait_stream(torch.cuda.current_stream(device))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(s):
        fn()
        s.synchronize()
        graph.capture_begin(capture_error_mode="thread_local")
        try:
            for _ in range(REPS):
                fn()
        finally:
            graph.capture_end()
        ts = []
        graph.replay()
        for _ in range(RUNS):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            graph.replay()
            b.record()
            b.synchronize()
            ts.append(a.elapsed_time(b) * 1000.0 / REPS)
    torch.cuda.current_stream(device).wait_stream(s)
    graph.reset()
    del graph
    return max(sorted(ts)[len(ts) // 2], 1e-3)


def eager_us(fn, device, reps=9):
    fn()
    torch.cuda.synchronize(device)
    ts = []
    for _ in range(reps):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        ts.append(a.elapsed_time(b) * 1000.0)
    return sorted(ts)[len(ts) // 2]


def choose(cases, agree, device, min_gain=MIN_GAIN, timer=None, lever=None):
    why, local, timer = "", [(0.0, BIG)] * len(cases), timer or graph_us
    for i, (key, make) in enumerate(cases):
        try:
            old, new = make()
            local[i] = (float(timer(old, device)), float(timer(new, device)))
            del old, new
        except Exception as exc:
            local[i] = (0.0, BIG)
            why = why or f"{key}: {type(exc).__name__}: {str(exc)[:120]}"
        _empty()
    t = agree_sum([x for pair in local for x in pair], agree, device)
    if t is None:
        return {}, ["agreement failed"], {}
    take = {key: True for i, (key, _) in enumerate(cases) if 0.0 < t[2 * i + 1] < BIG / 2 and t[2 * i] >= min_gain * t[2 * i + 1]}
    lines = [f"{key} {local[i][0]:.1f}/{local[i][1]:.1f}{'+' if key in take else '-'}" for i, (key, _) in enumerate(cases)]
    if lever:
        levlog.line(lever, "timing", cases=[[list(key) if isinstance(key, tuple) else key, round(local[i][0], 2), round(min(local[i][1], 1e6), 2), key in take] for i, (key, _) in enumerate(cases)], failed=why)
    return take, lines + ([f"(failed: {why})"] if why else []), {key: (t[2 * i], t[2 * i + 1]) for i, (key, _) in enumerate(cases)}


def _empty():
    try:
        if torch.cuda.is_available() and not torch.cuda.is_current_stream_capturing():
            torch.cuda.empty_cache()
    except Exception:
        pass


def agree_sum(values, agree, device):
    try:
        vec = torch.tensor(values, dtype=torch.float32, device=device)
        for group in agree:
            vec, _ = group(vec)
        return vec.tolist()
    except Exception:
        return None
