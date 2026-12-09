import collections
import torch
import triton
import triton.language as tl

OVL_ON = True
DELAY_ON, DELAY_STEPS = True, 1200
MSG_ON = True
UNPACK_ON = True
CHECK_ROWS = 32768
MIN_ROWS = 3584
MSG_MIN_ROWS = 1536


class _S:
    ok = None
    why = ""
    side = None
    pad = None
    delay_us = 0.0
    armed = []
    fired = []
    buf2 = {}
    used = collections.Counter()
    inline = collections.Counter()
    lost = collections.Counter()
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_ovl] {msg}", flush=True)


class Job:
    __slots__ = ("key", "start", "device", "refs", "data", "event")

    def __init__(self, key, start, device, refs=(), **data):
        self.key, self.start, self.device, self.refs, self.data, self.event = key, start, device, refs, data, None


def on(rows, least=None):
    return OVL_ON and _S.ok is True and rows >= (MIN_ROWS if least is None else least)


@triton.jit
def _delay(X, STEPS: tl.constexpr):
    x = tl.load(X)
    for i in tl.range(0, STEPS):
        x = x * 0.5 + 1.0
    tl.store(X, x)


def arm(job):
    if len(_S.armed) < 8:
        _S.armed.append(job)


def fire():
    if not _S.armed:
        return
    jobs, _S.armed = _S.armed, []
    main = torch.cuda.current_stream(jobs[0].device)
    _S.side.wait_stream(main)
    try:
        with torch.cuda.stream(_S.side):
            if DELAY_ON and _S.pad is not None and _S.pad.device == jobs[0].device and any(j.key[0] == 'unpack' for j in jobs):
                _delay[(1,)](_S.pad, DELAY_STEPS, num_warps=1)
            for job in jobs:
                job.start(job)
                event = torch.cuda.Event()
                event.record(_S.side)
                job.event = event
                _S.fired.append(job)
    except Exception as exc:
        main.wait_stream(_S.side)
        say(f"a job failed, inline from here for this one: {type(exc).__name__}: {str(exc)[:160]}")


def take(key):
    _S.armed = [j for j in _S.armed if j.key != key]
    for i, job in enumerate(_S.fired):
        if job.key == key:
            del _S.fired[i]
            torch.cuda.current_stream(job.device).wait_event(job.event)
            _S.used[key[0]] += 1
            return job
    return None


def settle(keep=()):
    _S.armed = [j for j in _S.armed if j.key in keep]
    left = [j for j in _S.fired if j.key not in keep]
    if left:
        for job in left:
            torch.cuda.current_stream(job.device).wait_event(job.event)
            _S.lost[job.key[0]] += 1
        _S.fired = [j for j in _S.fired if j.key in keep]


def _parts(words, scales, ext, fp8):
    if fp8:
        return (words.shape[2] // 4, words.shape[1] * 16), [(0, words, scales)], words.shape[0]
    size = (words.shape[2] // 2, words.shape[1] * 16)
    if ext is None:
        return size, [(0, words, scales)], words.shape[0]
    r_words, r_scales = ext.remote[size]
    own, far = (0, ext.num_local) if ext.rank == 0 else (ext.k, 0)
    return size, [(own, words, scales), (far, r_words, r_scales)], ext.n


def _start_unpack(job):
    from bv_base import fp8_grouped, grouped
    (n, k), pieces, count, buf, fp8 = (job.data[x] for x in ("size", "pieces", "count", "buf", "fp8"))
    out = buf[: count * n * k].view(count, n, k)
    for first, words, scales in pieces:
        (fp8_grouped.unpack8 if fp8 else grouped.unpack)(words, scales, out[first: first + words.shape[0]])
    job.data["out"] = out


def _msn_skips(experts, name, rows):
    from bv_moe import msn
    return msn.skips(experts, name, rows)


def _msn8_skips(experts, name, rows):
    try:
        from bv_moe import msn8
    except ImportError:
        return False
    return msn8.skips(experts, name, rows)


def arm_unpack(mlp, rows, names):
    experts = getattr(mlp, "experts", None)
    marlin = getattr(experts, "_marlin", None)
    if not (UNPACK_ON and on(rows)) or marlin is None:
        return
    from bv_moe import cut
    from bv_base import moe_route
    fp8 = marlin["w13"][2] is None
    ext = None if fp8 else cut.ext_of(experts)
    for name in names:
        from bv_moe import f8e_ink
        if not fp8 and f8e_ink.arm(experts, name, rows):
            continue
        if (_msn8_skips if fp8 else _msn_skips)(experts, name, rows):
            continue
        words, scales, _ = marlin[name]
        key = ("unpack", id(words))
        if any(j.key == key for j in _S.armed) or any(j.key == key for j in _S.fired):
            continue
        size, pieces, count = _parts(words, scales, ext, fp8)
        buf = moe_route._SCRATCH.get(words.device) if name == "w13" else _S.buf2.get(words.device)
        if buf is None or buf.numel() < count * size[0] * size[1]:
            continue
        arm(Job(key, _start_unpack, words.device, (experts, words, ext), size=size, pieces=pieces, count=count, buf=buf, fp8=fp8, ext=ext, out=None))


def guard(scratch):
    if not _S.fired:
        return
    at = scratch.untyped_storage().data_ptr()
    left = [j for j in _S.fired if j.key[0] == "unpack" and j.data["buf"].untyped_storage().data_ptr() == at]
    for job in left:
        torch.cuda.current_stream(job.device).wait_event(job.event)
        _S.lost["unpack"] += 1
    if left:
        _S.fired = [j for j in _S.fired if j not in left]


def unpacked(words, ext, count, n, k, scratch):
    if not _S.fired and not _S.armed:
        return None
    job = take(("unpack", id(words)))
    if job is not None and job.data["ext"] is ext and job.data["count"] == count and job.data["size"] == (n, k):
        return job.data["out"]
    guard(scratch)
    _S.inline["unpack"] += 1
    return None


def mlp_keys(mlp):
    marlin = getattr(getattr(mlp, "experts", None), "_marlin", None)
    return () if marlin is None else tuple(("unpack", id(marlin[n][0])) for n in ("w13", "w2"))


def agreed(ok, why, agree, device):
    try:
        for group in agree:
            total, n = group(torch.tensor([float(bool(ok))], device=device))
            if round(float(total)) != n:
                ok, why = False, f"a peer's check failed ({why})"
    except Exception as exc:
        ok, why = False, f"agreement failed: {type(exc).__name__}: {str(exc)[:160]}"
    return ok, why


def make(device):
    from bv_base import moe_route
    if _S.side is None:
        from bv_core import gbench as _gb  # r4st: a registered side stream
        _S.side = _gb.side(device, "OVL")
    if DELAY_ON and _S.pad is None:
        from bv_core import gbench, levlog
        pad = torch.ones(1, dtype=torch.float32, device=device)
        _S.delay_us = gbench.graph_us(lambda: _delay[(1,)](pad, DELAY_STEPS, num_warps=1), device)
        _S.pad = pad if 1.0 < _S.delay_us < 40.0 else None
        levlog.line("DLY", "verdict", ok=_S.pad is not None, bits=True, why=f"{DELAY_STEPS} steps: {_S.delay_us:.1f} us before the side jobs")
        say(f"DLY {'ON' if _S.pad is not None else 'OFF'}: {_S.delay_us:.1f} us before the side jobs")
    scratch = moe_route._SCRATCH.get(device)
    if UNPACK_ON and scratch is not None and device not in _S.buf2:
        _S.buf2[device] = torch.empty(scratch.numel() // 2 + 1024, dtype=torch.bfloat16, device=device)


def check_unpack(mlp, device):
    marlin = getattr(getattr(mlp, "experts", None), "_marlin", None)
    if marlin is None or not UNPACK_ON:
        return True, "no expert weights"
    ok, _S.ok = _S.ok, True
    try:
        arm_unpack(mlp, CHECK_ROWS, ("w13", "w2"))
        jobs = list(_S.armed)
        busy = torch.randn((4096, 4096), device=device, generator=torch.Generator(device=device).manual_seed(7))
        busy = busy @ busy
        fire()
        busy = busy @ busy
        for name in ("w13", "w2"):
            words = marlin[name][0]
            job = take(("unpack", id(words)))
            if job is None:
                return False, f"{name}: the job was not fired"
            got = job.data["out"].clone()
            job.data["out"].zero_()
            _start_unpack(job)
            if not torch.equal(got.view(torch.int16), job.data["out"].view(torch.int16)):
                return False, f"{name}: forked weights differ from inline"
        return True, f"{len(jobs)} unpack jobs equal inline"
    finally:
        _S.ok = ok
        settle()
        _S.used.clear()
        _S.lost.clear()
