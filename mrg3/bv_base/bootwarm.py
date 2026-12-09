"""bv_base/bootwarm.py - BWA (w11_a, 2026-12-08), own code: build at boot every kernel variant the served path would otherwise compile at its
first use inside the first timed window.

Runs once a process from k2nodes.prebuild_wait() (the tree-cache factory, inside the scheduler's init: before 'ready',
before the scheduler watchdog, in the audit engine and in the timed engine alike), on the factory's own thread and
before that join waits for the native build threads, so on a cold boot it overlaps them. It reads no engine object and
no environment variable, writes no file of its own (the compilers fill their caches, as at any first use), starts no
thread and runs no collective. Every call runs the stock function the served path runs, on scratch tensors made here,
so the compiled variant it leaves in the process's cache is the one the first served call would have built itself:
no served value changes, only the moment of the compile.

S2 graph-buffer fills: small_copy._small_copy_kernel through try_small_copy, in the two field layouts the replays
   copy (six fields: four int64, one bool, int64 -> int32; five int64 fields), for every (1, multiple of 16, other)
   class of the token and the request counts: Triton keys a compile on each int inside a tuple argument
   (small_copy.py's own note), so a new count class is a new compile at the first replay that meets it.
S3 SWA page release: allocator.get_and_clear_swa_pages for int32 and int64 page representatives (page 128, int64
   map): the int64 form is first met when a long sequence's window pages are released.
T  bootwarm_table.run(): Triton's own JITFunction.preload of each specialisation a fresh-cache lifetime compiled after
   the factory (recorded by the test-only probe research/wave11/w11_a/jitprobe.py and written by make_warm_table.py);
   compile only, no launch. Empty until a probe lane fills it.
A part that fails is reported and skipped: the served call then compiles at its first use, as without BWA.
S1 (the seeded sampler's two torch.compile graphs) was dropped: the contest's intake scan bans any import of
sglang.srt.layers.sampler (cacheon/sandbox.py _BANNED_SGLANG_IMPORTS: sampling is not a bundle's to touch).
"""
import time

BWA_ON = True
PAGE = 128      # the sealed engine config's page_size
_RAN = []


def _say(msg):
    print(f"[bv_bwa] {msg}", flush=True)


def _copies(dev):
    import torch
    from sglang.kernels.ops.memory.small_copy import try_small_copy
    i64, i32, b8 = torch.int64, torch.int32, torch.bool
    layouts = (((i64, i64), (i64, i64), (i64, i64), (i64, i64), (b8, b8), (i64, i32)),
               ((i64, i64), (i64, i64), (i64, i64), (i64, i64), (i64, i64)))
    done = 0
    for layout in layouts:
        for tokens in (1, 16, 17):
            for requests in (1, 16, 3):
                sizes = [tokens] * 3 + [requests] * (len(layout) - 3)
                srcs = [torch.zeros(n, dtype=s, device=dev) for n, (s, _) in zip(sizes, layout)]
                dsts = [torch.empty(n, dtype=d, device=dev) for n, (_, d) in zip(sizes, layout)]
                done += bool(try_small_copy(dsts, srcs))
    return done


def _swa(dev):
    import torch
    from sglang.kernels.ops.memory.allocator import get_and_clear_swa_pages
    done = 0
    for dtype in (torch.int32, torch.int64):
        mapping = torch.zeros(2 * PAGE, dtype=torch.int64, device=dev)
        representatives = torch.zeros(1, dtype=dtype, device=dev)
        get_and_clear_swa_pages(representatives, mapping, PAGE, check_page_mappings=False)
        done += 1
    return done


def _table():
    from bv_base import bootwarm_table
    return bootwarm_table.run()


def warm_all():
    """Every rank, once: S2, S3, then the recorded table; one summary line. Returns the parts' counts."""
    if not BWA_ON or _RAN:
        return None
    _RAN.append(True)
    import torch
    if not torch.cuda.is_available():
        return None
    dev = torch.device("cuda", torch.cuda.current_device())
    parts, counts = [], {}
    for name, run in (("S2 graph-buffer copies", lambda: _copies(dev)),
                      ("S3 SWA page releases", lambda: _swa(dev)),
                      ("T recorded table", _table)):
        t0 = time.perf_counter()
        try:
            n = run()
            torch.cuda.synchronize(dev)
            counts[name] = n
            parts.append(f"{name} {n} in {time.perf_counter() - t0:.2f} s")
        except Exception as exc:
            counts[name] = None
            parts.append(f"{name} skipped after {time.perf_counter() - t0:.2f} s ({type(exc).__name__}: {str(exc)[:120]})")
    _say(f"BWA boot warm-all on cuda:{dev.index}: " + "; ".join(parts))
    return counts
