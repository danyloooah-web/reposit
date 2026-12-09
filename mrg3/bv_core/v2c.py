import time
import torch
import triton
from bv_core import gbench, levlog

V2C_ON = True
PAGE, EXTENT, QLEN, GROUP, HEADS_K, D = 128, 1024, 8, 3, 4, 128
CTX, MIN_GAIN, TOL = 16384, 1.03, 1e-2
MAX_BATCH = 32


class _S:
    verdict = {}
    zero = {}
    cases = []
    ok = None
    eq = False
    why = ""
    failed = False
    served = 0
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_v2c] {msg}", flush=True)


def fits(q, k_cache, v_cache, page_table, seqused_k, rel_bias):
    tokens, heads_q, d = q.shape
    batch = seqused_k.shape[0]
    return (0 < batch <= MAX_BATCH and tokens == batch * QLEN and heads_q == HEADS_K * GROUP and d == D and q.dtype == k_cache.dtype == v_cache.dtype == rel_bias.dtype == torch.bfloat16 and q.stride(2) == 1 and k_cache.dim() == 4 and tuple(k_cache.shape[1:]) == (PAGE, HEADS_K, D)
            and v_cache.shape == k_cache.shape and v_cache.stride() == k_cache.stride() and k_cache.stride(3) == 1 and tuple(rel_bias.shape) == (tokens, heads_q, EXTENT) and rel_bias.stride(2) == 1 and page_table.dtype == seqused_k.dtype == torch.int32 and page_table.dim() == 2
            and page_table.stride(1) == 1 and seqused_k.is_contiguous() and q.data_ptr() % 16 == 0)


def partials(q, k_cache, v_cache, page_table, seqused_k, rel_bias, scale):
    from bv_core import kv8a
    tokens, heads_q, d = q.shape
    batch, heads_k = seqused_k.shape[0], k_cache.shape[2]
    s = kv8a.splits_for(batch, heads_k)
    o = torch.empty((s, tokens, 1, heads_q, d), dtype=torch.float32, device=q.device)
    m, l = (torch.empty((s, tokens, 1, heads_q), dtype=torch.float32, device=q.device) for _ in range(2))
    z = _S.zero[str(q.device)]
    kv8a._partials_bf16[(batch * heads_k, s)](
        q, k_cache, v_cache, page_table, seqused_k, rel_bias, o, m, l, scale, batch, z, z,
        q.stride(0), q.stride(1), k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), page_table.stride(0),
        rel_bias.stride(0), rel_bias.stride(1), heads_k, QLEN, GROUP, max(16, triton.next_power_of_2(QLEN * GROUP)),
        d, PAGE, EXTENT, kv8a.BLOCK_N, True, num_warps=kv8a.WARPS, num_stages=kv8a.STAGES, launch_pdl=True)
    return o, m, l


def serve(q, k_cache, v_cache, page_table, seqused_k, rel_bias, scale, epilogue, g1, capturing):
    try:
        if not V2C_ON or _S.failed or not fits(q, k_cache, v_cache, page_table, seqused_k, rel_bias):
            return None
        batch = int(seqused_k.shape[0])
        v = _S.verdict.get(batch)
        if v is None:
            if capturing():
                return None
            v = _S.verdict[batch] = _gate(batch, q, k_cache, rel_bias, scale, epilogue, g1)
        arm = levlog.arm("V2C")
        on = arm is not False and v[0] and (v[1] or arm is True)
        levlog.count("V2C", on)
        if not on:
            return None
        from bv_core import kv8a
        _S.served += 1
        return kv8a.combine(epilogue, partials(q, k_cache, v_cache, page_table, seqused_k, rel_bias, scale))
    except Exception as exc:
        _S.failed = True
        say(f"V2C OFF: {type(exc).__name__}: {str(exc)[:200]}")
        return None


def _inputs(batch, q, k_cache, rel_bias, scale, g):
    dev = q.device
    lens = [CTX + 37 * i for i in range(batch)]
    if batch > 2:
        lens[1] = 700
    pages = [-(-n // PAGE) for n in lens]
    total = sum(pages) + 1
    k, v = ((torch.randn((total, PAGE, HEADS_K, D), generator=g, device=dev) * s).to(torch.bfloat16) for s in (0.5, 1.0))
    pt = torch.zeros((batch, max(pages) + 1), dtype=torch.int32, device=dev)
    perm = torch.randperm(total - 1, generator=g, device=dev).to(torch.int32) + 1
    at = 0
    for b, n in enumerate(pages):
        pt[b, :n] = perm[at: at + n]
        at += n
    tokens = batch * QLEN
    x = torch.empty_like(q).copy_((torch.randn(q.shape, generator=g, device=dev) * 0.5).to(torch.bfloat16))
    bias = torch.empty_strided(rel_bias.shape, rel_bias.stride(), dtype=rel_bias.dtype, device=dev)
    bias.copy_((torch.randn(rel_bias.shape, generator=g, device=dev) * 0.2).to(torch.bfloat16))
    gate, sinks = (torch.randn(s, generator=g, device=dev).to(torch.bfloat16) for s in ((tokens, HEADS_K * GROUP * D), (tokens, HEADS_K * GROUP)))
    return (x, k, v, pt, torch.tensor(lens, dtype=torch.int32, device=dev), bias, scale), gate, sinks


def _gate(batch, q, k_cache, rel_bias, scale, epilogue, g1):
    from bv_core import kv8a
    from sglang.kernels.ops.attention import inkling2_attn
    t0, eq, faster, why, a, b = time.monotonic(), False, False, "", 0.0, 0.0
    try:
        dev = q.device
        if str(dev) not in _S.zero:
            _S.zero[str(dev)] = torch.zeros(MAX_BATCH, dtype=torch.int32, device=dev)
        if torch.cuda.mem_get_info(dev)[0] < (batch * CTX // PAGE + 8) * PAGE * HEADS_K * D * 4 + (1 << 29):
            raise ValueError("no room for the check")
        g = torch.Generator(device=dev).manual_seed(810 + batch)
        x, gate, sinks = _inputs(batch, q, k_cache, rel_bias, scale, g)
        if not fits(*x[:6]):
            raise ValueError("the synthetic call is not laid out as the real one")
        ep = lambda o, m, l: epilogue.func(o, m, l, gate=gate, sinks=sinks)
        want = ep(*inkling2_attn.rel_bias_partials(*x, None, window_size_left=None, verify=True)).float()
        run = lambda: kv8a.combine(lambda o, m, l: ep(o, m, l), partials(*x))
        got, again = run().float(), run().float()
        err = float(((got - want).norm(dim=-1) / want.norm(dim=-1).clamp_min(1e-12)).max())
        if not (bool(torch.isfinite(got).all()) and torch.equal(got, again) and err <= TOL):
            raise ValueError(f"rows differ from stock's: worst {err:.1e} (tol {TOL:g}), finite {bool(torch.isfinite(got).all())}, repeatable {torch.equal(got, again)}")
        eq = True
        a = gbench.graph_us(lambda: g1(x, gate, sinks), dev)
        b = gbench.graph_us(run, dev)
        faster = a >= MIN_GAIN * b
        why = f"row rel err {err:.1e} (tol {TOL:g}); G1 {a:.1f} us, one launch + combine {b:.1f} us at {CTX} keys"
    except Exception as exc:
        why = f"{type(exc).__name__}: {str(exc)[:220]}"
    torch.cuda.empty_cache()
    _S.cases.append([[batch], round(a, 2), round(b, 2), bool(eq and faster)])
    _S.ok, _S.eq = bool(_S.ok) or (eq and faster), _S.eq or eq
    _S.why = why
    levlog.line("V2C", "timing", cases=list(_S.cases), failed="" if eq else why)
    levlog.line("V2C", "verdict", ok=bool(eq and faster), bits=eq, why=f"{batch} requests: {why}")
    say(f"V2C {batch} requests: {'ON' if eq and faster else 'G1'}: {why}, {time.monotonic() - t0:.1f} s")
    return eq, bool(eq and faster)
