"""MN (stack-k11 prefill agent, 2026-12-04): the A6 path's later-pass controller mix and the RMS norm after it in one
launch (mn.cuh), bit-identical to the two launches it replaces: a6.mix3 / a6.mix (FP32 rows) + stock's CuTe RMSNorm.

The one value the kernel cannot know from the source is how the king's compiled Triton kernel contracts the message
c0 x0 + c1 x1 (fma.rn(c1, x1, mul.rn(c0, x0)) or fma.rn(c0, x0, mul.rn(c1, x1))): LLVM chooses per register of the
kernel's fragment. So at prepare, for each of a6's three tile configs (a6.CFG bands) and each layout (one controller;
three on one shared destination: a window layer's attention side; three destinations: a global layer's), the kernel
runs in its CHECK mode with every element on each form, the FP32 rows are compared bit for bit with a6's own kernel on
this device, and each element class (row & 31, column & 63, controller) takes the form that reproduces every one of
its values; a class no form reproduces turns that (band, layout) off. The table found must then give a6's FP32 rows
exactly, and the normalized BF16 rows must equal stock's RMSNorm of them, bit for bit, or MN stays off for it. Both
ranks must agree on every verdict and table. Served where it is faster (gbench.choose at the band's size).
Route: lpn._mix_normed / lpn.a6_controllers (the AN hook, which the king keeps off) from MIN_ROWS rows."""
import os
import threading
import torch
from bv_core import a6, gbench, levlog

MN_ON = True
MIN_ROWS = 2048
CAL_ROWS = (2088, 4200, 12376)      # one size in each a6.CFG band (<= 4,096, <= 12,288, larger), ragged tails
LAYOUTS = ((1, True), (3, True), (3, False))  # (controllers, one shared destination)
MIN_GAIN = 1.02
WIDTH, RANK = a6.WIDTH, a6.RANK
_CUH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mn.cuh")


class _S:
    mod = None
    thread = None
    ok = None
    why = ""
    tables = {}
    take = {}
    served = 0
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_mn] {msg}", flush=True)


def _load():
    from sglang.kernels.jit.utils import load_jit
    try:
        _S.mod = load_jit("bv_mn", "1", cuda_files=[_CUH], cuda_wrappers=[("run", "bv_mn::run<false>"), ("check", "bv_mn::run<true>")])
    except Exception as exc:
        _S.mod = exc


def prebuild():
    if _S.thread is not None or not MN_ON or not torch.cuda.is_available():
        return
    _S.thread = threading.Thread(target=_load, daemon=True, name="bv_mn_build")
    _S.thread.start()


def build():
    prebuild()
    if _S.thread is not None:
        _S.thread.join()
    if _S.mod is None:
        _load()
    if isinstance(_S.mod, Exception):
        raise _S.mod


def band(tokens):
    return next(i for i, (top, _) in enumerate(a6.CFG) if tokens <= top)


def _norm_ok(norms):
    return all(getattr(n, "pre_weight", 0) is None and isinstance(n.weight, torch.Tensor) and n.weight.dtype == torch.bfloat16 and n.weight.shape == (WIDTH,)
               and n.weight.is_contiguous() and n.weight.data_ptr() % 8 == 0 and n.output_dtype is torch.bfloat16 and n.eps == norms[0].eps for n in norms)


def ready(tokens, num, shared, norms):
    key = (band(tokens), num, bool(shared) or num == 1)
    return MN_ON and _S.ok is True and tokens >= MIN_ROWS and _S.take.get(key, False) and key in _S.tables and _norm_ok(norms)


def _launch(fn, dest, ds, blocks, gain, forget, p, split, coef, norms, table, out, pdl):
    """norms: controller c's norm at norms[c] (one entry for all: a window layer's attn_norm); None (CHECK): no weights"""
    num, tokens = coef.shape[0], coef.shape[1]
    w = [out.data_ptr()] * 3 if norms is None else [n.weight.data_ptr() for n in norms]
    eps = 1e-6 if norms is None else float(norms[0].eps)
    fn(out, p.data_ptr(), int(split), gain.data_ptr(), forget.data_ptr(), dest.data_ptr(), int(ds) * 16, blocks[0].data_ptr(), blocks[1].data_ptr(),
       coef.data_ptr(), w[0], w[min(1, len(w) - 1)], w[-1], table.data_ptr(), out.data_ptr(), out[0].numel(), int(tokens), int(num), eps, int(bool(pdl)))
    return out


def run(dest, ds, blocks, gain, forget, p, ss, coef, split, pdl, norms):
    num, tokens = coef.shape[0], coef.shape[1]
    table = _S.tables[(band(tokens), num, ds == 0 or num == 1)]
    out = torch.empty((num, tokens, WIDTH), dtype=torch.bfloat16, device=dest.device)
    _S.served += 1
    return _launch(_S.mod.run, dest, ds, blocks, gain, forget, p, split, coef, norms, table, out, pdl)


def _check_rows(dest, ds, blocks, gain, forget, p, split, coef, table):
    out = torch.empty((coef.shape[0], coef.shape[1], WIDTH), dtype=torch.float32, device=dest.device)
    return _launch(_S.mod.check, dest, ds, blocks, gain, forget, p, split, coef, None, table, out, False)


def _case(weights, num, shared, tokens, dev, seed):
    g = torch.Generator(device=dev).manual_seed(4100 + 7 * tokens + 3 * num + int(shared) + seed)
    rows_of = lambda n: (torch.randn((n, tokens, WIDTH), generator=g, device=dev) * torch.exp(torch.rand((n, tokens, 1), generator=g, device=dev) * 4.787 - 0.693))
    blocks = [x.to(torch.bfloat16).contiguous() for x in rows_of(2).unbind(0)]
    d = rows_of(1 if (shared or num == 1) else num)
    dest = d[0].contiguous() if (shared or num == 1) else d.contiguous()
    ds = 0 if (shared or num == 1) else tokens * WIDTH // 16
    rows = slice(0, 3) if num == 3 else slice(3, 4)
    down, gain, forget = (x[rows] for x in weights)
    queries = torch.randn((num, WIDTH), generator=g, device=dev) * 0.02
    c = a6.cfg(tokens)
    p, ss, coef = a6.buffers(num, 1, tokens, dev)
    a6.side(blocks, queries, down, p, ss, coef, 1, False, c)
    for k in range(num):  # the destination half: as _a6 down's math (bf16 of the rms-normalized row) x down
        x = (dest if (shared or num == 1) else dest[k]).float()
        xn = (x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16).float()
        p[k, 0, 0] = xn @ down[k, :, :WIDTH].float().t()
    return dict(dest=dest, ds=ds, blocks=blocks, gain=gain, forget=forget, p=p, ss=ss, coef=coef)


def _pdl():
    try:
        from sglang.kernels.jit.utils import is_arch_support_pdl
        return bool(is_arch_support_pdl())
    except Exception:
        return False


def _reference(x, num):
    """a6's own kernel as the A6 path launches it (lpn._pdl(): USE_PDL is a constexpr, so the compiled variant must be
    the one the engine runs)"""
    f = a6.mix3 if num == 3 else a6.mix
    return f(x["dest"], x["ds"], x["blocks"], x["gain"], x["forget"], x["p"], x["ss"], x["coef"], 1, _pdl())


def _table(x, ref, num, tokens, dev):
    """per (controller, row & 31, column & 63): the message form that reproduces every value of the class, or None."""
    want = ref.view(torch.int32)
    pad = -tokens % 32
    good = []
    for form in (0, 1):
        t = torch.full((num, 64), -1 if form else 0, dtype=torch.int32, device=dev)
        got = _check_rows(x["dest"], x["ds"], x["blocks"], x["gain"], x["forget"], x["p"], 1, x["coef"], t).view(torch.int32)
        eq = got == want
        if pad:
            eq = torch.cat([eq, torch.ones((num, pad, WIDTH), dtype=torch.bool, device=dev)], 1)
        good.append(eq.view(num, -1, 32, WIDTH // 64, 64).all(dim=3).all(dim=1))  # (num, 32, 64)
    if not bool((good[0] | good[1]).all()):
        return None, int((~(good[0] | good[1])).sum())
    bits = (~good[0]).to(torch.int64).view(num, 64, 32)  # form 1 only where form 0 fails
    words = (bits << torch.arange(32, device=dev, dtype=torch.int64)).sum(-1)
    return words.to(torch.int32).contiguous(), 0


def _local(layer, weights, dev):
    """this rank's tables and bit checks: {key: table}, the lines, the timing cases"""
    an = getattr(layer, "attn_norm", None) or layer.q_input_norm
    norms3 = (an, layer.mlp_norm, an)
    lines, cases = [], []
    for b, tokens in enumerate(CAL_ROWS):
        if band(tokens) != b:
            raise ValueError(f"{tokens} rows are not in a6.CFG band {b}")
        for num, shared in LAYOUTS:
            x = _case(weights, num, shared, tokens, dev, 0)
            ref = _reference(x, num)
            table, bad = _table(x, ref, num, tokens, dev)
            if table is None:
                lines.append(f"band {b} ({num}, {shared}): {bad} element classes match neither form")
                continue
            again = _check_rows(x["dest"], x["ds"], x["blocks"], x["gain"], x["forget"], x["p"], 1, x["coef"], table)
            if not torch.equal(again.view(torch.int32), ref.view(torch.int32)):
                lines.append(f"band {b} ({num}, {shared}): the table's rows differ from a6's")
                continue
            norms = (layer.mlp_norm,) if num == 1 else (an,) * 3 if shared else norms3
            if not _norm_ok(norms):
                raise ValueError("the layer's norms are not BF16 RMSNorms of one eps")
            want = torch.stack([norms[k](ref[k]) for k in range(num)])
            got = _launch(_S.mod.run, x["dest"], x["ds"], x["blocks"], x["gain"], x["forget"], x["p"], 1, x["coef"], norms, table,
                          torch.empty((num, tokens, WIDTH), dtype=torch.bfloat16, device=dev), False)
            y = _case(weights, num, shared, tokens, dev, 1)  # a second draw through the same table
            want2 = torch.stack([norms[k](_reference(y, num)[k]) for k in range(num)])
            got2 = _launch(_S.mod.run, y["dest"], y["ds"], y["blocks"], y["gain"], y["forget"], y["p"], 1, y["coef"], norms, table,
                           torch.empty((num, tokens, WIDTH), dtype=torch.bfloat16, device=dev), False)
            n1, n2 = int((got.view(torch.int16) != want.view(torch.int16)).sum()), int((got2.view(torch.int16) != want2.view(torch.int16)).sum())
            if n1 or n2:
                lines.append(f"band {b} ({num}, {shared}): {n1} / {n2} normalized values differ from mix + RMSNorm")
                continue
            _S.tables[(b, num, shared or num == 1)] = table
            lines.append(f"band {b} ({num}, {shared}): {tokens} rows x 2 draws equal ({int(table.ne(0).sum())} of {table.numel()} table words hold form 1)")

            def make(num=num, shared=shared, norms=norms, table=table, tokens=tokens):
                x = _case(weights, num, shared, tokens, dev, 2)  # made when timed: one case's buffers at a time

                def old():
                    r = _reference(x, num)
                    return [norms[k](r[k]) for k in range(num)]
                def new():
                    return _launch(_S.mod.run, x["dest"], x["ds"], x["blocks"], x["gain"], x["forget"], x["p"], 1, x["coef"], norms, table,
                                   torch.empty((num, tokens, WIDTH), dtype=torch.bfloat16, device=dev), True)
                return old, new
            cases.append(((b, num, shared or num == 1), make))
            del ref, want, got, y, want2, got2
        gbench._empty()
    return lines, cases


def _calibrate(layer, weights, dev, agree, agreed):
    """every collective here runs on every rank, whatever the local steps found (a missing call would hang the peer)"""
    lines, cases, ok, why = [], [], True, ""
    try:
        lines, cases = _local(layer, weights, dev)
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:200]}"
        _S.tables = {}
    ok, why = agreed(ok, why, agree, dev)
    keys = [(b, num, shared or num == 1) for b in range(len(CAL_ROWS)) for num, shared in LAYOUTS]
    mark = [float(ok and k in _S.tables) for k in keys] + [float(int(_S.tables[k].to(torch.int64).sum()) % 1000003) if ok and k in _S.tables else 0.0 for k in keys]
    total = gbench.agree_sum(mark + [1.0], agree, dev)  # one fixed-length reduction on every rank
    if total is None or any(abs(v - total[-1] * m) > 0.5 for v, m in zip(total[:-1], mark)):
        _S.tables = {}
        return False, (why or "the ranks' calibrations differ") + "; " + "; ".join(lines)
    if not ok:
        return False, why
    run_cases = [(k, make) for k, make in cases if k in _S.tables]
    _S.take, tlines, _ = gbench.choose(run_cases, agree, dev, min_gain=MIN_GAIN, lever="MN") if run_cases else ({}, [], {})
    return bool(_S.take), "; ".join(lines + tlines)


def prepare(layer, weights, agree, capturing, agreed):
    if _S.ok is not None or not MN_ON or capturing():
        return
    dev, ok, why = weights[0].device, False, "A6 off"
    if a6._S.ok is True:  # A6's verdict is agreed by every rank: all of them take this branch or none
        built, why = True, ""
        try:
            build()
        except Exception as exc:
            built, why = False, f"build: {type(exc).__name__}: {str(exc)[:200]}"
        built, why = agreed(built, why, agree, dev)
        if built:
            ok, why = _calibrate(layer, weights, dev, agree, agreed)
    ok, why = agreed(ok, why, agree, dev)
    if not ok:
        _S.tables, _S.take = {}, {}
    _S.ok, _S.why = ok, why
    gbench._empty()
    levlog.line("MN", "verdict", ok=bool(ok), bits=bool(_S.tables), why=why)
    say(f"MN {'ON' if ok else 'OFF (mix + RMSNorm apart)'} from {MIN_ROWS} rows: {why}")


def status():
    return f"{_S.ok} ({_S.why}); tables {sorted(_S.tables)}, taken {sorted(k for k, v in _S.take.items() if v)}, launches recorded {_S.served}"
