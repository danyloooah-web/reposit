import torch
from bv_core import gbench, levlog

PIPE_ON = True


class _S:
    ok = None
    why = ""
    served = 0
    refused = 0
    ok3 = None
    served3 = 0
    seen = {}


def say(msg):
    print(f"[bv_pipe] {msg}", flush=True)


def _set(t):
    got = _S.seen.get(t.data_ptr())
    if got is None or got[0] is not t:
        got = (t, bool(((t.contiguous().view(torch.uint8) & 0x80) != 0).all()))
        _S.seen[t.data_ptr()] = got
    return got[1]


def fits(*scales):
    if not PIPE_ON:
        return False
    try:
        ok = all(_set(t) for t in scales)
    except Exception as exc:
        ok = False
        say(f"a module's scales could not be read: {type(exc).__name__}: {str(exc)[:120]}")
    _S.refused += not ok
    return ok


def new(ok):
    if not PIPE_ON or _S.ok is not True:
        return False
    on = bool(ok) and levlog.arm("PIPE") is not False
    levlog.count("PIPE", on)
    _S.served += on
    return on


def prepare(launch, stock, p, device):
    if _S.ok is not None or not PIPE_ON:
        return
    ok, why, times = True, "", []
    try:
        m90 = stock.marlin_sm90
        if not all(p.s3.values()):
            raise ValueError("a processed scale byte has bit 7 clear")
        g = torch.Generator(device=device).manual_seed(1210)
        for tokens in (40, 64):
            flat = (torch.rand((tokens, p.n), generator=g, device=device) + 0.35 * torch.rand((1, p.n), generator=g, device=device)).topk(4, dim=1).indices.reshape(-1)
            counts = torch.bincount(flat, minlength=p.n)
            off = torch.zeros(p.n + 1, dtype=torch.int32, device=device)
            off[1:] = torch.cumsum(counts, 0)
            r = m90.route(counts.to(torch.int32), off, flat.numel(), tokens, torch.sort(flat, stable=True).indices.to(torch.int32), block_size=8)
            for name, rows, k, top in (("w13", tokens, 2304, 4), ("w2", tokens * 4, 1152, 1)):
                x = (torch.randn((rows, k), generator=g, device=device) * 0.6).to(torch.bfloat16)
                outs = [torch.empty((rows * top, 2304), dtype=torch.bfloat16, device=device) for _ in range(2)]
                for rep in range(4):
                    for o in outs:
                        o.view(torch.int16).fill_(0x7FC1 + rep)
                    launch(name, x, r, top, "run", outs[0])
                    launch(name, x, r, top, "run3", outs[1])
                    if not torch.equal(outs[0].view(torch.int16), outs[1].view(torch.int16)):
                        raise ValueError(f"{name}, {tokens} tokens, repeat {rep}: {int((outs[0].view(torch.int16) != outs[1].view(torch.int16)).sum())} values differ")
                times.append((name, tokens, *(round(gbench.graph_us(lambda f=f, o=o: launch(name, x, r, top, f, o), device), 2) for f, o in (("run", outs[0]), ("run3", outs[1])))))
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:200]}"
    gbench._empty()
    _S.ok, _S.why = ok, why or "the same bits; us before / now " + ", ".join(f"{n} {t}: {a} / {b}" for n, t, a, b in times)
    levlog.line("PIPE", "timing", cases=[[[n, t], a, b, True] for n, t, a, b in times], failed=why)
    levlog.line("PIPE", "verdict", ok=ok, bits=ok, why=_S.why)
    say(f"PIPE {'ON' if ok else 'OFF (the kernels of before)'}: {_S.why}")


def known(t):
    got = _S.seen.get(t.data_ptr())
    return got is not None and got[0] is t and got[1]


def new3(name, scales):
    if not PIPE_ON or _S.ok3 is not True or name != "w13":
        return False
    on = known(scales) and levlog.arm("PIPE3") is not False
    levlog.count("PIPE3", on)
    _S.served3 += on
    return on


def prepare3(mod, marlin, case, block):
    if _S.ok3 is not None or not PIPE_ON:
        return
    ok, why, times = True, "", []
    try:
        words, scales, gscale = marlin
        if not fits(scales):
            raise ValueError("a processed scale byte has bit 7 clear")
        for tokens in (96, 320):
            route, _, live, x13, _ = case(tokens)
            r = route(block)
            outs = [torch.empty((x13.shape[0] * 8, 2304), dtype=torch.bfloat16, device=x13.device) for _ in range(2)]
            call = lambda fn, o: fn(x13, words, scales, gscale.view(-1), o, r[0], r[1], r[2], 8, 0)
            for rep in range(4):
                for o in outs:
                    o.view(torch.int16).fill_(0x7FC1 + rep)
                call(mod.run, outs[0])
                call(mod.run3, outs[1])
                if not torch.equal(outs[0].view(torch.int16), outs[1].view(torch.int16)):
                    raise ValueError(f"{tokens} tokens, repeat {rep}: {int((outs[0].view(torch.int16) != outs[1].view(torch.int16)).sum())} values differ")
            times.append((tokens, *(round(gbench.graph_us(lambda f=f, o=o: call(f, o), x13.device), 2) for f, o in ((mod.run, outs[0]), (mod.run3, outs[1])))))
    except Exception as exc:
        ok, why = False, f"{type(exc).__name__}: {str(exc)[:200]}"
    gbench._empty()
    _S.ok3, why = ok, why or "the same bits; MDG3 w13 us before / now " + ", ".join(f"{n}: {a} / {b}" for n, a, b in times)
    levlog.line("PIPE3", "timing", cases=[[[n], a, b, True] for n, a, b in times], failed="" if ok else why)
    levlog.line("PIPE3", "verdict", ok=ok, bits=ok, why=why)
    say(f"PIPE3 {'ON' if ok else 'OFF (the kernel of before)'}: {why}")


def status():
    return f"on {_S.ok} ({_S.why[:160]}); calls recorded {_S.served}, modules refused {_S.refused}; MDG3 {_S.ok3}, calls recorded {_S.served3}"
