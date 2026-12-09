import json

AB_ON = False
AB_VERIFY = (40, 72)
RETIRED = frozenset(['G8', 'W4L', 'SWQ3'])
AB_PREFILL = (192, 448, 768, 1024, 1792, 3840, 31744)
SOLO = {"FT": (8192, 24576)}
ARN_PAIRS = ((1, 2), (4, 3), (7, 8), (10, 9), (13, 14), (16, 15), (19, 20), (22, 21))
MX8_LAYERS = (20, 21, 22, 23)
_ARN_ON, _ARN_OFF = frozenset(a for a, _ in ARN_PAIRS), frozenset(b for _, b in ARN_PAIRS)


class _S:
    layer = None
    pas = 0
    rows = 0
    mode = ""
    loop = False
    how = ""
    forwards = {}
    calls = {}
    arms = {}
    printed = False


def line(lever, kind, **fields):
    try:
        print("[bv_lev] " + json.dumps({"lever": lever, "kind": kind, **fields}, sort_keys=True, default=str), flush=True)
    except Exception:
        pass


def visit(layer_id, pass_idx, rows, mode, loop, capturing):
    _S.layer, _S.pas, _S.rows, _S.mode, _S.loop, _S.how = layer_id, pass_idx, rows, mode, loop, "graph" if capturing else "eager"
    if layer_id == 0:
        key = (mode, rows, _S.how)
        _S.forwards[key] = _S.forwards.get(key, 0) + 1


def leave():
    _S.layer = None


def arm(lever):
    if not AB_ON or lever in RETIRED or _S.layer is None or _S.mode not in ("verify", "prefill"):
        return None
    if lever in SOLO or (_S.mode == "prefill" and any(_S.rows in r for r in SOLO.values())):
        return (_S.layer + _S.pas) % 2 == 0 if _S.loop and _S.mode == "prefill" and _S.rows in SOLO.get(lever, ()) else None
    if _S.rows not in (AB_VERIFY if _S.mode == "verify" else AB_PREFILL):
        return None
    if lever == "ARN":
        return None if _S.loop else True if _S.layer in _ARN_ON else False if _S.layer in _ARN_OFF else None
    if lever == "MX8":
        return _S.layer % 2 == 0 if _S.layer in MX8_LAYERS and not _S.loop else None
    return (_S.layer + _S.pas) % 2 == 0 if _S.loop else None


def count(lever, served):
    if _S.layer is None:
        return
    c = _S.calls.setdefault((lever, _S.mode, _S.rows, _S.how), [0, 0])
    c[0 if served else 1] += 1
    a = arm(lever)
    if a is not None:
        _S.arms.setdefault((lever, _S.mode, _S.rows), [0, 0])[0 if served else 1] += 1


def report():
    if _S.printed:
        return
    _S.printed = True
    line("*", "forwards", ab=AB_ON, n={f"{m} {r} {h}": n for (m, r, h), n in sorted(_S.forwards.items())})
    for lever in sorted({k[0] for k in _S.calls}):
        line(lever, "calls", per={f"{m} {r} {h}": v + [_S.forwards.get((m, r, h), 0)] for (l, m, r, h), v in sorted(_S.calls.items()) if l == lever})
    for (lever, m, r), v in sorted(_S.arms.items()):
        line(lever, "arms", mode=m, rows=r, with_lever=v[0], without=v[1])
