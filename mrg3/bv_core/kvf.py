import contextlib
import threading
import torch
from bv_core import levlog

KVF_ON = True
MIN_GAIN_US = 0.3


class _S:
    stock = None
    thread = None
    pending = None
    learn = None
    done = None
    verdict = {}
    failed = False
    served = 0
    plain = 0
    ok = None
    why = ""
    cases = []
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_kvf] {msg}", flush=True)


def _here():
    return _S.thread is not None and _S.thread == threading.get_ident()


def take(args, key):
    _S.pending = _S.learn = _S.done = None
    if not KVF_ON or _S.failed or not _here():
        return False
    if _S.verdict.get(key):
        on = levlog.arm("KVF") is not False
        levlog.count("KVF", on)
        if on:
            _S.pending = (args, key)
            return True
    elif key not in _S.verdict and not torch.cuda.is_current_stream_capturing():
        _S.learn = (args, key)
    return False


def stored(k_cache):
    return _here() and _S.done is not None and _S.done[2] == k_cache.data_ptr()


def _ids(k, v, k_cache, v_cache, indices):
    return k.data_ptr(), v.data_ptr(), k_cache.data_ptr(), v_cache.data_ptr(), indices.data_ptr(), k.shape[0]


def fits(args, k, v, k_cache, v_cache, indices, limit, skip):
    tokens, width = args[0].shape[0], args[5] * 128
    _, pk, pv, _ = args[16]
    return (k.data_ptr() == pk.data_ptr() and v.data_ptr() == pv.data_ptr() and tuple(k.shape) == tuple(v.shape) == (tokens, width) and skip == 0 and 0 < limit <= k_cache.shape[0] == v_cache.shape[0]
            and k_cache.dim() == v_cache.dim() == 2 and k_cache.shape[1] == v_cache.shape[1] == width and k.dtype == v.dtype == k_cache.dtype == v_cache.dtype == torch.bfloat16
            and k_cache.is_contiguous() and v_cache.is_contiguous() and k_cache.data_ptr() % 16 == 0 and v_cache.data_ptr() % 16 == 0
            and indices.dtype == torch.int64 and indices.dim() == 1 and indices.shape[0] == tokens and indices.is_contiguous() and indices.device == k.device)


def _store(k, v, k_cache, v_cache, indices, *, row_bytes=0, v_row_bytes=0, num_split=0, size_limit=0, reserved_skip_index=0):
    kw = dict(row_bytes=row_bytes, v_row_bytes=v_row_bytes, num_split=num_split, size_limit=size_limit, reserved_skip_index=reserved_skip_index)
    if not _here():
        return _S.stock(k, v, k_cache, v_cache, indices, **kw)
    from bv_core import pro4
    limit = size_limit if size_limit > 0 else k_cache.shape[0]
    (pending, _S.pending), (learn, _S.learn) = (_S.pending, None), (_S.learn, None)
    if pending is not None:
        args, key = pending
        try:
            if fits(args, k, v, k_cache, v_cache, indices, limit, reserved_skip_index) and pro4.cuda_prologue4(*args, dest=(k_cache, v_cache, indices, limit)):
                _S.done = _ids(k, v, k_cache, v_cache, indices)
                _S.served += 1
                return None
            _S.verdict[key] = False
            say(f"KVF {key[0]} tokens: another store layout: PRO4 and stock's store from now on")
        except Exception as exc:
            _S.failed = True
            say(f"KVF OFF: {type(exc).__name__}: {str(exc)[:200]}")
        _S.plain += 1
        if not pro4.cuda_prologue4(*args):
            raise RuntimeError("bv_kvf: the prologue declined the call it served before")
        return _S.stock(k, v, k_cache, v_cache, indices, **kw)
    if _S.done is not None and _S.done == _ids(k, v, k_cache, v_cache, indices):
        return None
    _S.done = None
    out = _S.stock(k, v, k_cache, v_cache, indices, **kw)
    if learn is not None and not torch.cuda.is_current_stream_capturing():
        _S.verdict[learn[1]] = _gate(*learn, k, v, k_cache, v_cache, indices, limit, kw)
    return out


def _bits(t):
    return t.contiguous().view(torch.int16)


def _gate(args, key, k, v, k_cache, v_cache, indices, limit, kw):
    from bv_core import pro4
    tokens, why, good, faster, a, b = args[0].shape[0], "", False, False, 0.0, 0.0
    saved = None
    try:
        if not fits(args, k, v, k_cache, v_cache, indices, limit, kw["reserved_skip_index"]):
            why = "the store's layout is not the prologue's"
        else:
            q, _, _, rel = args[16]
            wins, width, dev = list(args[17]), args[5] * 128, q.device
            saved = [x.clone() for x in (q, rel, *wins)]
            want = [k.clone(), v.clone()]
            same = lambda: all(torch.equal(_bits(x), _bits(y)) for x, y in zip((q, rel, *wins), saved))
            rows = tokens + 12
            pools = [torch.empty((rows, width), dtype=k.dtype, device=dev) for _ in range(2)]
            perm = torch.randperm(rows - 4, generator=torch.Generator().manual_seed(tokens))[:tokens].to(dev) + 1
            bad = []
            for rnd in range(3):
                ids = perm.clone()
                if rnd == 1 and tokens > 2:
                    ids[1] = 0
                if rnd == 2 and tokens > 2:
                    ids[2] = rows - 2
                for x in (*pools, q, rel, k, v):
                    x.fill_(float("nan"))
                if not pro4.cuda_prologue4(*args, dest=(pools[0], pools[1], ids, rows - 2)):
                    raise ValueError("declined")
                live = (ids > 0) & (ids < rows - 2)
                rest = torch.ones(rows, dtype=torch.bool, device=dev)
                rest[ids[live]] = False
                for name, pool, ref in (("K", pools[0], want[0]), ("V", pools[1], want[1])):
                    if not torch.equal(_bits(pool[ids[live]]), _bits(ref[live])):
                        bad.append(f"round {rnd}: {name} rows differ")
                    if not bool(torch.isnan(pool[rest].float()).all()):
                        bad.append(f"round {rnd}: a {name} row nobody named was written")
                if not same():
                    bad.append(f"round {rnd}: q / bias / windows differ")
                if not (bool(torch.isnan(k.float()).all()) and bool(torch.isnan(v.float()).all())):
                    bad.append(f"round {rnd}: the scratch K / V tensors were written")
            good = not bad and all(bool(torch.isfinite(x.float()).all()) for x in want)
            why = "; ".join(bad[:3]) or ("" if good else "the prologue's K / V are not finite: nothing was compared")
            if good:
                a = pro4._graph_us(lambda: (pro4.cuda_prologue4(*args), _S.stock(k, v, pools[0], pools[1], perm, **dict(kw, size_limit=rows - 2))), dev)
                b = pro4._graph_us(lambda: pro4.cuda_prologue4(*args, dest=(pools[0], pools[1], perm, rows - 2)), dev)
                faster = a >= b + MIN_GAIN_US
                why = f"q / bias / windows and {tokens} + {tokens} K / V rows equal (3 id patterns on scratch pools), nothing else written; prologue + store {a:.2f} us, one launch {b:.2f} us"
    except Exception as exc:
        good, why = False, f"{type(exc).__name__}: {str(exc)[:200]}"
    try:
        if saved is not None:
            for x, y in zip((args[16][0], args[16][3], *args[17]), saved):
                x.copy_(y)
            if not pro4.cuda_prologue4(*args):
                raise ValueError("the prologue declined")
    except Exception as exc:
        _S.failed, good = True, False
        why += f"; restore: {type(exc).__name__}: {str(exc)[:120]}"
    ok = bool(good and faster)
    _S.cases.append([[int(tokens)], round(a, 2), round(b, 2), ok])
    _S.ok = bool(_S.ok) or ok
    _S.why = why
    levlog.line("KVF", "timing", cases=list(_S.cases), failed="" if good else why)
    levlog.line("KVF", "verdict", ok=ok, bits=good, why=f"{tokens} rows, {'global' if key[1] is not None else 'local'}: {why}")
    say(f"KVF {tokens} rows, {'global' if key[1] is not None else 'local'}: {'ON' if ok else 'today'}: {why}")
    return ok


@contextlib.contextmanager
def routed(forward_batch):
    if not KVF_ON or _S.failed or not forward_batch.forward_mode.is_target_verify():
        yield
        return
    from sglang.srt.mem_cache import memory_pool as m
    if m.store_cache is _store:
        yield
        return
    if _S.stock is None:
        _S.stock = m.store_cache
    if m.store_cache is not _S.stock or (_S.thread is not None and _S.thread != threading.get_ident()):
        yield
        return
    m.store_cache, _S.thread = _store, threading.get_ident()
    try:
        yield
        if _S.pending is not None:
            _S.failed = True
            raise RuntimeError("bv_kvf: a verify visit did not store its K / V")
    finally:
        m.store_cache, _S.thread = _S.stock, None
        _S.pending = _S.learn = _S.done = None
