"""P1 (ink2x team, 2026-12-04): our own scheduler hold rule on the record's Scheduler._should_defer_prefill.

Provenance: our c35q bundle's ink2x_own/policy.py (should_defer_prefill / _p1_hold, constants from our own scheduler
model), ported onto the public record bundle 4bc1c136 (miner 5HTEui). The record's rf2.py keeps its
own decision unchanged and runs it first (its forward-stream wait for the copy stream, then stock's interval rule); this
module is asked only after it, with that decision, and may turn a "run the prefill pass" into "run a decode step".

The rule: a returning turn's prefill forward costs a large fixed amount whatever its size and stalls every decoding
session. When the only requests waiting are one or two short returning turns and a request finished within the last P1_TTL
decisions, the prefill pass is deferred (a decode step runs instead) for a
bounded number of decisions so that two turns share one forward. It reads only state both tensor-parallel ranks hold
identically (the running batch's requests and their output counts, the waiting queue, token ids, a decision counter);
no clock, no randomness, nothing rank-local. The constants are our policy.py's. Off (P1_ON = False): the record's
decision, exactly. Should the rule ever raise, it turns itself off for good and the record's decision is returned (the
state it reads is identical on both ranks, so both ranks do so at the same decision).

Our policy.py's own_safety switches are not ported: READBACK_FENCE is what the record's RF2 stream wait already does,
READBACK_PROBE and P1_INTERLEAVE were development / off.
"""

from __future__ import annotations

import collections

P1_ON = False         # merge: off (reads max_new_tokens; P2 serves instead). Off: the record's decision, exactly
P1_HOLD = 32          # at most this many deferred passes while one request waits
P1_WANT = 4           # hold only while fewer requests than this wait
P1_SMALL = 2048       # a short returning turn: estimated uncached tokens at most this
P1_TTL = 8            # a finish counts as recent for this many decisions
P1_HEAD, P1_TAIL, P1_GRID = 256, 64, 256
P1_PER_HEAD = 8       # turns remembered per conversation head (newest first)
P1_HEADS = 1024       # conversation heads remembered (least recently finished dropped first)
P1_PRINT = 512        # decisions between two counter lines (rank 0)


class _P1State:
    def __init__(self):
        self.prev = {}                                 # rid -> request of the running batch at the last decision
        self.waiting = frozenset()                     # rids waiting at the last decision
        self.queue = []
        self.pending = collections.deque()             # decision numbers of finishes no arrival has followed yet
        self.convs = collections.OrderedDict()         # prompt head -> [(prompt length, last P1_TAIL prompt tokens, tokens then cached)]
        self.est = {}                                  # rid -> estimated uncached tokens, None: not a short turn
        self.waits = {}                                # rid -> passes deferred while it waited
        self.n = 0
        self.c = collections.Counter()
        self.rank0 = None


_P1 = {}


def _p1_state(sched):
    st = _P1.get(id(sched))
    if st is None:
        st = _P1[id(sched)] = _P1State()
    return st


def _p1_remember(st, req):
    ids = req.origin_input_ids
    n = len(ids)
    if n <= P1_HEAD + P1_TAIL:
        return
    key = tuple(ids[:P1_HEAD])
    turns = [t for t in st.convs.pop(key, ()) if not (t[0] <= n and tuple(ids[t[0] - P1_TAIL:t[0]]) == t[1])]
    turns.insert(0, (n, tuple(ids[n - P1_TAIL:n]), n + len(req.output_ids)))
    st.convs[key] = turns[:P1_PER_HEAD]
    while len(st.convs) > P1_HEADS:
        st.convs.popitem(last=False)


def _p1_estimate(st, req):
    rid = req.rid
    if rid in st.est:
        return st.est[rid]
    est = None
    ids = req.origin_input_ids
    n = len(ids)
    if n > P1_HEAD + P1_TAIL and len(req.output_ids) == 0 and not getattr(req, "is_retracted", False):
        best = -1
        for plen, tail, total in st.convs.get(tuple(ids[:P1_HEAD]), ()):
            if best < plen < n and tuple(ids[plen - P1_TAIL:plen]) == tail:
                best, est = plen, n - min(total, n) // P1_GRID * P1_GRID
    st.est[rid] = est
    return est


def _p1_observe(sched, running_batch):
    """Bookkeeping on every decision: finishes seen since the last one, arrivals in the waiting queue."""
    st = _p1_state(sched)
    st.n += 1
    cur = {req.rid: req for req in running_batch.reqs}
    for rid, req in st.prev.items():
        if rid not in cur and req.finished():
            st.pending.append(st.n)
            st.c["finished"] += 1
            _p1_remember(st, req)
    st.prev = cur
    queue = list(sched.waiting_queue)
    rids = frozenset(req.rid for req in queue)
    for req in queue:
        if req.rid not in st.waiting:
            st.c["arrived"] += 1
            if st.pending:
                st.pending.popleft()
    if len(st.est) > len(rids) + 64:
        st.est = {k: v for k, v in st.est.items() if k in rids}
        st.waits = {k: v for k, v in st.waits.items() if k in rids}
    st.waiting, st.queue = rids, queue
    while st.pending and st.n - st.pending[0] >= P1_TTL:
        st.pending.popleft()
    return st


def _p1_short(st):
    """Number of waiting requests if all of them are short returning turns, else 0."""
    for req in st.queue:
        est = _p1_estimate(st, req)
        if est is None or est > P1_SMALL:
            return 0
    return len(st.queue)


def _p1_hold(sched, running_batch, st):
    """True: defer this pass (bounded) while only short prefills wait and a request finished recently."""
    if not st.queue or len(st.queue) >= P1_WANT or sched.chunked_req is not None or not _p1_short(st):
        return False
    if max(st.waits.get(req.rid, 0) for req in st.queue) >= P1_HOLD:
        return False
    due = bool(st.pending)
    if not due:  # hold only after an observed finish
        return False
    for req in st.queue:
        st.waits[req.rid] = st.waits.get(req.rid, 0) + 1
    st.c["hold_due"] += 1
    return True


def _is_rank0():
    try:
        from sglang.srt.runtime_context import get_parallel
        return get_parallel().tp_rank == 0
    except Exception:
        return True


def _p1_count(st, why):
    st.c[why] += 1
    if why == "go" and st.queue:
        short = _p1_short(st)
        st.c["go_joint" if short >= 2 else "go_lone" if short == 1 else "go_other"] += 1
    if st.rank0 is None:
        st.rank0 = _is_rank0()
        if st.rank0:
            print(f"[ink2x p1] P1 ON after the record's decision: hold <= {P1_HOLD} want < {P1_WANT} "
                  f"small {P1_SMALL} ttl {P1_TTL}", flush=True)
    if st.n % P1_PRINT == 0 and st.rank0:
        c = st.c
        print(f"[ink2x p1] decisions {st.n} record {c['stock']} hold {c['hold']} "
              f"go {c['go']} (joint {c['go_joint']} lone {c['go_lone']} other {c['go_other']}) "
              f"finished {c['finished']} arrived {c['arrived']} heads {len(st.convs)}", flush=True)


def should_defer(sched, running_batch, defer):
    """The record's decision `defer` (already taken: its stream wait, then stock) first, then our hold rule. True runs a
    decode step instead of the prefill pass."""
    global P1_ON
    try:
        st = _p1_observe(sched, running_batch)
        if defer:
            why = "stock"
        elif running_batch.is_empty() or running_batch.is_prefill_only:
            why = "go"
        elif _p1_hold(sched, running_batch, st):
            why = "hold"
        else:
            why = "go"
        _p1_count(st, why)
        return why != "go"
    except Exception as exc:
        P1_ON = False
        print(f"[ink2x p1] P1 OFF for good (the record's decision from here): {type(exc).__name__}: "
              f"{str(exc)[:160]}", flush=True)
        return bool(defer)
