"""P2 (ink2x, w7_c rule, w8_b v2, 2026-12-07; our own code): joint-forward hold, asked by rf2.py after the record's
decision (P1 is asked only when P2_ON is False). It may turn "run the prefill pass" into "run a decode step",
never the other way round.

While at most P2_MAX_QUEUED requests (here one) are queued, they are held for at most P2_HOLD passes as long as a request
that left the running batch has not yet been matched by a newly queued one (matches are first in, first out; an
unmatched departure counts for P2_TTL passes) and at least P2_MIN_RUNNING requests decode. When the hold ends, stock
admits every queued request into one prefill forward, whose fixed cost is then paid once instead of
twice. The same requests are prefilled with the same tokens; only which of them share a forward changes.

What it reads: the record's decision, the running batch's requests and the queue's requests as members of sets
(which ones left or are new since the last pass, no field of any request), the queue's length, whether a chunked
request is in flight, and its own pass counter. Every tensor-parallel process runs it on the same scheduler state,
so all decide alike: no clock, no randomness, no token ids, lengths or generation settings, no process index.
"""

from __future__ import annotations

import collections

P2_ON = True          # off: the record's decision, exactly
P2_HOLD = 16          # passes a queued request may be held at most
P2_TTL = 24           # passes an unmatched departure stays counted
P2_MIN_RUNNING = 3    # hold only while at least this many requests decode
P2_MAX_QUEUED = 1     # hold only while at most this many requests are queued (r4x514's policy)
P2_PRINT = 512        # passes between two counter lines


class _P2State:
    def __init__(self):
        self.prev = frozenset()                 # running requests at the last pass
        self.queued = frozenset()               # queued requests at the last pass
        self.departed = collections.deque()     # pass numbers of departures not matched yet
        self.held = {}                          # queued request -> passes held (P2_HOLD: never held)
        self.n = 0
        self.c = collections.Counter()


_P2 = {}


def should_defer(sched, running_batch, defer):
    """`defer` is the record's decision (its stream wait, then stock), taken first. True runs a decode step instead
    of the prefill pass."""
    st = _P2.get(id(sched))
    if st is None:
        st = _P2[id(sched)] = _P2State()
        print(f"[ink2x p2] P2 ON after the record's decision: hold <= {P2_HOLD} passes while <= {P2_MAX_QUEUED} "
              f"queued, ttl {P2_TTL}, min running {P2_MIN_RUNNING}", flush=True)
    st.n += 1
    cur = frozenset(running_batch.reqs)
    queue = list(sched.waiting_queue)
    now = frozenset(queue)
    st.held = {req: k for req, k in st.held.items() if req in now}
    for req in st.prev - cur:
        if req in now:
            st.held[req] = P2_HOLD              # back in the queue (retracted): never held
        else:
            st.departed.append(st.n)
    for req in queue:
        if req not in st.queued and req not in st.prev and st.departed:
            st.departed.popleft()
    while st.departed and st.n - st.departed[0] >= P2_TTL:
        st.departed.popleft()
    st.prev, st.queued = cur, now
    if defer:
        why = "record"
    elif not 0 < len(queue) <= P2_MAX_QUEUED or sched.chunked_req is not None or not st.departed:
        why = "go"
    elif running_batch.is_prefill_only or running_batch.batch_size() < P2_MIN_RUNNING:
        why = "go"
    elif max(st.held.get(req, 0) for req in queue) >= P2_HOLD:
        why = "go"
    else:
        for req in queue:
            st.held[req] = st.held.get(req, 0) + 1
        why = "hold"
    st.c[why] += 1
    if why == "go" and any(0 < st.held.get(req, 0) < P2_HOLD for req in queue):
        st.c["joined" if len(queue) >= 2 else "released"] += 1
        st.c["joined3"] += len(queue) >= 3
    if st.n % P2_PRINT == 0:
        c = st.c
        print(f"[ink2x p2] passes {st.n} record {c['record']} hold {c['hold']} go {c['go']} joined {c['joined']} "
              f"(3+ {c['joined3']}) released {c['released']} departed {len(st.departed)}", flush=True)
    return why != "go"
