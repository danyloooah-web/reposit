"""Lever LBD: a returning session's KV loaded behind decode steps (stack-k11, hostload agent, 2026-12-04).

The user's ruling of 2026-12-01 (scripts_box/harness/harness.json, inkling2mini rulings) and confirmation of
2026-12-04: a turn whose cached data must be loaded back from host may start a few decode steps later, so the copy runs
while other requests decode; both TP ranks decide alike from a step count, never from a clock or a copy event; engine
flags, the copy code and all other scheduling and batching stay untouched; outputs exact.

Stock submits a return's host load when the scheduler creates its batch, and the extend forward then waits for the
copy (about 17 ms a return at load 8). LBD, two claims sharing this module's state:
1. The load (the cache's init_load_back, bv_sched/tcache.py). Stock's admission (PrefillAdder.add_one_req) calls
   init_load_back only after its own budget checks have approved the turn, including the decode reserve of the running
   requests. If the turn is the only request waiting, nothing chunk-prefills, no grammar request waits for promotion
   and a decode remains after stock's finishing-in-flight filter, the cache loads the turn's host prefix with no request:
   stock's load_back(node, req=None), then stock's start_loading, then a lock on the node.
   init_load_back then answers None, stock's "admission retries without committing a load". Stock's adder answers
   OTHER and the scheduler drops the turn's staged match. A turn of an SGLang session, a host-only recurrent checkpoint,
   a shared-memory pool, or too few free plus evictable state slots for the node's restore and the turn's own copy
   keeps stock's load.
2. The deferral (Scheduler._should_defer_prefill, bv_sched/rf2.py). While that turn is still the only one waiting, with
   the same conditions, and fewer than K passes have begun since the load started, prefill is deferred: the scheduler
   runs the others' decode steps beside the copy. K = ceil(host-hit tokens / TOK_PER_PASS). The first pass that does not
   defer enqueues a wait for the load's finish event on the scheduler's current stream and on the forward stream,
   before any admission work. The turn's match, the validator guard's checks and its extend are ordered after the copy
   whatever K was. That pass releases the lock: stock's own receipt pins the nodes until the load's ack is reaped, and
   the turn takes its own lock at admission. If the turn leaves the queue instead (an abort), the lock goes and the wait
   is owed to the next pass that runs an admission, the only pass that could read the loaded rows.
Ring: every load takes a slot of the controller's 3-slot load-event ring, whose reuse asserts that the slot's load is
done (cache_controller.py:100-114). A load is known done two passes after the creation of a batch that waits for it or
for a later load (one stream): a batch created at pass p is processed by the end of pass p + 1. A preload starts only
when every earlier load is known done. While a preload is outstanding, no other load starts, and every later stock
submission is waited on by its own batch. That batch covers the preload, so no slot is reused early.
Every decision reads the waiting queue, the running batch, request ids and lengths, tree and pool sizes and counts of
passes and loads. These are the same on every TP rank. No decision reads a clock or queries an event.
"""
from __future__ import annotations

import torch

ON = True
TOK_PER_PASS = 16384  # host-hit tokens a decode pass hides (~20 KB a token at ~36 GB/s over a ~9-12 ms pass; T1)
MIN_TOKENS = 8192  # smaller host hits keep stock's load: too little to hide
K_MAX = 8
SAY_EVERY = 32
_SEEN_CAP = 4096  # request ids that already had a preload (never a second one for the same request)

_current_stream = torch.cuda.current_stream  # the scheduler's stream at the call (CPU tests replace it)

STATS = {"preloads": 0, "ksum": 0, "deferred": 0, "ready": 0, "arrival": 0, "no_decode": 0, "chunked": 0,
         "grammar": 0, "abandoned": 0, "resets": 0, "ring": 0, "state": 0, "fallback": 0}
# pass: scheduler passes so far; allow: the request id a preload may start for in this pass; running: runnable decodes
# at this pass; pending: the preload whose deferral runs; owed: a fence owed after an abort (event, load); loads: load
# submissions (preloads and stock's); covered: (pass, load) pairs, a batch created at that pass waits for that load;
# safe: loads known done; fence: the newest load a wait was enqueued for since the last batch creation; seen: preloaded
# request ids
_S = {"pass": 0, "allow": None, "running": 0, "pending": None, "owed": None, "loads": 0, "covered": [], "safe": 0,
      "fence": 0, "seen": {}, "said": False}


class Preload:
    __slots__ = ("rid", "node", "lock", "event", "index", "start", "ready", "k", "tokens")

    def __init__(self, rid, node, lock, event, index, start, k, tokens):
        self.rid, self.node, self.lock, self.event, self.index = rid, node, lock, event, index
        self.start, self.k, self.ready, self.tokens = start, k, start + k, tokens


def _say(msg: str) -> None:
    print(f"[bv_lbd] {msg}", flush=True)


def _status(when: str) -> None:
    s = STATS
    _say(f"LBD ({when}): {s['preloads']} preloads (K sum {s['ksum']}), {s['deferred']} deferred passes; deferral "
         f"ended by readiness {s['ready']}, an arrival {s['arrival']}, no decode {s['no_decode']}, a chunked prefill "
         f"{s['chunked']}, a grammar request {s['grammar']}, an abort {s['abandoned']}; resets {s['resets']}; stock "
         f"loads kept by the ring rule {s['ring']}, by state slots {s['state']}, by a failed preload {s['fallback']}; "
         f"loads {_S['loads']}, known done {_S['safe']}, pass {_S['pass']}")


def _fence(event, streams) -> None:
    for stream in streams:
        if stream is not None:
            stream.wait_event(event)


def _runnable(sched, running_batch) -> int:
    """Decodes this pass would run: the running batch less the requests whose step in flight ends them (stock's
    update_running_batch filter, scheduler.py:5143-5160)."""
    if running_batch is None or running_batch.is_empty() or running_batch.is_prefill_only is True:
        return 0
    finishing = getattr(sched, "_reqs_finishing_inflight", None)
    gone = finishing(running_batch) if finishing is not None else []
    return len(running_batch.reqs) - len(gone)


def _grammar_waiting(sched) -> bool:
    gm = getattr(sched, "grammar_manager", None)
    return gm is not None and bool(gm.has_waiting_grammars())


def defer(sched, running_batch) -> bool:
    """Scheduler._should_defer_prefill's part: once per scheduler pass, before stock's decision. True: defer prefill
    in this pass (a lone turn's load is still within its K passes)."""
    _S["pass"] += 1
    now = _S["pass"]
    cov = _S["covered"]
    while cov and cov[0][0] <= now - 2:  # a batch created at cov[0][0] was processed by the end of the next pass
        _S["safe"] = max(_S["safe"], cov.pop(0)[1])
    _S["allow"] = None
    if not ON:
        return False
    if not _S["said"]:
        _S["said"] = True
        _say(f"LBD ON: a lone turn's host load of at least {MIN_TOKENS} tokens starts in its admission with no request; "
             f"the turn waits K = ceil(tokens / {TOK_PER_PASS}) passes (at most {K_MAX}) while others decode, then a "
             "wait for the load's finish event goes on the scheduler and forward streams before its admission")
    queue = sched.waiting_queue
    chunked = getattr(sched, "chunked_req", None) is not None
    grammar = _grammar_waiting(sched)
    running = _runnable(sched, running_batch)
    _S["running"] = running
    lone = len(queue) == 1 and not chunked and not grammar
    p = _S["pending"]
    if p is not None:
        present = any(req.rid == p.rid for req in queue)
        if not present:
            # an abort: the lock goes; the wait is owed to the next pass that runs an admission
            sched.tree_cache.dec_lock_ref(p.node, p.lock)
            _S["owed"] = (p.event, p.index)
            _S["pending"] = None
            STATS["abandoned"] += 1
        elif lone and running and now < p.ready:
            STATS["deferred"] += 1
            return True
        else:
            _fence(p.event, (_current_stream(), getattr(sched, "forward_stream", None)))
            _S["fence"] = max(_S["fence"], p.index)
            sched.tree_cache.dec_lock_ref(p.node, p.lock)  # stock's receipt pins the nodes until the load's ack
            _S["pending"] = None
            why = ("arrival" if len(queue) > 1 else "chunked" if chunked else "grammar" if grammar
                   else "no_decode" if not running else "ready")
            STATS[why] += 1
            return False
    if _S["owed"] is not None and (len(queue) or chunked or grammar):
        event, index = _S["owed"]
        _fence(event, (_current_stream(), getattr(sched, "forward_stream", None)))
        _S["fence"] = max(_S["fence"], index)
        _S["owed"] = None
    if lone and running:
        _S["allow"] = next(iter(queue)).rid
    return False


def may_start(cache, req) -> bool:
    """The cache's init_load_back part, after stock's admission approved `req`: whether its load starts now with no
    request and the turn waits."""
    if _S["allow"] is None or req.rid != _S["allow"]:
        return False
    _S["allow"] = None  # one try a pass
    if (_S["pending"] is not None or _S["owed"] is not None or req.rid in _S["seen"]
            or getattr(req, "session", None) is not None or req.host_hit_length < MIN_TOKENS):
        return False
    if _S["safe"] < _S["loads"]:
        STATS["ring"] += 1
        return False
    slots = getattr(cache.token_to_kv_pool_allocator, "state_slots", None)
    if slots is not None and slots.available_size() + cache.mamba_evictable_size() < 2 + 2 * _S["running"]:
        STATS["state"] += 1
        return False
    return True


def started(req, node, lock, event) -> None:
    """The cache's init_load_back part, once the request-less load is submitted and its node locked."""
    _S["loads"] += 1
    k = max(1, min(K_MAX, -(-req.host_hit_length // TOK_PER_PASS)))
    _S["pending"] = p = Preload(req.rid, node, lock, event, _S["loads"], _S["pass"], k, req.host_hit_length)
    seen = _S["seen"]
    seen[req.rid] = None
    if len(seen) > _SEEN_CAP:
        del seen[next(iter(seen))]
    STATS["preloads"] += 1
    STATS["ksum"] += k
    if STATS["preloads"] == 1:
        _say(f"LBD first preload: {p.tokens} host-hit tokens, K {k}, load {p.index}, pass {p.start}")
    elif STATS["preloads"] % SAY_EVERY == 0:
        _status("running")


def failed() -> None:
    STATS["fallback"] += 1


def on_batch(pid: int) -> None:
    """The cache's ready_to_load_host_cache part, at every batch creation: stock's submission (pid >= 0) is waited on
    by this batch, and so is the newest load a wait was enqueued for; either covers every earlier load."""
    top = 0
    if pid >= 0:
        _S["loads"] += 1
        top = _S["loads"]
    top = max(top, _S["fence"])
    _S["fence"] = 0
    if top:
        _S["covered"].append((_S["pass"], top))


def reset(cache) -> None:
    """The cache's reset: the tree drops every lock with its nodes. A pending preload is dropped. The wait for its load
    is owed to the next admission pass, as after an abort."""
    p = _S["pending"]
    if p is not None:
        _S["owed"] = (p.event, p.index)
        _S["pending"] = None
        STATS["resets"] += 1
    _S["allow"] = None
    if STATS["preloads"]:
        _status("reset")


def candidate(req_tokens_known: bool = False):
    """merge (b9acd + k11): the lone turn this pass's admission would offer a preload to, or None. With
    req_tokens_known, only a turn whose last prefix match already showed at least MIN_TOKENS host-hit tokens."""
    rid = _S["allow"]
    if rid is None or rid in _S["seen"] or _S["pending"] is not None or _S["owed"] is not None:
        return None
    return rid
