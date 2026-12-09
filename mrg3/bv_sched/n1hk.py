"""The tree_cache claim of inkling2mini v76h: lever N1, the window-tail keeper (below, v74w r8c's code), and lever HK,
the host-tier keep (hostkeep.py: a demoted continuation endpoint keeps its host copy, and an unbacked one is copied to
host at eviction instead of dropped), wired into the same single-base subclass.

Lever N1 of inkling2mini v74w: the window-tail keeper, a tree_cache claim that changes eviction order only.

Stock's sliding-window (SWA) sub-pool, 5% of the full pool (227,712 tokens a rank), holds ~168 window tails of
~1,152 tokens. Its eviction walks one LRU over every window, so a session's latest tail, last touched when its turn
finished, goes before the superseded windows other sessions touched since (a consumed tail at its session's
admission, a prompt-end window at its prefill end). A turn whose session paused for more than ~168 other turns then
re-prefills its whole prompt: on slice-163 v2, 164-167 of 1,265 warm L8 turns in stock and v73nj; v74w r2 measured
107 / 105 (the rest are full-pool demotions) and x1.8485 against v73nj's x1.7051.

This cache keeps each session's latest tail out of that walk until no other window is left:
- When a finished request has been released (its own lock is gone), it matches the request's finished key once. The
  match ends where the session's continuation will match (window intact, conv state present), and an SWA-only lock
  there (FULL and MAMBA skipped) covers exactly the window that continuation needs.
- The lock is a lock: admission reads stock's own sizes, so it never counts a kept window as free. (r2-r6 credited
  kept windows to admission on an idle engine; every variant over-promised on some edge: shared prefixes, splits,
  other holders' locks, load-back pins, strict compares. Codex reviews of v75a r2 and v74w r4-r6, 2026-11-29.)
- The keeper's own rows are capped. Each lock's rows (the device window rows of its range when it is taken, the
  range by stock's segment rule: whole nodes up from the anchor until the window is covered) are summed. Taking a
  lock releases the oldest ones while the sum exceeds the window pool less the largest charge one admission makes
  and the most rows its pin can hold, so an idle admission within that bound fits with every soft lock held. The
  charge (prefill_budget.estimate_swa_kv_tokens) is a chunk's rows past the window, the window and a page, plus a
  host restore. The restore and the pin each cover short nodes under one window, then one node of a chunk of rows,
  as a branch insert leaves it (swa.py:357-370, acquire_component_lock). Stock's compare is strict; each paged term
  keeps a row spare. The sum is identical on
  both ranks: it reads the tree's positions and device rows, never stock's free or evictable counts, which a backup
  one rank makes and the other does not skews (unified_radix_cache.py:4315).
- An idle engine never waits on soft locks (r8). When an unlock leaves no request lock outstanding and that lock's
  span read no prefix, checkpointed nothing and released nothing, an admission was just refused with nothing
  running: every soft lock goes at once, and the retry sees all that stock's walk can free, whatever the node sizes.
  (The cap alone assumed no node holds more than a chunk of window rows; a checkpoint that finds no replacement
  state slot leaves a request its rows, and a later finished insert can make a parent of tens of thousands of rows,
  pinned or restored at admission: Codex review of v74w r7.) A successful admission still holds its commit lock
  when its temporary pin unlocks (schedule_policy.py:1918 / :2225), so it never fires; it reads only lock and
  unlock calls, which both ranks make alike whenever their admission decisions agree.
- The session's continuation taking a request lock on that node (lock()) releases it first, so no request lock
  overlaps a soft one. Write-through backups and load-backs lock through inc_lock_ref and leave the soft lock alone
  (r6 released it on any holder, so a one-rank backup split the ranks' keepers: Codex review of v74w r6).
- An eviction that comes up short releases the oldest soft lock and lets stock's walk retry, one session at a time,
  while stock's own stop rule would still evict: a component's target unmet and its quota unspent, an allocation's
  FULL walk running on to its target. Once only latest tails remain they go in the order their sessions last
  finished (LRU by session). The loop is bounded by the number of soft locks and cannot raise on its own.
  Residual: a backup made on one rank only hides its window from that rank's walk, so that rank can come up short
  and release a soft lock the other keeps (stock's own walk diverges there too). Under the cap a short eviction
  needs the running requests' rows (about a window and a page each) plus an outsized node or a load-back pin to
  exceed the reserve at that moment; the slice-163 window model shows no short eviction at L8 or L6.
- A reset (flush) forgets them with the tree.
Every decision reads only the cache calls and the tree core's answers, which both TP ranks see alike; nothing reads
a clock or a random draw. KV content is never touched.

The methods live in one subclass of the runtime cache's type with no other base, and the keeper's state is plain
attributes on the cache object: the validator binds the claim by swapping the object's __class__, which a mixin base
broke (layout differs from UnifiedRadixCache; n1-unit2, 2026-11-29). Track N1 (n1-keeper), 2026-11-29.

Residual risks (Codex reviews of v74w r7 and r8; each: trigger, evidence on frequency, consequence):
- A rank-local backup at a short eviction (r7 #2, r8 #2). Trigger: a write-through backup that succeeds on one TP rank
  and returns 0 on the other (allowed, unified_radix_cache.py:4315) holds a window or leaf there when an eviction comes
  up short, of window rows or of FULL rows (kept SWA tails on leaves keep the FULL walk off their paths); the short
  rank releases its oldest soft lock, the other evicts the backed-up node. Evidence: the slice-163 window model shows
  no short window eviction under the cap at L8 or L6, but FULL shortfalls do happen at L8 (r2's lifetimes released 134
  tails on short evictions; ~106 L8 misses are FULL demotions); no divergence or hang in eight real keeper lifetimes;
  one-rank backup failures are unmeasured. Consequence: the ranks keep different prefixes (a match reads different
  device lengths on the two ranks); stock's own walk diverges in the same state, with a different victim.
- A parked chunk after a stalled Mamba checkpoint (r8 #3). Trigger: a long request's unfinished checkpoints find no
  replacement state slot (mamba.py:1057), so it keeps its window rows until a page is left; available_chunk_tokens()
  returns None and the chunk parks without a pin, so no unlock reaches the idle rule. Evidence: needs state-slot
  exhaustion with soft rows near the cap (the model reaches 126,720 of 127,232 rows at L8; it has no state slots); no
  hang in the real lifetimes. Consequence: with nothing else running the chunk can wait while soft locks hold rows
  that stock would evict.
- A flush on one rank only (r8 #4). Trigger: an unfinished checkpoint gets a replacement state slot on one rank and
  not the other, so only one rank re-locks; the request is then retracted as the last one running with no progress,
  and only the re-locked rank reads an idle refusal. Evidence: needs rank-differing state-slot outcomes, which equal
  allocators give only after another divergence; not observed. Consequence: one rank drops every soft lock.
- The tree sanity check (r7 #3). Trigger: SGLANG_ENABLE_TREE_CACHE_SANITY_CHECK on; a soft lock leaves a node with
  full_lock 0 < SWA_lock 1 (unified_tree_core.py:3469). Evidence: off by default. Consequence: an AssertionError in
  the scheduler's invariant check.
- A refused admission consumes the tail's soft lock (r7 #4). Trigger: the adder's temporary pin or the load-back
  guard's lock is a lock() on the tail; a refusal unlocks it without taking the soft lock back. Evidence: the model
  shows no admission short of headroom. Consequence: performance only; the tail is stock-ordered until the session's
  next turn finishes.
Closed: an idle admission refused forever by a node larger than the cap's bound, pinned or restored (r7 #1; n1-unit10:
r7 refuses every retry, this revision admits on the first retry); a request's own checkpoint read as an idle refusal
(the lock handover inside it: r8 always, r8b for a request with no prefix hit; n1-unit10b, n1-unit11).
"""

from __future__ import annotations

import dataclasses

from bv_sched import haz as hazard
from bv_sched import hostkeep

# stack-k11 (2026-12-03): our levers N1 + HK ported onto the king's tree_cache claim. Our class goes on top of the
# king's TC1 / TC5 class (bv_sched/tcache.py builds it, then calls entry(cache, base=it)). HK_ON False keeps HK's
# hooks stock's (hostkeep.active() reads _hk_state), so one build measures N1 alone (k11-n1) and one both (k11-n1hk).
# Under the king's TC1 the HiCache tiers run write_back, not the write-through HK was designed under: inserts make no
# host copies (HK's skip has nothing left to skip), every eviction copy goes through execute_backup(write_back=True)
# (HK's save path), and keeps still hold demoted continuation endpoints on host. Measure it; do not assume v77's gain.
HK_ON = False

PRINT_EVERY = 512  # soft locks between two stats lines a rank prints


def _rest(params, result):
    """What an eviction asked for and has not freed yet."""
    return dataclasses.replace(
        params,
        num_tokens=max(0, params.num_tokens - result.num_tokens_evicted),
        mamba_num=max(0, params.mamba_num - result.mamba_num_evicted),
        window_num_tokens={k: max(0, v - result.window_num_tokens_evicted.get(k, 0))
                           for k, v in params.window_num_tokens.items()},
    )


def _init(cache) -> None:
    """The keeper's state, as plain attributes of the runtime cache object."""
    from sglang.srt.mem_cache.kv.plan import TREE_TOKEN, TREE_WINDOW
    from sglang.srt.runtime_context import get_schedule

    swa = cache.slot_id(TREE_WINDOW)
    if swa is None:
        raise RuntimeError("inkling2mini lever N1: this cache keeps no sliding-window slot")
    chunk = get_schedule().chunked_prefill_size
    if not chunk or chunk <= 0:
        raise RuntimeError(f"inkling2mini lever N1: chunked prefill size {chunk!r}; the keeper's cap needs a chunk")
    window, page = cache.components[swa].sliding_window_size, cache.page_size
    span = -(-(chunk + window) // page) * page  # short nodes under one window, then one node of a chunk, paged
    cap = cache.token_to_kv_pool_allocator.size_swa - (chunk + page) - 2 * span
    if cap < window + page:
        raise RuntimeError(f"inkling2mini lever N1: window pool {cache.token_to_kv_pool_allocator.size_swa} leaves "
                           f"no room for one tail beside an admission (cap {cap})")
    cache._n1_ct = swa
    cache._n1_full = cache.slot_id(TREE_TOKEN)
    cache._n1_skip = tuple(ct for ct in cache.tree_components if ct != swa)
    cache._n1_window = window
    cache._n1_cap = cap
    cache._n1_total = 0  # the soft locks' rows, summed
    cache._n1_locks = {}  # node id -> [release receipt, rows], oldest first
    cache._n1_pending = {}  # rid -> up_to of a finished request's checkpoint, locked at its release
    cache._n1_live = 0  # request locks outstanding (lock() / unlock())
    cache._n1_progress = 0  # prefix reads, checkpoints and releases so far
    cache._n1_marks = {}  # id(TreeLock) -> _n1_progress when it was taken
    cache._n1_handover = False  # inside stock's checkpoint, which unlocks the request's lock before taking the next
    # soft locks taken, released by their continuation, by a short eviction, by the cap, at an idle refusal
    cache._n1_stats = [0, 0, 0, 0, 0]
    hostkeep.init(cache)
    if not HK_ON:
        cache._hk_state = None  # lever HK off: hostkeep.active() is False, so every HK hook is stock's


def entry(cache, base=None):
    """Return one subclass of `base` (default: the runtime cache's type) carrying lever N1's methods; its state starts
    on the object."""
    base = type(cache) if base is None else base

    class Cache(base):
        # ---- handoffs (each one is progress: a request lock released after one is no refused admission) -------
        def prefix_device_indices(self, req, *args, **kwargs):
            self._n1_progress += 1
            return super().prefix_device_indices(req, *args, **kwargs)

        def checkpoint(self, req, *, up_to, **kwargs):
            # Stock's checkpoint unlocks the request's lock and then locks the node its insert ended on
            # (unified_radix_cache.py:1760 / :1767): no unlock inside it is a refusal. A request with no prefix hit
            # reads no prefix (allocation.py:358), so without this its first checkpoint, as the only request, read as
            # an idle refusal (Codex review of v75a r3).
            self._n1_handover = True
            try:
                super().checkpoint(req, up_to=up_to, **kwargs)
            finally:
                self._n1_handover = False
            # Counted after stock's checkpoint, so the lock it hands over predates this progress, or the request's
            # release would read as an idle refusal (r8 counted it first: n1-unit10).
            self._n1_progress += 1
            if req.finished() and not self.disable:
                self._n1_pending[req.rid] = up_to

        def on_release(self, req, *, checkpointed):
            self._n1_progress += 1
            super().on_release(req, checkpointed=checkpointed)
            up_to = self._n1_pending.pop(req.rid, None)
            if checkpointed and up_to is not None and not self.disable:
                self._n1_keep(req, up_to)

        def reset(self):
            # Stock's constructor resets before entry runs; the tree's reset drops every lock with its nodes.
            if hasattr(self, "_n1_locks"):
                if self._n1_stats[0]:
                    self._n1_print("reset")
                self._n1_locks.clear()
                self._n1_pending.clear()
                self._n1_marks.clear()
                self._n1_total = self._n1_live = 0
            if hasattr(self, "_hk_keeps"):
                hostkeep.reset(self)
            return super().reset()

        # ---- the soft lock ------------------------------------------------------------------------------------
        def _n1_keep(self, req, up_to: int) -> None:
            """Lock the window the finished request's continuation will match, SWA only, then hold the cap."""
            from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
            from sglang.srt.mem_cache.radix_cache import RadixKey

            core = self.tree_core
            key = RadixKey(req.full_untruncated_fill_ids[:up_to], req.extra_key, is_bigram=core.is_eagle,
                           cache_salt=req.cache_salt)
            # touch_prefix's walk: it ends at the deepest node with an intact window and a conv state.
            result = core.match_prefix(MatchPrefixParams(key=key))
            self._apply_cache_actions(result.cache_actions)
            node = result.last_device_node
            if result.device_prefix_len <= 0 or node in self._n1_locks or core.is_root(node):
                return
            rows = self._n1_rows(node)
            self._n1_locks[node] = [core.inc_lock_ref(node, self._n1_skip).to_dec_params(), rows]
            self._n1_total += rows
            self._n1_stats[0] += 1
            while self._n1_locks and self._n1_total > self._n1_cap:
                self._n1_release(next(iter(self._n1_locks)))
                self._n1_stats[3] += 1
            if self._n1_stats[0] % PRINT_EVERY == 0:
                self._n1_print("running")

        def _n1_rows(self, node) -> int:
            """The device window rows a lock taken at ``node`` covers: stock's segment rule, whole nodes up from the
            anchor until the window's positions are covered (swa.py acquire_component_lock)."""
            core, covered, rows = self.tree_core, 0, 0
            for info in reversed(core.collect_path_info([node])[0]):
                value = core.get_component_device_value(info.node_id, self._n1_ct)
                if value is not None:
                    rows += len(value)
                covered += info.path_end - info.path_start
                if covered >= self._n1_window:
                    break
            return rows

        def _n1_release(self, node) -> None:
            receipt, rows = self._n1_locks.pop(node)
            self.tree_core.dec_lock_ref(node, receipt)
            self._n1_total -= rows

        def _n1_print(self, when: str) -> None:
            taken, consumed, short, capped, idle = self._n1_stats
            print(f"inkling2mini lever N1 ({when}): {taken} tails kept, {consumed} released by their continuation, "
                  f"{short} released by a short eviction, {capped} released by the cap, {idle} released at an idle "
                  f"refusal, {len(self._n1_locks)} held ({self._n1_total} of {self._n1_cap} rows)", flush=True)

        def lock(self, node_id, skip_lock_components=()):
            hostkeep.on_lock(self, node_id)  # a kept endpoint back on the device (lever HK)
            # The continuation's request lock takes the window over: release first, so no request lock overlaps a
            # soft one. A lock that leaves the window out takes nothing over.
            if node_id in self._n1_locks and self._n1_ct not in tuple(skip_lock_components):
                self._n1_release(node_id)
                self._n1_stats[1] += 1
            got = super().lock(node_id, skip_lock_components)
            if got is not None:
                self._n1_live += 1
                self._n1_marks[id(got)] = self._n1_progress
            return got

        def unlock(self, lock):
            super().unlock(lock)
            mark = None if lock is None else self._n1_marks.pop(id(lock), None)
            if mark is None:
                return
            self._n1_live -= 1
            if self._n1_live == 0 and not self._n1_handover and mark == self._n1_progress and self._n1_locks:
                # Nothing runs and this lock's span made no progress: an idle engine just refused an admission. Every
                # soft lock goes, so the retry sees everything stock's walk can free (Codex review of v74w r7).
                self._n1_stats[4] += len(self._n1_locks)
                while self._n1_locks:
                    self._n1_release(next(iter(self._n1_locks)))

        # ---- eviction -----------------------------------------------------------------------------------------
        def _evict(self, params, *, demand=None, satisfied=None):
            with hazard.request(self, params, satisfied):  # k11-haz: one steering decision for every pass
                result = super()._evict(params, demand=demand, satisfied=satisfied)
                # Each pass releases one soft lock, oldest first, so the loop ends within len(self._n1_locks) passes.
                while self._n1_locks and self._n1_short(params, demand, satisfied, result):
                    self._n1_release(hazard.n1_next(self, params, demand, satisfied, result))  # k11-haz
                    self._n1_stats[2] += 1
                    result.add(super()._evict(self._n1_rest(params, demand, result), demand=demand,
                                              satisfied=satisfied))
            return result

        def _n1_short(self, params, demand, satisfied, result) -> bool:
            """Whether stock's own stop rule would still evict for this call on a component a soft lock holds back
            (its window, or the full path it pins): each walk runs until its target holds or its quota is spent, an
            allocation's FULL walk on to its target. Quotas are upper bounds (stock's evict_until contract)."""
            if satisfied is not None and satisfied():
                return False
            asked = {self._n1_full: (params.num_tokens, result.num_tokens_evicted)}
            for name, n in params.window_num_tokens.items():
                asked[self.window_slot_of(name)] = (n, result.window_num_tokens_evicted.get(name, 0))
            for ct, (want, freed) in asked.items():
                if want <= 0:
                    continue
                if satisfied is None and demand is not None and ct in demand:
                    if self._pool_available(ct) >= demand[ct]:
                        continue
                    if ct == self._n1_full:
                        return True
                if freed < want:
                    return True
            return False

        def _n1_rest(self, params, demand, result):
            """The retry's request: what is left, an allocation's unmet FULL walk kept running to its target."""
            rest = _rest(params, result)
            full = self._n1_full
            if (demand is not None and full in demand and params.num_tokens > 0 and rest.num_tokens == 0
                    and self._pool_available(full) < demand[full]):
                rest = dataclasses.replace(rest, num_tokens=params.num_tokens)
            return rest

        # ---- lever HK: the host-tier keep (hostkeep.py) -------------------------------------------------------
        def match_prefix(self, params):
            return hostkeep.price_match(self, super().match_prefix(params))

        def _evict_device_leaf(self, node_id, tracker):
            return hostkeep.evict_device_leaf(self, super()._evict_device_leaf, node_id, tracker)

        def _demote(self, node_id, tracker):
            hostkeep.demote(self, super()._demote, node_id, tracker)

        def _execute_and_commit_kv_backup(self, action, write_back=False):
            return hostkeep.execute_backup(self, super()._execute_and_commit_kv_backup, action, write_back)

        def _write_back_batch_tokens(self, ct, request_cnt, tracker, demand, satisfied):
            return hostkeep.batch_tokens(self, super()._write_back_batch_tokens, ct, request_cnt, tracker, demand,
                                         satisfied)

        def evict_host(self, num_tokens, component_type=None):
            # stock's default is the FULL slot (BASE_COMPONENT_TYPE), which is the tree's token slot
            ct = self._n1_full if component_type is None else component_type
            return hostkeep.evict_host(self, super().evict_host, num_tokens, ct)

    Cache.__module__ = base.__module__
    Cache.__qualname__ = base.__qualname__
    _init(cache)
    return Cache
