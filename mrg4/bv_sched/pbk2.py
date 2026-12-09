"""k11-pb2: the broader pre-backup. The device FULL pool's next eviction victims are copied to host ahead of their
eviction, at the scheduler pass after an eviction, so stock's next eviction walk finds them on host and demotes them
without its blocking copy wait.

A CACHE POLICY (which copies are made when; the user's OK of 2026-12-04, "confirm broader version of pre-backup").
Outputs stay exact: stock's own backup and eviction code. No eviction walk starts with a copy of this lever in flight,
so its pins never make a walk skip a victim; a walk takes the king's victims as long as the tree it walks is the
king's (see below for what the pins can change meanwhile).

The cost it aims at. Under TC1 (write_back) a victim with no host copy is copied when the walk takes it, and the walk
waits for the copy on the scheduler thread (unified_radix_cache._demote_backed_up -> writing_check(write_back=True)).
The copy queues behind the forward in flight (the write fence), so the scheduler cannot prepare the next batch while
that forward runs, and the GPU then runs the copy alone. The king's load-8 window (k11-probe, sd163-k11probea): 214
such waits, 7.68 s, 4.75M FULL tokens copied in 2.02 s; load 6 evicts nothing.

What this does.
- When. At the top of a scheduler pass (check_hicache_events, after stock's poll has landed the copies every rank
  has finished), once a FULL eviction has happened since the last plan (the load's first eviction arms it: load 6
  never evicts, so it never copies there), while no copy of this lever is still in flight. A copy issued there runs
  behind the forward then in flight and beside the next one; the eviction it serves is usually many passes later.
- Which. Stock's own FULL walk is started and asked for its next victims without evicting any (it selects a leaf and
  the controller evicts it; here the controller does not), oldest first, until PB_DEPTH FULL tokens of victims are
  counted: each victim with its path up to the first ancestor that keeps another child (the walk takes a demoted
  leaf's parent next when nothing else holds it). Under lever N1 (a window-tail keeper with soft locks, when the cache
  has one) the sessions it keeps follow, oldest first, in the order its short-eviction loop releases them. Every
  maximal run of those nodes with no FULL host copy is copied, root side first, until PB_BUDGET FULL tokens this pass.
  The plan predicts from the tree of that pass: the later walk may rank a parent that became a leaf among the other
  leaves, and host pressure may reclaim a landed copy before its victim is taken (counted below). The choice is one
  function, walk_victims (the victim seam): a build whose evictions take another order passes its own to attach
  (victims=...), and the lever copies the victims it names; walk_victims states the contract.
- How. Stock's write-through backup of the run (_execute_and_commit_kv_backup, write-through form): host slots, the
  commit, a lock on each node while its copy is in flight, the pending mark and stock's ack. One submission per run.
- No walk meets a pinned victim. A node whose copy is in flight is locked, so a walk would skip it and take a younger
  victim; every eviction (_evict: evict, evict_for_alloc, evict_until, the component walks; every stock device walk
  starts inside it, unified_radix_cache.py:1291) first lands the copies in flight with stock's blocking wait, which
  stock's eviction runs at its end anyway, at a point every rank reaches alike. What the pins can change while a copy
  is in flight (a pass or two after a refill), and through that the tree later walks: the evictable sizes admission
  reads, and the windows the bundle's TC5 sweep (core calls outside _evict) may free in that pass. On the king's
  replayed load-8 windows the FULL victims came out identical in order (stack-k11/agents/tcache/reach_pb2.py).
- Rank agreement. Decisions read the tree, the soft-lock order, counters, the host pools' free slots and the write
  records, which change only at the copies' submission, at stock's agreed landing count (_sync_hicache_ready_counts:
  the MIN of every rank's finished prefix) and at stock's blocking wait. No clock and no copy's completion is read.
  These are equal on every rank as long as the ranks enter cache operations with the same tree, locks and queues,
  the premise the king's own eviction copies already rest on (stock's walk diverges itself when a backup fails on one
  rank only: unified_radix_cache.py:1323-1336, 4315-4317). Every decision, and the free slots of the host pools,
  fold into a value that rides stock's own per-pass rank exchange (_hicache_sync_digest, asserted equal on every rank
  in _sync_hicache_ready_counts before the pass's landing and refill): the free counts a refill reads have just been
  agreed (the agreed landing allocates and frees no host slot), and host allocation succeeds or fails by count. The
  fold is a checksum: a split is caught only when both ranks reach a later exchange with different folded values,
  and the admission of the pass where it arose runs before that.
- Pending overlap. A run's window transfer can cover ancestors and mark them pending under its ack; a node already
  pending under another ack must not get a write of its own (unified_tree_core.py:3119-3126). A victim's runs are
  copied root side first (an ancestor's own write then stops a lower run's window walk at it: swa.py:151-156), and a
  run that holds a node already covered by a write in flight waits for a later pass.
- Host room. A run starts only while the host window and state pools have PB_AUX_WINDOW rows and PB_AUX_STATES slots
  free (a threshold checked before each run; inside a run stock's allocation may still reclaim side-pool entries by
  its own rules). FULL host room is taken as stock's eviction copy takes it (host duplicates first). A victim whose
  early copy is reclaimed before its eviction is counted; at the PB_CHURN_MAX-th such victim of a load the lever stops
  until the next flush.
- Preconditions: an L2-only host tier (no storage tier, no pipeline stages), checked at attach; a runtime storage
  attach (attach_storage_backend) is refused while the lever is installed.
"""

PB_ON = True
PB_DEPTH = 98304  # FULL tokens of the walk's next victims kept on host ahead of it
PB_BUDGET = 49152  # a pass starts no further run once this many FULL tokens are queued (its first run may exceed it)
PB_MAX_VICTIMS = 16  # victims read a plan
PB_CHURN_MAX = 4  # copied victims of a load that reach the walk without their host copy before the lever stops
PB_AUX_WINDOW = 16384  # free host window rows and
PB_AUX_STATES = 64  # free host state slots a run needs to start (a threshold: stock may still reclaim inside the run)
PRINT_EVERY = 64  # copies between two stats lines a rank prints

_NEED_CORE = ("evict_device_start", "evict_device_next_node", "evict_device_end", "collect_path_info", "is_backuped")
_NEED_CACHE = ("_execute_and_commit_kv_backup", "flush_pending_backups", "writing_check", "ongoing_write_through",
               "_apply_eviction_result", "slot_id", "tree_components", "_evict", "check_hicache_events")


def chain_of(core, node):
    """The node and its ancestors up to the first that keeps another child, node first, with each node's FULL tokens
    (the walk takes a demoted leaf's parent next when nothing else holds it)."""
    chain, sizes = [], []
    for info in reversed(core.collect_path_info([node])[0]):
        if chain and info.num_children != 1:
            break
        chain.append(info.node_id)
        sizes.append(info.full_value_len or 0)
    return chain, sizes


def walk_victims(cache, core, full, depth, limit):
    """The victim seam: the FULL victims the next evictions take, in their order, each as its chain_of pair, until
    `depth` FULL tokens or `limit` victims are counted; the lever copies the runs of these chains with no host copy.
    Here stock's LRU walk, started and asked for its next victims without evicting any, then the sessions lever N1
    keeps (its soft locks keep the walk off them), oldest first, in the order its short-eviction loop releases them.

    A build whose evictions take another order (lever HAZ) passes its own function of this signature to attach
    (victims=...), under this contract (Codex review r5):
    - Every rank returns the same ordered, nonempty chains with the same sizes, built with that order's own
      eligibility, tie-breaks and N1 release order from what every rank holds alike (tree, locks, logical counters;
      no clock, no copy's completion). The per-pass rank check folds the copies and stop decisions made from the
      chains, not the chains: a split among victims already on host, or past the pass's budget, would go unseen.
    - It reads only: nothing evicted, no walk left open; locks, LRU order, learned state and walk state as found.
    - It predicts: the order may move between the plan and the eviction; a victim copied and not taken is waste.
    - The build attaches that lever's _evict wrapper, if it has one, before this lever (attach wraps what attrs
      holds), so this lever's _evict lands its copies before that lever reads eligibility, takes locks, touches the
      LRU order or starts a walk. Every stock eviction ends by landing every copy in flight
      (unified_radix_cache.py:1057-1061) and this lever copies only at a pass top, so a retry inside one _evict call
      (N1's short-eviction loop) starts with none of its copies in flight.
    - Its FULL evictions go through self._evict_device_leaf or self._demote, as stock's walk's do: they re-arm the
      plan and keep the copy bookkeeping. TC5's direct window sweep stays outside the no-pinned-victim guarantee."""
    victims, seen = [], set()
    tracker = {c: 0 for c in cache.tree_components}
    core.evict_device_start(full, depth)
    try:
        while tracker[full] < depth and len(victims) < limit:
            step = core.evict_device_next_node(full, tracker)
            cache._apply_eviction_result(step)  # a FULL selection frees nothing; the step is consumed as stock does
            leaf = step.node_id
            if leaf is None:
                break
            chain, sizes = chain_of(core, leaf)
            tracker[full] += max(sum(sizes), 1)
            victims.append((chain, sizes))
            seen.update(chain)
    finally:
        core.evict_device_end(full)
    kept = getattr(cache, "_n1_locks", None)  # N1's soft locks, oldest first: its short-eviction loop's order
    if kept:
        for node in list(kept):
            if tracker[full] >= depth or len(victims) >= limit:
                break
            if node in seen:
                continue
            chain, sizes = chain_of(core, node)
            tracker[full] += max(sum(sizes), 1)
            victims.append((chain, sizes))
            seen.update(chain)
    return victims


def attach(cache, cls, attrs, say, victims=walk_victims):
    """Add the lever's methods to the claim's class attributes; without a write-back host tier it stays off. `victims`
    is the victim seam (walk_victims' signature and contract)."""
    if not PB_ON:
        say("PB2 off: stock eviction copies")
        return None
    cc = getattr(cache, "cache_controller", None)
    core = getattr(cache, "tree_core", None)
    if (cc is None or getattr(cc, "write_policy", None) != "write_back" or core is None
            or getattr(cache, "host_memory_mode", "cache") != "cache" or getattr(cache, "buffer_pipeline", None) is not None
            or getattr(cache, "linker", None) is not None or not hasattr(cc, "write_queue")
            or not all(hasattr(core, a) for a in _NEED_CORE) or not all(hasattr(cache, a) for a in _NEED_CACHE)):
        say("PB2: no write-back host tier of the expected shape on this engine; stock eviction copies kept")
        return None
    if (getattr(cache, "enable_storage", False) or getattr(cc, "enable_storage", False)
            or getattr(cache, "pp_size", 1) != 1):
        # A storage tier (L3) allocates, evicts and frees host slots in the poll after the rank exchange, and pipeline
        # stages relay that exchange: the free counts a refill reads would no longer be the agreed ones (Codex r3).
        say("PB2: a storage tier or pipeline stages ride this host tier; stock eviction copies kept")
        return None
    from sglang.srt.mem_cache.kv.plan import TREE_STATE, TREE_TOKEN, TREE_WINDOW
    from sglang.srt.mem_cache.unified_cache.cache_action import BackupKV

    full = cache.slot_id(TREE_TOKEN)
    if full is None:
        say("PB2: this tree keeps no token slot; stock eviction copies kept")
        return None
    aux = []  # (host pool, free slots a plan needs)
    rooms = [cc.mem_pool_host]  # the host pools whose free slots go into the per-pass rank check
    ct = cache.slot_id(TREE_WINDOW)
    pool = None if ct is None else getattr(cache.components[ct], "_swa_kv_pool_host", None)
    if pool is not None:
        aux.append((pool, PB_AUX_WINDOW))
        rooms.append(pool)
    ct = cache.slot_id(TREE_STATE)
    pool = None if ct is None else getattr(cache.components[ct], "_mamba_pool_host", None)
    if pool is not None:
        aux.append((pool, PB_AUX_STATES))
        rooms.append(pool)
    rank = 0
    try:
        if getattr(cache, "tp_group", None) is not None:
            import torch.distributed as dist

            rank = int(dist.get_rank(group=cache.tp_group))
    except Exception:
        rank = -1
    stock_check = attrs.get("check_hicache_events") or getattr(cls, "check_hicache_events", None)
    stock_evict = attrs.get("_evict") or getattr(cls, "_evict", None)
    stock_leaf = attrs.get("_evict_device_leaf") or getattr(cls, "_evict_device_leaf", None)
    stock_demote = attrs.get("_demote") or getattr(cls, "_demote", None)
    stock_reset = attrs.get("reset") or getattr(cls, "reset", None)
    stock_digest = attrs.get("_hicache_sync_digest") or getattr(cls, "_hicache_sync_digest", None)
    if stock_digest is None:
        say("PB2: this cache has no per-pass rank check to carry its decisions; stock eviction copies kept")
        return None
    # plans, victims read (of them kept by N1), victims wholly on host already, copies issued, their nodes, their FULL
    # tokens, copies that found no host room, plans skipped (host window / state pools near full), passes skipped with
    # a copy still in flight, evictions that first landed copies in flight; at eviction: FULL victims on host, FULL
    # victims the walk copied (of them after losing this lever's copy)
    S = dict(plans=0, victims=0, soft=0, ready=0, copies=0, nodes=0, tokens=0, short=0, aux_short=0, overlap=0, busy=0,
             a1wait=0, landed=0, hit=0, miss=0, churn=0, digest=0)
    st = dict(dirty=False, more=False)  # an eviction since the last plan; the last plan stopped at its budget
    off = []  # ["churn"] while the lever has stopped itself until the next flush
    copied = set()  # nodes this lever copied that the walk has not taken yet
    load = [0]  # this load's churned copies

    def note(*vals):
        h = S["digest"]
        for v in vals:
            h = ((h ^ (int(v) & 0xFFFFFFFFFFFFFFFF)) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
        S["digest"] = h

    def report(when):
        print(f"[bv_pb2] r{rank} ({when}): {S['plans']} plans, {S['victims']} victims read ({S['soft']} kept by N1), "
              f"{S['ready']} on host already, {S['copies']} copies issued ({S['nodes']} nodes, {S['tokens']} FULL "
              f"tokens), {S['short']} found no host room, {S['aux_short']} stops for host window / state room, "
              f"{S['overlap']} runs deferred (a node pending under another write), {S['busy']} passes with a copy "
              f"still in flight, {S['a1wait']} passes waiting for A1's exchange, {S['landed']} evictions first landed "
              f"copies in flight; at eviction {S['hit']} FULL victims were on host, {S['miss']} were copied by the walk "
              f"({S['churn']} after losing this lever's copy); {'OFF' if off else 'on'}; digest {S['digest']:016x}",
              flush=True)

    def plan(self, core):
        """The victims the seam names, cut into the runs to copy. Reads only: nothing is evicted."""
        n1 = getattr(self, "_n1_locks", None) or ()
        runs = []  # (nodes root side first, their FULL tokens); a victim's runs root side first
        for chain, sizes in victims(self, core, full, PB_DEPTH, PB_MAX_VICTIMS):
            S["victims"] += 1
            if chain[0] in n1:
                S["soft"] += 1
            mine, run, tok = [], [], 0
            for node, size in zip(chain, sizes):  # leaf first
                if not core.is_backuped(node):
                    run.append(node)
                    tok += size
                    continue
                if run:
                    mine.append((run[::-1], tok))
                    run, tok = [], 0
            if run:
                mine.append((run[::-1], tok))
            if not mine:
                S["ready"] += 1
            runs.extend(mine[::-1])  # the run nearest the root first
        return runs

    def aux_short():
        for pool, need in aux:
            if pool.available_size() < need:
                return True
        return False

    def refill(self):
        S["plans"] += 1
        st["dirty"] = st["more"] = False
        if aux_short():
            S["aux_short"] += 1
            note(7)
            return
        core, cc = self.tree_core, self.cache_controller
        # An unexpected error in the plan propagates (the validator receipts it as the candidate's): a lever that
        # switched itself off on one rank would let that rank admit work against different pins (Codex r3).
        runs = plan(self, core)
        spent = 0
        for run, tok in runs:
            if spent and spent + tok > PB_BUDGET:
                st["more"] = True  # the rest at a later pass
                note(9, run[0])
                break
            covered = set()
            for rec in self.ongoing_write_through.values():
                covered.update(rec.publish_node_ids)
            if covered.intersection(run):
                # A window transfer of this refill covers a node of this run (it is pending under that write): copy
                # the run at a later pass, once that write has landed.
                st["more"] = True
                S["overlap"] += 1
                note(10, run[0])
                break
            if aux_short():
                S["aux_short"] += 1
                note(11, run[0])
                break
            written = self._execute_and_commit_kv_backup(BackupKV(node_ids=list(run)))
            queued = 0
            for op in cc.write_queue:
                queued += len(op.device_indices)
            self.flush_pending_backups()  # one submission, one ack a run
            note(12, written, queued, *run)
            if queued:
                spent += queued
                S["copies"] += 1
                S["nodes"] += len(run)
                S["tokens"] += queued
                for n in run:
                    if core.is_backuped(n):
                        copied.add(n)
                if S["copies"] % PRINT_EVERY == 0:
                    report("running")
            if not written:
                S["short"] += 1  # no host room for it: the walk copies it as the king does
                break

    def check_hicache_events(self, *args, **kwargs):
        out = stock_check(self, *args, **kwargs)
        if (st["dirty"] or st["more"]) and not off and not self.disable:
            if self.ongoing_write_through or self.cache_controller.write_queue:
                # A copy of this lever is still in flight (stock lands only what every rank has finished): plan at a
                # later pass, so no pass waits for it here.
                S["busy"] += 1
                note(13)
            elif not getattr(self, "_a1_agreed", True):
                # A1 (tcache.SYNC_EVERY): this pass ran no rank exchange, so the free counts a refill reads were not just
                # agreed (the digest rides only the exchange): plan at the next exchange pass. The skip depends on the
                # step count alone, so both ranks take it alike.
                S["a1wait"] += 1
                note(15)
            else:
                refill(self)
        return out

    def _hicache_sync_digest(self):
        # Stock's per-pass rank check (asserted equal on every rank in _sync_hicache_ready_counts, before this pass's
        # landing and refill): stock's own value, every decision of this lever so far, and the free slots of the host
        # pools this lever's room checks and copies read, hashed to 42 bits (stock's value is 42 bits too: the reduce
        # needs the value and its negation in int64). A refill thus reads free counts the ranks have just agreed on,
        # and a copy's outcome (an allocation succeeds or not by count) follows from them.
        h = 0xCBF29CE484222325
        for v in (stock_digest(self), S["digest"], *(p.available_size() for p in rooms)):
            h = ((h ^ (int(v) & 0xFFFFFFFFFFFFFFFF)) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
        return h & 0x3FFFFFFFFFF

    def _evict(self, params, *args, **kwargs):
        if self.ongoing_write_through:
            # Copies in flight hold locks on their nodes: land them first, so the walk does not skip them for younger
            # victims (they are on host now and demote without a copy).
            S["landed"] += 1
            self.writing_check(write_back=True)
        return stock_evict(self, params, *args, **kwargs)

    def _evict_device_leaf(self, node_id, tracker):
        out = stock_leaf(self, node_id, tracker)
        st["dirty"] = True
        S["miss" if out is not None else "hit"] += 1
        if node_id in copied:
            copied.discard(node_id)
            if out is not None:
                # Its host copy was reclaimed before the walk came: the host tier is short of room and of stale
                # duplicates, where early copies only churn. Stop until the next flush (a count, alike on both ranks).
                S["churn"] += 1
                load[0] += 1
                note(1, node_id)
                if load[0] >= PB_CHURN_MAX and not off:
                    off.append("churn")
                    say(f"PB2 off until the next flush: {load[0]} of its copies were reclaimed before their eviction "
                        f"(host tier short); stock's eviction copies from here on")
        return out

    def _demote(self, node_id, tracker):
        # A victim queued behind a batch's copy, or a parent the walk takes after its children, is demoted here.
        copied.discard(node_id)
        st["dirty"] = True
        return stock_demote(self, node_id, tracker)

    def reset(self):
        if S["plans"] or S["hit"] or S["miss"]:
            report("reset")
        copied.clear()
        load[0] = 0
        st["dirty"] = st["more"] = False
        note(14)
        if off == ["churn"]:
            del off[:]
        try:
            flying = bool(self.ongoing_write_through)
        except Exception:  # stock's constructor resets before these exist
            flying = False
        if flying:
            self.writing_check(write_back=True)  # no copy outlives the tree it was read from
        return stock_reset(self)

    def attach_storage_backend(self, *args, **kwargs):
        # A storage tier changes host free counts in the poll after the rank exchange, which the refill reads: refused
        # while this lever is installed, with stock's own refusal shape (no side effects; Codex r4).
        return (False, "the tree cache's pre-backup lever (PB2) is installed: it needs an L2-only host tier")

    attrs["check_hicache_events"] = check_hicache_events
    attrs["_hicache_sync_digest"] = _hicache_sync_digest
    attrs["attach_storage_backend"] = attach_storage_backend
    attrs["_evict"] = _evict
    if stock_leaf is not None:
        attrs["_evict_device_leaf"] = _evict_device_leaf
    if stock_demote is not None:
        attrs["_demote"] = _demote
    if stock_reset is not None:
        attrs["reset"] = reset
    say(f"PB2 pre-backup ON: at the scheduler pass after an eviction, the next FULL victims (up to {PB_DEPTH} tokens; "
        f"a pass starts no further run once {PB_BUDGET} are queued) are copied to host ahead of their eviction")
    return S
