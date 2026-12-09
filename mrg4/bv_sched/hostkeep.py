"""Lever HK of inkling2mini v76h: the host-tier keep, inside the tree_cache claim (cache.py wires it in).

At hicache_ratio 1 each HiCache host pool is its device pool's size plus a page, and write-through (threshold 1) backs
up every inserted node, so the host holds a mirror of the device-resident content. Host eviction can take only
host-only entries, which are exactly the sessions the device FULL pool demoted: their FULL host leaves, their window
segments and their conv states. Every later insert's backup evicts them, so a session pushed off the GPU comes back to
nothing cached and re-prefills its whole prompt. On slice-163 v2 this is ~106 of v75b's L8 warm turns; no L6 session
is demoted. With room on host, stock's own load-back serves such a session, FULL path, window and state included (the
image's cache and Rust core on CPU, host-keep/cpu/repro_a.py).

What this keeps:
- Keep. A node demoted while it holds its path's device conv state is a continuation endpoint: the checkpoint level
  keeps one state per path, at the path's latest checkpoint. After the demotion it gets a host lock
  (inc_host_lock_ref), which covers its FULL host leaf, its window segment (whole nodes up from it until the window is
  covered) and its state. Stock's host eviction skips locked entries. An insert's write-through backup that then
  finds no other room fails, as stock lets a backup fail, and that node stays on the device unbacked.
- Save. When the eviction walk takes an unbacked leaf that holds its path's state, the leaf is copied to host before
  its device copy goes, instead of being dropped. The copy is write-through's own chain (the unbacked ancestors first,
  so a backed-up node's parent stays backed up, an invariant the tree core's sanity check enforces and stock's
  unbacked-leaf delete relies on). It runs through stock's write-back branch of the walk: copy, queue, wait, demote,
  one victim at a time (no batch: under write-through a queued child keeps its parent out of the walk, which only
  write-back mode allows), and the demote takes the keep. A stateless unbacked leaf (a dead branch, a page past an
  endpoint) is dropped as stock drops it: no match can end at a node without a state. If the copy fails part-way,
  the ancestors it backed up hold copies in flight and no lock, so the in-flight writes are landed before the walk
  can pick one.
- Room. Only inside a save copy may host eviction release keeps, oldest first, one at a time, until the copy fits.
  Releasing frees nothing by itself; it hands that session back to stock's host LRU. A copy that does not fit even
  then fails, and stock's walk drops the leaf (an ordinary miss, as in stock).
- Release. A request lock on a kept node whose FULL device copy is back (the session returned and its load-back
  committed) releases the keep; a reset forgets the keeps with the tree.
- Skip (v76h r5; v78w: from the start of every load, the user's ruling of 2026-11-30, "skip-all"). A write-through
  backup does not make new FULL host copies, kept sessions or not: a copy of a device-resident node cannot be freed
  again (write-through has no stock way to drop a resident node's host copy), and the copies write-through made
  before a load's first keep (v77 r3: 4.49M tokens, the whole host pool) were what left kept sessions no room, the
  cause of every remaining L8 miss (miss-r5's CPU replay of the image's cache on v77 r3's six timelines). A session
  is copied to host only when the GPU demotes it, by the save below. The chain runs as stock's up to its first
  node whose FULL is not on host yet (an incremental backup: a new checkpoint's state, window rows of a node already
  backed up), and stops there exactly as a backup stops when that node finds no host room. So nothing is half backed,
  a backed-up node's parent stays backed up, a FULL-backed endpoint still gets its state and window on host for its
  keep (Codex review of v76h r4: skipping those lost an endpoint at its demotion), and the walk later saves an
  unbacked endpoint (above) or drops a stateless node as stock drops it. The rule reads only the keep set and the
  tree's backed-up marks, which both TP ranks hold alike. Write-back copies (the saves) are never skipped. Load 6
  demotes nothing, so there nothing is copied to host at all.
- Evidence lines (v78w). Every decision (keep, release, save outcome, skip) folds into a 64-bit digest that the stats
  line prints, so the two TP ranks' lines show at once whether they decided alike on every demotion (a save that
  fails on one rank only changes that rank's digest). The line prints every PRINT_EVERY keeps, every SKIP_PRINT_EVERY
  skipped backups (so a load with no keep prints too) and at every reset, keeps or not; a failed save prints its own
  line at once (Codex review of v78w r1: a split after the last line, or in a load with no keep, went unreported).
  Each successful save's wall time, from its copy's submission to its demote after the walk's wait, is summed and its
  maximum kept (a failed save's drain is not in it). That clock is rank-local, so it prints on its own line ("save
  wall time"), and the decision lines carry the TP rank, so a job compares the two ranks' ordered decision lines with
  the tag removed (Codex reviews of v78w r2 / r3).
Every decision reads the cache's calls, the tree core's answers and the host pools' slot counts. Both TP ranks see
these alike as long as their host operations agree. No decision reads a clock, and no KV byte is touched: the bytes
travel through stock's own backup and load-back copies, which the validator's hybrid state audit checks on host hits.

Measured model (host-keep/cpu/host_sim.py on the v75b lifetimes' real timelines): the keep serves 79-84 of 105-108
demoted L8 returns from host. The rest stay lost because write-through never frees a device-resident node's host copy
(a load-back leaves one too), so mirrors hold 3.3-3.9M of the host's 4.56M tokens and kept copies peak near 1.4M.
Per L8 window: 3.8-3.9M tokens loaded back, 0.85-0.87M copied at demotion. With the skip (host_sim policy "skip",
cpu/price_policies.py): 85-89 served, 18-19 still lost; 4.06-4.24M loaded back, 0.94-0.97M copied at demotion, 2.3M
tokens of insert backups not made. Track host-keep, 2026-11-29.

Residual risks (each: trigger; evidence; consequence). From the Codex design review and the reviews of v76h r1 / r2:
- State slots at a host hit (stock's own). Trigger: a load takes the request's working slot and restores the checkpoint
  into a second; SWAPrefillBudget's state_slots_fit admits regardless. Evidence: ~2,300 state slots against at most
  ~190 in use at load 8 (115-163 path states, 3 slots a request). Consequence: StateSlotsExhausted under exhaustion.
- A backup that fails on one TP rank only. Trigger: a host allocation that succeeds on one rank and not the other
  (stock tolerates a backup returning 0 on a subset of ranks). Evidence: equal host pools and equal calls allocate
  alike; not observed. Consequence: one rank saves (and drains its in-flight writes without a collective, as stock's
  write-back mode does) while the other demotes or drops, so keeps and later matches differ by rank, as stock's own
  backups would then diverge.
- A keep whose window later breaks. Trigger: a node above a kept endpoint whose window rows live only on the device
  loses them to a device eviction. Evidence: write-through and the save copy back those rows up whenever host room
  allows. Consequence: performance only: no match can end there, and the keep holds its host room until a save
  releases it, oldest first.
- A save copy is synchronous. Trigger: an unbacked endpoint taken by an eviction. Evidence: ~0.86M tokens of FULL KV
  plus their windows a slice-163 window in the model, ~1 s of copies. Consequence: the scheduler waits for the copy
  and for any in-flight write-through before the demote, as stock's write-back mode waits.
- Mirrors cap the kept capacity. Trigger: mirrors made before the first keep, and load-back leftovers (a load leaves
  its host copy, and write-through has no stock-safe way to drop a resident node's host copy: the only routine that
  frees one is write-back's duplicate reclaim, which frees parents first and only the FULL layer, so on a
  write-through tree it breaks the sanity check: host-keep/cpu/dup_probe.py). Evidence: 18-19 of ~106 demoted L8
  returns still miss in the model with the skip. Consequence: performance only.
- Skipped backups move copies to eviction time. Trigger: a session whose inserts were skipped is demoted. Evidence:
  0.94-0.97M tokens a window copied at demotion with the skip (0.85-0.87M without), ~0.4-1.0 s of synchronous copies.
  Consequence: the scheduler waits for those copies, as above.
- The keeper's SWA-only soft locks under the tree sanity check (inherited from v75b's keeper). Trigger: the
  scheduler's idle invariant check, which runs the tree core's sanity check, reads full_lock < SWA lock on a
  soft-locked segment as a violation. Evidence: that check runs only with SGLANG_ENABLE_TREE_CACHE_SANITY_CHECK or
  SGLANG_IS_IN_CI set, and the arena's engine env sets neither; v75b's lifetimes ran with the same keeper.
  Consequence: under such a CI setting the check would stop the engine at idle.
- The price under a shared-memory budget. Trigger: --enable-unified-memory (ChainPrefillBudget), whose
  prepare_load_back and load_back_scope re-read the window host hit. Evidence: the arena's flags never set it (the
  allocator is SWATokenToKVPoolAllocator, SWAPrefillBudget). Consequence: there, the pinned rows would be charged twice.
Fixed after those reviews: saved victims are demoted one at a time (a batch reorders victims under write-through);
the SWA / MAMBA reclaim hooks release keeps against the pool's real shortfall; lock and reset run both keepers'
bookkeeping; a host hit's admission is charged for the device window rows its load pins (price_match: stock's own
budget left them out, which the keep made common); an endpoint is kept, and an unbacked one saved, only when its
window is whole on device or host; a save holds its victim's window segment on host through its own reclaim.
"""

from __future__ import annotations

import time

PRINT_EVERY = 128  # keeps between two stats lines a rank prints
SKIP_PRINT_EVERY = 2048  # skipped backups between two stats lines (a load with no keep prints too)


def init(cache) -> None:
    """The host keep's state, as plain attributes of the runtime cache object (no class layout change). Without a
    host tier (cache_controller None) the lever stays off and every call is stock's."""
    cache._hk_state = None  # the conv-state slot; None: the lever is off
    cache._hk_keeps = {}  # node id -> host-lock release params, oldest first
    cache._hk_saving = False  # inside a save copy: host eviction may release keeps
    # keeps taken, released by a return, released for room, saves started, saves failed, endpoints neither kept nor
    # saved (window incomplete), host hits charged for pinned device window rows, insert backups skipped
    cache._hk_stats = [0, 0, 0, 0, 0, 0, 0, 0]
    cache._hk_digest = 0  # every decision folded in (_note): equal on both TP ranks while they decide alike
    cache._hk_stall = [0.0, 0.0]  # seconds of synchronous save stall: total, largest one
    cache._hk_t0 = {}  # saved victim -> perf_counter at its copy's submission
    cache._hk_tp = 0  # this TP rank, tagging the stats lines so the job compares each rank's ordered lines
    if getattr(cache, "tp_group", None) is not None:
        import torch.distributed as dist

        cache._hk_tp = dist.get_rank(group=cache.tp_group)
    if cache.cache_controller is None:
        return
    from sglang.srt.mem_cache.kv.plan import TREE_STATE

    cache._hk_state = cache.slot_id(TREE_STATE)
    if cache._hk_state is None:  # no conv states: no endpoint to recognise, the lever stays off
        return
    cache._hk_swa = cache._n1_ct  # the keeper's window slot (it raises at bind when the tree keeps none)
    cache._hk_window = cache._n1_window
    # The reclaim hooks of these two pools pass the whole allocation; FULL's caller passes the deficit.
    cache._hk_pools = {cache._hk_swa: cache.components[cache._hk_swa]._swa_kv_pool_host,
                       cache._hk_state: cache.components[cache._hk_state]._mamba_pool_host}


def active(cache) -> bool:
    """HiCache in cache mode over a tree that keeps conv states; otherwise every call is stock's."""
    return (cache._hk_state is not None and cache.cache_controller is not None and not cache.disable
            and cache.host_memory_mode == "cache" and cache.buffer_pipeline is None and cache.linker is None)


def _note(cache, *vals) -> None:
    """Fold a decision into the rank-agreement digest (FNV-1a over 64-bit words)."""
    h = cache._hk_digest
    for v in vals:
        h = ((h ^ (int(v) & 0xFFFFFFFFFFFFFFFF)) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    cache._hk_digest = h


def _held_state(cache, node_id) -> bool:
    return cache.tree_core.get_component_device_value(node_id, cache._hk_state) is not None


def _window_whole(cache, node_id) -> bool:
    """Every node of the endpoint's window segment (whole nodes up from it until the window, or the root, is covered:
    the span its match validator reads and its host pin locks) holds its window rows on device or host. A node with
    neither ends the endpoint's use, so neither a keep nor a save is worth its host room."""
    core, covered = cache.tree_core, 0
    for info in reversed(core.collect_path_info([node_id])[0]):
        if (core.get_component_device_value(info.node_id, cache._hk_swa) is None
                and not core.component_has_host_value_only(info.node_id, cache._hk_swa)):
            return False
        covered += info.path_end - info.path_start
        if covered >= cache._hk_window:
            break
    return True


def price_match(cache, result):
    """Charge a host hit's admission for the device window rows its load will pin.

    The admission pin sits at the device match, so stock's window budget counts the device window rows of the best
    match's segment below it as evictable; the load's host pin (lock of the best match) then protects them, and
    SWAPrefillBudget.prepare_load_back re-checks nothing, so an allocation sized on that estimate could fail
    ("Prefill out of memory"). Those rows join the window's host hit, which the budget charges and nothing else reads
    but as a flag. A node can carry tens of thousands of window rows when its request kept them (Codex reviews of
    v76h r1 / r2: a finished insert without retirement, or a sibling's load restoring a whole node)."""
    if not active(cache) or result.best_match_node == result.last_device_node:
        return result
    hits = result.window_host_hit_lengths
    if len(hits) != 1:
        return result
    core, covered, extra = cache.tree_core, 0, 0
    for info in reversed(core.collect_path_info([result.best_match_node])[0]):
        if info.node_id == result.last_device_node:
            break  # from here up the admission pin's own segment already holds the rows
        rows = core.get_component_device_value(info.node_id, cache._hk_swa)
        if rows is not None:
            extra += len(rows)
        covered += info.path_end - info.path_start
        if covered >= cache._hk_window:
            break
    if not extra:
        return result
    ((name, n),) = hits.items()
    cache._hk_stats[6] += 1
    return result._replace(window_host_hit_lengths={name: n + extra})


def _keep(cache, node_id) -> None:
    core = cache.tree_core
    if node_id in cache._hk_keeps or not core.component_has_host_value_only(node_id, cache._hk_state):
        return
    if not _window_whole(cache, node_id):
        cache._hk_stats[5] += 1  # no match can end here; keeping it would only hold host room
        return
    cache._hk_keeps[node_id] = core.inc_host_lock_ref(node_id).to_dec_params()
    _note(cache, 1, node_id)
    cache._hk_stats[0] += 1
    if cache._hk_stats[0] % PRINT_EVERY == 0:
        report(cache, "running")


def _release(cache, node_id) -> None:
    cache.tree_core.dec_host_lock_ref(node_id, cache._hk_keeps.pop(node_id))
    _note(cache, 2, node_id)


def evict_device_leaf(cache, stock, node_id, tracker):
    """The walk's victim: an unbacked endpoint is saved (its chain goes to stock's write-back branch), a backed-up
    one demoted and kept."""
    if not active(cache):
        return stock(node_id, tracker)
    core = cache.tree_core
    held = _held_state(cache, node_id)
    if not core.is_backuped(node_id):
        if not held:
            return stock(node_id, tracker)  # dropped, as stock drops it
        if not _window_whole(cache, node_id):
            cache._hk_stats[5] += 1  # it could not be kept: no copy, no keep released for its room
            return stock(node_id, tracker)
        cache._hk_stats[3] += 1
        return core.build_backup_kv_action(node_id)
    out = stock(node_id, tracker)  # backed up: the core demotes it
    if held:
        _keep(cache, node_id)
    return out


def demote(cache, stock, node_id, tracker) -> None:
    """A queued victim's demote (stock's write-back branch, after its one wait)."""
    held = active(cache) and _held_state(cache, node_id)
    stock(node_id, tracker)
    t0 = cache._hk_t0.pop(node_id, None)
    if t0 is not None:
        dt = time.perf_counter() - t0
        cache._hk_stall[0] += dt
        cache._hk_stall[1] = max(cache._hk_stall[1], dt)
    if held:
        _keep(cache, node_id)


def execute_backup(cache, stock, action, write_back: bool) -> int:
    if not active(cache):
        return stock(action, write_back=write_back)
    if not write_back:
        # Skip (from the start of every load): no new FULL host copy. The chain is root-first and a backed-up node's
        # parent is backed up, so its FULL-backed nodes lead it; they run (an incremental backup), and the chain stops
        # at its first node without a FULL host copy, as stock's stops where a node finds no host room.
        ids, core, n = action.node_ids, cache.tree_core, 0
        while n < len(ids) and core.is_backuped(ids[n]):
            n += 1
        if n == len(ids):
            return stock(action, write_back=False)
        cache._hk_stats[7] += 1
        _note(cache, 3, ids[-1], n)
        if cache._hk_stats[7] % SKIP_PRINT_EVERY == 0:
            report(cache, "running")
        return stock(type(action)(node_ids=list(ids[:n])), write_back=False) if n else 0
    # The victim's window segment keeps its host copies through the copy's own reclaim (it could otherwise evict an
    # ancestor's host-only window rows the victim needs, then release a keep for the rest: Codex review of v76h r2).
    victim = action.node_ids[-1]
    cache._hk_t0[victim] = time.perf_counter()
    pin = cache.tree_core.inc_host_lock_ref(victim).to_dec_params()
    before, cache._hk_saving = cache._hk_saving, True
    try:
        written = stock(action, write_back=True)
    finally:
        cache._hk_saving = before
        cache.tree_core.dec_host_lock_ref(victim, pin)
    _note(cache, 4, victim, written)
    if not written:
        cache._hk_t0.pop(victim, None)
        cache._hk_stats[4] += 1
        print(f"inkling2mini lever HK (save failed, rank {cache._hk_tp}): victim {victim}, {cache._hk_stats[4]} failed so "
              f"far, decisions digest {cache._hk_digest:016x}", flush=True)
        if cache.ongoing_write_through:
            cache.writing_check(write_back=True)  # land the chain's backed-up ancestors before the walk goes on
    return written


def batch_tokens(cache, stock, *args) -> int:
    """No batching of saved victims: each one is demoted right after its own copy, in stock's victim order. Under
    write-through a queued child keeps its parent out of the walk (only write-back mode admits a parent whose children
    are queued), so a batch would take other sessions' leaves first or end the walk short."""
    return 0 if active(cache) else stock(*args)


def _shortfall(cache, component_type, num_tokens: int, got: int) -> int:
    pool = cache._hk_pools.get(component_type)
    if pool is None:
        return num_tokens - got  # FULL: _execute_kv_backup asks for its deficit
    return num_tokens - pool.available_size()  # SWA / MAMBA: the reclaim hook asks for the whole allocation


def evict_host(cache, stock, num_tokens: int, component_type) -> int:
    got = stock(num_tokens, component_type)
    # Each pass releases one keep, oldest first, so the loop ends within len(cache._hk_keeps) passes.
    while cache._hk_saving and cache._hk_keeps:
        need = _shortfall(cache, component_type, num_tokens, got)
        if need <= 0:
            break
        _release(cache, next(iter(cache._hk_keeps)))
        cache._hk_stats[2] += 1
        got += stock(need, component_type)
    return got


def on_lock(cache, node_id) -> None:
    """A request lock on a kept node back on the device: its session returned, the keep's work is done."""
    if node_id in cache._hk_keeps and not cache.tree_core.is_full_device_evicted(node_id):
        _release(cache, node_id)
        cache._hk_stats[1] += 1


def reset(cache) -> None:
    if cache._hk_state is not None:
        report(cache, "reset")  # every load boundary, keeps or not
    cache._hk_keeps.clear()
    cache._hk_t0.clear()


def report(cache, when: str) -> None:
    kept, returned, room, saves, failed, broken, priced, skipped = cache._hk_stats
    print(f"inkling2mini lever HK ({when}, rank {cache._hk_tp}): {kept} endpoints kept on host, {returned} released by "
          f"their return, "
          f"{room} released for room, {saves} saved at eviction ({failed} saves failed), {broken} skipped (window "
          f"incomplete), {priced} host hits charged for pinned window rows, {skipped} insert backups skipped, "
          f"{len(cache._hk_keeps)} held; decisions digest {cache._hk_digest:016x}", flush=True)
    # rank-local (a clock): its own line, so the decision line above stays identical on both TP ranks
    print(f"inkling2mini lever HK save wall time ({when}, rank {cache._hk_tp}): {cache._hk_stall[0] * 1e3:.0f} ms over "
          f"successful saves, largest {cache._hk_stall[1] * 1e3:.1f} ms", flush=True)
