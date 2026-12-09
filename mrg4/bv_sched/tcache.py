from collections import OrderedDict
import time

TC1_WRITE_BACK = True
TC5_RECLAIM = True
TC5_LOW = 0.5
TC5_EVERY = 8
TC5_DEVICE_WINDOWS = True
_ST_CAP = 1 << 16
_PRUNE_EVERY = 32
# TC5S (stack-k11 k11-fww13pgg11sx, 2026-12-05; co-worker idea TC5-EMPTY-SKIP): a non-prune sweep returns at once when the
# window component has nothing evictable. Decision-preserving: locking held nodes only moves window tokens from evictable
# to protected (no LRU move), so a zero before the walk is a zero after it and nothing would be evicted; the walk's drops
# of dead / unheld entries wait for the next walked sweep (the dict is capped at 65,536, far above its ~1,000 entries).
# The sweep count still advances, so the prune cadence is unchanged.
TC5_SKIP = True
# A1 (the teammate 3da4e788's lever, carried with the user's approval 2026-12-06 00:2x UTC: "confirm A1"): the per-step HiCache
# ready-count exchange between the ranks runs on every SYNC_EVERY-th scheduler step only (1: every step, stock). GRS keeps its
# transport and PB2 its digest on the exchange steps; a finished transfer is noted at most SYNC_EVERY - 1 steps later.
SYNC_EVERY = 8
# mrg4: N1 window-tail keeper switch. Off: an1x (mrg2, N1 off) 109.98 vs mrg3 110.44 on pod 1, both replays faster.
N1_ON = False
STATS = {"sweeps": 0, "freed": 0, "locks": 0, "leaves": 0, "parked": 0, "seconds": 0.0, "skipped": 0}


def _say(msg):
    print(f"[bv_tcache] {msg}", flush=True)


def _lbd(cls, attrs, controller):
    """stack-k11 lever LBD (bv_sched/lbd.py), the cache's parts. init_load_back: stock's admission has approved the
    turn; when LBD lets it, the turn's host prefix loads with no request (stock's load_back(node, req=None), then stock's
    start_loading), the node is locked, and the answer is None (stock's "admission retries without committing a load").
    ready_to_load_host_cache tells LBD which load each batch waits for. reset drops a pending preload with the tree."""
    from bv_sched import lbd

    stock_ilb = getattr(cls, "init_load_back", None)
    stock_ready = getattr(cls, "ready_to_load_host_cache", None)
    stock_reset = getattr(cls, "reset", None)
    if not lbd.ON:
        _say("LBD off: stock load-backs")
        return
    if (controller is None or stock_ilb is None or stock_ready is None or stock_reset is None
            or not hasattr(cls, "load_back") or not callable(getattr(controller, "start_loading", None))
            or not isinstance(getattr(controller, "load_queue", None), list)
            or not isinstance(getattr(controller, "ack_load_queue", None), list)
            or getattr(controller, "kv_storage", None) is not None):
        lbd.ON = False
        _say("LBD: this cache has no static pool's L2 load queue to drive (no controller or queue, or a unified "
             "pool's KVStorage); LBD off, stock load-backs")
        return

    def init_load_back(self, params):
        req = params.req
        cc = self.cache_controller
        if (req is not None and lbd.may_start(self, req) and not cc.load_queue and self.linker is None
                and self.buffer_pipeline is None and not self._mamba_host_only_checkpoint()):
            node = params.best_match_node
            if self.load_back(node, params.mem_quota, req=None):
                pid = cc.start_loading()
                if pid < 0 or not cc.ack_load_queue:
                    raise RuntimeError("LBD: load_back queued a load but start_loading submitted none")
                lbd.started(req, node, self.inc_lock_ref(node).to_dec_params(), cc.ack_load_queue[-1].finish_event)
                return None
            lbd.failed()
        return stock_ilb(self, params)

    def ready_to_load_host_cache(self):
        pid = stock_ready(self)
        lbd.on_batch(pid)
        return pid

    def reset(self):
        lbd.reset(self)
        return stock_reset(self)

    attrs["init_load_back"] = init_load_back
    attrs["ready_to_load_host_cache"] = ready_to_load_host_cache
    attrs["reset"] = reset
    _say("LBD cache side ON: a lone turn's approved host load starts with no request, the load each batch waits for, "
         "reset")


def _components(cache):
    state = None
    for ct, comp in getattr(cache, "components", {}).items():
        if hasattr(comp, "mamba_max_states_per_path"):
            state = ct
    windows = tuple(cache.window_slots()) if hasattr(cache, "window_slots") else ()
    if state is None or len(windows) != 1:
        return None, None
    return windows[0], state


def _holds_state(core, node_id, st):
    try:
        return core.get_component_device_value(node_id, st) is not None or bool(
            core.component_has_host_value_only(node_id, st))
    except Exception:
        return False


_OPS = []  # [core, w, st, skip, ops]: the per-node callables of the one live tree core


def _ops(core, w, st, skip):
    """stack-k11 k11-tc5c: the sweep's four per-node tree-core calls (window on device, state held, lock, unlock) as
    plain callables. On the Rust adapter they go straight to the adapter's binding: the same binding calls, in the
    same order, with the arguments the adapter itself passes, less the adapter's Python around each of them (an id
    map and two receipt objects a lock, three a release; ~250 lock / unlock pairs a sweep). The shortcut is taken only
    where the adapter's id map is the identity both ways for this tree's components, so a release built from the
    binding's own receipt is the one the adapter would build; any other core keeps the king's calls."""
    if _OPS and _OPS[0] is core and _OPS[1] == w and _OPS[2] == st and _OPS[3] == skip:
        return _OPS[4]

    def dev(n):
        return core.get_component_device_value(n, w) is not None

    def held(n):
        return _holds_state(core, n, st)

    def lock(n):
        return core.inc_lock_ref(n, skip).to_dec_params()

    def unlock(n, receipt):
        core.dec_lock_ref(n, receipt, False)

    ops = (dev, held, lock, unlock, False)
    try:
        b, ids = core._binding, core._ids
        Dec = core._bindings.DecLockRefParamsBinding
        wc, sc = ids.core(w), ids.core(st)
        kc = [ids.core(ct) for ct in skip]
        same = ids.tree(wc) == w and ids.tree(sc) == st and all(ids.tree(c) == ct for c, ct in zip(kc, skip))
        get, host_only, inc, dec = (b.get_component_device_value, b.component_has_host_value_only, b.inc_lock_ref,
                                    b.dec_lock_ref)
    except Exception:
        same = False
    if same:
        def fast_dev(n):
            return get(n, wc) is not None

        def fast_held(n):
            try:
                return get(n, sc) is not None or bool(host_only(n, sc))
            except Exception:
                return False

        def fast_lock(n):
            return inc(n, kc)

        def fast_unlock(n, r):
            dec(n, Dec(node_id=r.node_id, skipped_lock_components=r.skipped_lock_components,
                       component_lock_uuids=r.component_lock_uuids,
                       component_host_lock_uuids=r.component_host_lock_uuids), False)

        ops = (fast_dev, fast_held, fast_lock, fast_unlock, True)
    _OPS[:] = [core, w, st, skip, ops]
    return ops


def _sweep(cache, nodes, w, st):
    t0 = time.perf_counter()
    core = cache.tree_core
    full = STATS["sweeps"] % _PRUNE_EVERY == 0
    if TC5_SKIP and not full and core.component_evictable_size(w) == 0:
        STATS["sweeps"] += 1
        STATS["skipped"] += 1
        STATS["seconds"] += time.perf_counter() - t0
        return 0
    skip = tuple(ct for ct in cache.tree_components if ct != w)
    dev, held, lock, unlock, _ = _ops(core, w, st, skip)
    locks = []
    freed = 0
    try:
        gone = []
        for n in nodes:
            if TC5_DEVICE_WINDOWS:
                try:
                    on_device = dev(n)
                except Exception:
                    gone.append(n)
                    continue
                if not on_device:
                    if full and not held(n):
                        gone.append(n)
                    continue
            if not held(n):
                gone.append(n)
                continue
            locks.append((n, lock(n)))
        for n in gone:
            del nodes[n]
        quota = core.component_evictable_size(w)
        if quota > 0:
            tracker = {ct: 0 for ct in cache.tree_components}
            core.evict_device_start(w, quota)
            try:
                while True:
                    result = core.evict_device_next_node(w, tracker)
                    if result.swa_backup_node_id is not None:
                        STATS["parked"] += 1
                        result = core.finish_swa_state_eviction(result.swa_backup_node_id)
                    cache._apply_eviction_result(result)
                    for ct, n in result.tracker.items():
                        tracker[ct] = tracker.get(ct, 0) + n
                    if result.node_id is not None:
                        STATS["leaves"] += 1
                    elif not result.made_progress:
                        break
            finally:
                core.evict_device_end(w)
            freed = tracker.get(w, 0)
    finally:
        for n, receipt in reversed(locks):
            unlock(n, receipt)
    STATS["sweeps"] += 1
    STATS["freed"] += freed
    STATS["locks"] += len(locks)
    STATS["seconds"] += time.perf_counter() - t0
    return freed


def tree_cache(cache):
    try:
        from bv_moe import f8e_ink
        f8e_ink.prebuild()
    except Exception as exc:
        _say(f"F8E prebuild skipped: {type(exc).__name__}: {str(exc)[:160]}")
    try:  # ink2x r4w8: node builds joined before serving
        from bv_node import k2nodes
        t0 = time.monotonic()
        joined = k2nodes.prebuild_wait()
        _say(f"node builds done before serving: {joined} build threads joined in {time.monotonic() - t0:.1f} s")
    except Exception as exc:
        _say(f"node prebuild skipped: {type(exc).__name__}: {str(exc)[:160]}")
    cls = type(cache)
    attrs = {"__module__": __name__, "__qualname__": "InkTC1Cache"}
    controller = getattr(cache, "cache_controller", None)
    if not TC1_WRITE_BACK:
        _say("TC1 off: stock write policy")
    elif controller is None:
        _say("TC1: no HiCache controller on this engine, nothing to switch")
    elif getattr(cache, "host_memory_mode", "cache") != "cache":
        _say(f"TC1: host memory mode {cache.host_memory_mode!r} keeps its write policy")
    elif getattr(controller, "write_policy", None) == "write_back":
        _say("TC1: engine already writes back")
    else:
        before = controller.write_policy
        controller.write_policy = "write_back"
        cache.write_through_threshold = 2
        cache.is_write_back = True
        _say(f"TC1 exclusive HiCache tiers ON: write policy {before} -> write_back")
    _lbd(cls, attrs, controller)
    from sglang.kernels.ops.mamba.transfer_mamba import _jit_transfer_mamba_module
    _jit_transfer_mamba_module()
    w, st = _components(cache)
    stock_checkpoint = getattr(cls, "checkpoint", None)
    core = getattr(cache, "tree_core", None)
    need = ("evict_device_start", "evict_device_next_node", "finish_swa_state_eviction", "evict_device_end",
            "component_evictable_size", "get_component_device_value", "component_has_host_value_only",
            "inc_lock_ref", "dec_lock_ref")
    if not TC5_RECLAIM:
        _say("TC5 off: stock window retention")
    elif w is None:
        _say("TC5: not a hybrid sliding-window + recurrent-state tree, nothing to reclaim")
    elif stock_checkpoint is None or core is None or not all(hasattr(core, a) for a in need) or not all(
            hasattr(cache, a) for a in ("tree_components", "_apply_eviction_result", "_pool_available")):
        _say("TC5: this cache lacks the checkpoint handoff / eviction walk; stock window retention kept")
    else:
        failed = []
        nodes = OrderedDict()
        try:
            pool = max(1, int(cache._pool_available(w)))
        except Exception:
            pool = 0
        seen = [0]
        t_first = [0.0]
        def checkpoint(self, req, *, up_to, **kwargs):
            result = stock_checkpoint(self, req, up_to=up_to, **kwargs)
            if failed:
                return result
            seen[0] += 1
            if seen[0] == 1:
                t_first[0] = time.monotonic()
                try:
                    from bv_core import status
                    status.report()
                except Exception as exc:
                    _say(f"status report skipped: {type(exc).__name__}: {str(exc)[:80]}")
            # merge: KV8's growth step stays removed, as in b9acd (r4w7: its kv8 sizes the shadow arena once at prepare)
            if seen[0] % 256 == 0:
                try:
                    _say(f"n {seen[0]} t {time.monotonic() - t_first[0]:.0f} s: sweeps {STATS['sweeps']} in {STATS['seconds']:.2f} s (TC5S {TC5_SKIP}: skipped {STATS['skipped']}), freed {STATS['freed']} window tokens, parked {STATS['parked']}, "
                         f"locks {STATS['locks']}, leaves {STATS['leaves']}; window pool free {self._pool_available(w)} of {pool}")
                except Exception:
                    pass
            try:
                node = getattr(req, "last_node", None)
                if isinstance(node, int):
                    nodes[node] = None
                    nodes.move_to_end(node)
                    if len(nodes) > _ST_CAP:
                        nodes.popitem(last=False)
                if seen[0] % TC5_EVERY == 0 and (
                        TC5_LOW >= 1.0 or not pool or self._pool_available(w) < TC5_LOW * pool):
                    _sweep(self, nodes, w, st)
            except Exception as exc:
                failed.append(exc)
                _say(f"TC5 disabled after an error: {type(exc).__name__}: {exc}")
            return result
        attrs["checkpoint"] = checkpoint
        attrs["_tc5_nodes"] = nodes
        _say(f"TC5 dead-window reclaim ON: after a checkpoint with the device window pool under {TC5_LOW:.0%} free, "
             f"stock's window walk frees the windows no state can resume from (pool {pool} tokens)")
        _say("TC5c: the sweep's per-node calls go " + ("straight to the tree core's binding" if _ops(
            core, w, st, tuple(ct for ct in cache.tree_components if ct != w))[4] else "through the tree core's adapter"))
    from bv_sched import grs
    grs.attach(cls, cache, attrs, _say)
    from bv_sched import haz  # stack-k11 k11-haz: finished sessions demoted first (cache policy, user OK 12-04)
    haz.attach(cache, cls, attrs, _say)
    from bv_sched import pbk2  # stack-k11 k11-pb2: the next FULL victims copied to host ahead of their eviction
    pbk2.attach(cache, cls, attrs, _say, victims=haz.victims)
    stock_sync = getattr(cls, "_sync_hicache_ready_counts", None)
    if SYNC_EVERY > 1 and stock_sync is not None:
        # A1: every scheduler step the ranks MIN-reduce how many pending host transfers each has finished (stock's
        # exchange, here over GRS's shared-memory table, with PB2's digest riding it). Run it on every SYNC_EVERY-th step
        # only and report "nothing finished" in between (stock's no-storage shape: 0, 0, (), ()). Which steps exchange
        # depends on the step count alone, so both ranks stay in step whatever they hold. _a1_agreed tells PB2 whether this
        # step ran the exchange (and with it PB2's digest check): PB2 refills only then (Codex stop review, 12-06 00:2x).
        steps = [0]

        def _sync_hicache_ready_counts(self):
            steps[0] += 1
            if (steps[0] % SYNC_EVERY and getattr(self, "cache_controller", None) is not None
                    and not getattr(self, "enable_storage", False) and getattr(self, "pp_size", 1) == 1):
                self._a1_agreed = False
                return 0, 0, (), ()
            self._a1_agreed = True
            return stock_sync(self)
        attrs["_sync_hicache_ready_counts"] = _sync_hicache_ready_counts
        _say(f"A1: HiCache ready-count exchange every {SYNC_EVERY} steps")
    king = type("InkTC1Cache", (cls,), attrs)
    if not N1_ON:
        _say("N1 window-tail keeper OFF (mrg4: off measured faster); TC1/TC5 class served as is")
        return king
    from bv_sched import n1hk  # stack-k11: our levers N1 (+ HK) on top of the king's TC1 / TC5 class
    _say(f"N1 window-tail keeper ON over TC1/TC5; HK host-tier keep {'ON' if n1hk.HK_ON else 'OFF'}")
    return n1hk.entry(cache, base=king)
