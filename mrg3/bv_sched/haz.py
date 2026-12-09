"""HAZ: the device FULL pool's eviction victims, finished sessions first (stack-k11, agent haz, 2026-12-04).

A CACHE POLICY inside the tree_cache claim (the user's OK of 2026-12-04, "confirm HAZ too"). It changes which device
FULL entries an eviction demotes first, nothing else. Reviewer round 2 showed the gain of the approved return-hazard
rule is one effect, demoting sessions that have finished (DSF, done-session-first), so this is that effect, made to
protect itself. Stock demotes the least recently used leaf; under load the leaf of a session that ended its last turn
a moment ago outlives an idle session that will come back, which then reloads its whole prefix from host.

Sessions, by the tree. A request's first unfinished checkpoint links it to the session whose latest turn ended on its
path: the deepest node of that path recorded as a session's latest prompt end or turn end (collect_path_info). No
link: a new session. Its release with a checkpoint ends the session's turn: the turn count goes up by one and the
turn's end node (the final checkpoint's node) becomes the session's to protect. The gap of a return, in ticks, joins
the pooled gaps. A tick is one turn start (a first unfinished checkpoint) or one turn end (a checkpointed release):
event counts, no clock.

The rule. F is the most turns any session has completed. While no session has gone past F, F may be the slice's
terminal count; the rule ARMS with T = F once at least MIN_AT_T sessions sit idle at F, none of the sessions at F is
running, and the product of their pooled survivals S(e) = (1 + gaps longer than e) / (1 + gaps) is below ALPHA.
Before that (the window's start, no session finished yet) it does nothing. Armed, a session at T that has idled past
the pooled median gap (S <= BETA) is done. The first session that starts a turn after completing T turns DISARMS the
rule for the life of the engine (stock order from then on): a slice whose sessions differ in length shows itself at
its first live session past T.

Steering. Inside stock's FULL device walk (unified_radix_cache._evict_device_walk), while a done session's end node
is on the device, every other idle session with its end node on the device is pinned (tree core inc_full_pin: FULL
only, its root path) for the walk; stock's walk then takes the done sessions and the leaves no session owns
(superseded output tails), in stock's own order, and stops by its own rule. The pins go before the walk returns. When
that walk ends short of what stock's walk would free (its target unmet, its quota unspent), stock's walk runs again
without pins: the rest goes in stock's order. Under lever N1 (soft SWA locks on kept tails, which keep the FULL walk
off those paths), its short-eviction loop releases a done session's tail first when the FULL pool is short (n1_next;
a window-only shortfall keeps N1's own order), and a short walk is left to that loop while it keeps a done tail. A
request that also asks windows or states, or carries an allocator callback (a joint target of shared-memory pools),
keeps stock's order for its FULL walk and for N1's release (_full_only), retries included (N1's loop runs inside one
request scope): the arena's FULL evictions ask FULL alone.
victims() names the victims in this order for the pre-backup lever's victim seam (pbk2.attach(..., victims=...)).
The pins also take the protected sessions out of stock's first pass of host duplicate reclaim, which spares the walk's
next candidates (unified_tree_core._reclaim_full_host_duplicates): under this lever those are the done sessions, so a
protected session's host duplicate can go before another's (its device copy stays; it is copied again if evicted).

Exactness and rank agreement. KV bytes, matches, inserts and loads are stock's; which prefixes stay on the device,
and so which turns load from host, is what changes. The state changes at checkpoint and release calls and reads node
ids, tree paths, device residency and counters, which every TP rank sees alike while their trees agree (the premise of
stock's own eviction walk, which a backup made on one rank only breaks for stock too). No clock, no copy completion,
no random draw, no rank-local value; dicts are iterated in insertion order. A raise is not swallowed: a lever that
switched itself off on one rank would split the ranks' victims.

Residual risks. A slice whose sessions differ in length can have a live session at T demoted while the rule is armed,
until the first one past T disarms it. A request whose path holds another session's recorded prompt or turn end is
linked to that session (a fork shares its marks, the last to end owns them): a false disarm, or a wrong turn count. A
retracted request counts its start again when it resumes. Pins cost one tree-core call a pinned session a walk,
twice, while the rule is armed and a done session is on the device.
"""
from __future__ import annotations

import bisect

HAZ_ON = True
ALPHA = 1e-3  # arm when the idle sessions at the frontier count outlive the gaps seen so far with probability < ALPHA
BETA = 0.5  # a session at the terminal count is done once it has idled past the median gap seen so far
MIN_AT_T = 3  # sessions idle at the frontier count before it can be taken as terminal (a lone leader never arms it)
PRINT_EVERY = 256  # turn ends between two stats lines a rank prints
_SESSIONS_CAP = 1 << 16  # sessions kept (the least recently ended idle ones go first past it)
_GAPS_CAP = 1 << 16  # pooled gaps kept (every other one dropped past it: same shape, half the count)

_NEED_CORE = ("inc_full_pin", "dec_full_pin", "collect_path_info", "is_full_device_evicted")
_NEED_CACHE = ("_evict", "_evict_device_walk", "checkpoint", "on_release", "reset", "slot_id")


class _Session:
    __slots__ = ("sid", "turns", "end", "node", "running", "marks")

    def __init__(self, sid, turns=0, end=None):
        self.sid, self.turns, self.end = sid, turns, end
        self.node = None  # the end node of its latest turn
        self.running = 0  # its requests in flight
        self.marks = ()  # its nodes in the index (the latest turn's prompt end and end)


class _State:
    """The lever's counters and tables: plain data, updated in scheduler order."""

    def __init__(self, full):
        self.full = full
        self.tick = 0
        self.sid = 0
        self.sess = {}  # sid -> _Session, oldest turn end first
        self.index = {}  # node id -> sid
        self.live = {}  # rid -> sid, a request from its first unfinished checkpoint to its release
        self.prompt = {}  # rid -> node of its latest unfinished checkpoint
        self.final = {}  # rid -> node of its final checkpoint
        self.at = {}  # turns -> {sid: None}, the sessions that completed exactly that many turns
        self.gaps = []  # pooled return gaps (ticks), sorted
        self.frontier = 0
        self.armed = None  # T while armed
        self.off = False
        self.full_only = False  # the eviction in progress asks the FULL pool alone, with no allocator callback
        self.scope = 0  # open request scopes (lever N1's loop): their decision stands for every pass inside
        self.n = dict(links=0, new=0, forks=0, ends=0, walks=0, steered=0, pins=0, fallbacks=0, done_taken=0,
                      n1_done=0, n1_old=0, n1_first=0, returns=0, loaded=0)
        self.digest = 0xCBF29CE484222325

    def note(self, *vals):
        h = self.digest
        for v in vals:
            h = ((h ^ (int(v) & 0xFFFFFFFFFFFFFFFF)) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
        self.digest = h

    def survival(self, e):
        n = len(self.gaps)
        return (1 + n - bisect.bisect_right(self.gaps, e)) / (1 + n)

    def bucket(self, s, turns):
        old = self.at.get(s.turns)
        if old is not None:
            old.pop(s.sid, None)
            if not old:
                del self.at[s.turns]
        s.turns = turns
        self.at.setdefault(turns, {})[s.sid] = None


def _say_line(st, say, rank, when):
    n = st.n
    state = ("OFF (a session went past " + str(st.armed) + ")" if st.off
             else "armed T " + str(st.armed) if st.armed else "not armed")
    say(f"HAZ r{rank} ({when}): tick {st.tick}, {len(st.sess)} sessions ({n['links']} turns linked, {n['new']} new, "
        f"{n['forks']} forks; {n['returns']} turns loaded back from host, {n['loaded']} tokens), frontier "
        f"{st.frontier}, {state}; walks {n['walks']}, steered {n['steered']} ({n['pins']} pins), fallbacks to stock "
        f"order {n['fallbacks']}, done sessions demoted {n['done_taken']}, N1 releases done {n['n1_done']} / oldest "
        f"{n['n1_old']} (walks left to N1 {n['n1_first']}); gaps {len(st.gaps)}; digest {st.digest:016x}")


def _prune(st):
    """Keep at most _SESSIONS_CAP sessions: the least recently ended idle ones go (a running one stays)."""
    if len(st.sess) <= _SESSIONS_CAP:
        return
    for old in [o for o in st.sess.values() if not o.running][:len(st.sess) - _SESSIONS_CAP]:
        del st.sess[old.sid]
        for m in old.marks:
            if st.index.get(m) == old.sid:
                del st.index[m]
        bucket = st.at.get(old.turns)
        if bucket is not None:
            bucket.pop(old.sid, None)
            if not bucket:
                del st.at[old.turns]


def _link(self, st, req, node):
    """The session the request continues (the deepest recorded node on its path), or a new one."""
    sid = None
    if isinstance(node, int):
        for info in reversed(self.tree_core.collect_path_info([node])[0]):
            sid = st.index.get(info.node_id)
            if sid is not None:
                break
    s = st.sess.get(sid) if sid is not None else None
    if s is not None and s.running:
        # another request of that session is in flight: this one continues it as a session of its own
        st.sid += 1
        f = _Session(st.sid, end=s.end)
        st.sess[f.sid] = f
        st.bucket(f, s.turns)
        st.n["forks"] += 1
        s = f
    elif s is None:
        st.sid += 1
        s = _Session(st.sid)
        st.sess[s.sid] = s
        st.bucket(s, 0)
        st.n["new"] += 1
    else:
        st.n["links"] += 1
        bisect.insort(st.gaps, st.tick - s.end)
        if len(st.gaps) > _GAPS_CAP:
            st.gaps = st.gaps[::2]
    if st.armed is not None and not st.off and s.turns >= st.armed:
        st.off = True  # a session went past the terminal count: stock's order for the rest of the engine's life
        st.note(3, st.tick, s.sid)
    loaded = getattr(req, "host_loaded_length", 0) or 0  # set at admission by stock's load-back (schedule_policy)
    if loaded > 0:
        st.n["returns"] += 1
        st.n["loaded"] += int(loaded)
    s.running += 1
    st.live[req.rid] = s.sid
    st.note(1, st.tick, s.sid, s.turns)
    st.tick += 1
    _prune(st)
    return s


def _end(self, st, req, checkpointed):
    rid = req.rid
    sid = st.live.pop(rid, None)
    final = st.final.pop(rid, None)
    prompt = st.prompt.pop(rid, None)
    if sid is None:
        if not checkpointed or final is None:
            return False
        _link(self, st, req, final)  # a request that finished in its first prefill: its start and end at once
        sid = st.live.pop(rid)
    s = st.sess.get(sid)
    if s is None:
        return False
    s.running = max(0, s.running - 1)
    if not checkpointed:
        _prune(st)
        return False
    for m in s.marks:
        if st.index.get(m) == sid:
            del st.index[m]
    st.bucket(s, s.turns + 1)
    s.end = st.tick
    s.node = final if isinstance(final, int) else None
    s.marks = tuple(m for m in (prompt, s.node) if isinstance(m, int))
    for m in s.marks:
        st.index[m] = sid
    del st.sess[sid]  # re-inserted last: st.sess stays in turn-end order
    st.sess[sid] = s
    if s.turns > st.frontier:
        st.frontier = s.turns
    if st.armed is not None and not st.off and s.turns > st.armed:
        st.off = True
        st.note(3, st.tick, sid)
    st.n["ends"] += 1
    st.note(2, st.tick, sid, s.turns, s.node if s.node is not None else -1)
    st.tick += 1
    _prune(st)
    return True


def _would_arm(st):
    """The frontier count if the rule would arm now, else None: at least MIN_AT_T sessions sit idle at it, they have
    outlived the gaps seen so far (survival product < ALPHA), and none of them is running (going past it now)."""
    if st.off or not st.frontier:
        return None
    p, n = 1.0, 0
    for sid in st.at.get(st.frontier, ()):
        s = st.sess[sid]
        if s.running:
            return None
        n += 1
        p *= st.survival(st.tick - s.end)
    return st.frontier if n >= MIN_AT_T and p < ALPHA else None


def _arm(st):
    if st.armed is None and not st.off:
        t = _would_arm(st)
        if t is not None:
            st.armed = t
            st.note(4, st.tick, t)


def _resident(core, node):
    """Whether the node's FULL value is on the device; None when the node is gone from the tree (the core's KeyError
    for an unknown id; anything else propagates)."""
    try:
        return not core.is_full_device_evicted(node)
    except KeyError:
        return None


def _is_done(st, s, t=None):
    t = st.armed if t is None else t
    return (t is not None and not st.off and not s.running and s.turns == t
            and st.survival(st.tick - s.end) <= BETA)


def split(cache, t=None, mutate=True):
    """(done, keep): end nodes on the device of the done sessions and of every other session not running, for
    terminal count ``t`` (default: the armed one; arming first when ``mutate``). A tail lever N1 keeps is in neither:
    its soft lock already keeps the walk off it, and only N1's loop releases it. ``mutate`` False reads only (the
    pre-backup seam); True also drops end nodes found demoted or gone."""
    st = cache._haz
    if mutate:
        _arm(st)
    t = st.armed if t is None else t
    if t is None or st.off:
        return [], []
    core, kept = cache.tree_core, getattr(cache, "_n1_locks", None) or ()
    done, keep = [], []
    for s in st.sess.values():
        if s.running or s.node is None:
            continue
        if not _resident(core, s.node):
            if mutate:  # demoted or gone: not a candidate until its next turn ends (a load-back is its next turn)
                s.node = None
            continue
        if s.node in kept:
            continue
        (done if _is_done(st, s, t) else keep).append(s.node)
    return done, keep


def _n1_done_tails(cache, st, t=None):
    """The tails lever N1 keeps whose session is done, in N1's order (oldest first)."""
    out = []
    for node in getattr(cache, "_n1_locks", None) or ():
        s = st.sess.get(st.index.get(node, -1))
        if s is not None and _is_done(st, s, t):
            out.append(node)
    return out


def _full_only(params, satisfied):
    """A request for the FULL pool alone, without an allocator callback: the only one this lever steers (a request that
    also asks windows or states is served by stock's walks of those components after the FULL walk, which a changed
    FULL order could make free more; a callback serves a joint target)."""
    return (params is not None and satisfied is None and params.num_tokens > 0 and not params.mamba_num
            and not any(params.window_num_tokens.values()))


class request:
    """One steering decision for a whole eviction request, its retries included: lever N1's short-eviction loop runs
    inside it, so a retry whose remaining request has become FULL-only keeps the original request's eligibility, the
    one n1_next reads (Codex review r4). No-op on a cache without this lever."""

    def __init__(self, cache, params, satisfied):
        self.st, self.params, self.satisfied, self.saved = getattr(cache, "_haz", None), params, satisfied, None

    def __enter__(self):
        st = self.st
        if st is not None:
            self.saved = (st.full_only, st.scope)
            st.full_only = _full_only(self.params, self.satisfied)
            st.scope += 1
        return self

    def __exit__(self, *exc):
        if self.st is not None:
            self.st.full_only, self.st.scope = self.saved
        return False


def _full_short(cache, params, demand, satisfied, result):
    """Whether lever N1's loop is releasing for a FULL-only request still short (its own stop rule, n1hk._n1_short,
    FULL part)."""
    st = cache._haz
    if result is None or not _full_only(params, satisfied):
        return False  # a mixed request or an allocator callback: N1 keeps its own order
    if demand is not None and st.full in demand:
        return cache._pool_available(st.full) < demand[st.full]
    return result.num_tokens_evicted < params.num_tokens


class _Pins:
    """FULL pins on ``nodes`` for the length of a with-block; every pin taken is released, also when taking one or the
    block raises (the first error is the one raised)."""

    def __init__(self, core, nodes):
        self.core, self.nodes, self.taken = core, nodes, []

    def _release(self):
        err = None
        while self.taken:
            node = self.taken.pop()
            try:
                self.core.dec_full_pin(node)
            except BaseException as exc:  # noqa: BLE001 - keep releasing, raise the first
                err = err or exc
        return err

    def __enter__(self):
        try:
            for n in self.nodes:
                self.core.inc_full_pin(n)
                self.taken.append(n)
        except BaseException:
            self._release()
            raise
        return self

    def __exit__(self, kind, exc, tb):
        err = self._release()
        if err is not None and exc is None:
            raise err
        return False


def n1_next(cache, params=None, demand=None, satisfied=None, result=None):
    """The soft lock lever N1's short-eviction loop releases next: while the FULL pool is short, a done session's
    tail (N1's order among them), else N1's own oldest. The loop reads it once a release, with its own arguments."""
    locks = cache._n1_locks
    st = getattr(cache, "_haz", None)
    if st is not None and not st.off and _full_short(cache, params, demand, satisfied, result):
        _arm(st)
        tails = _n1_done_tails(cache, st)
        if tails:
            st.n["n1_done"] += 1
            st.note(6, st.tick, tails[0])
            return tails[0]
    node = next(iter(locks))
    if st is not None:
        st.n["n1_old"] += 1
        st.note(7, st.tick, node)
    return node


def _chain_of(core, node):
    """The node and its ancestors up to the first that keeps another child, node first, with each node's FULL tokens
    (what the walk demotes with a leaf when nothing else holds its parent; the pre-backup seam's chain_of)."""
    chain, sizes = [], []
    for info in reversed(core.collect_path_info([node])[0]):
        if chain and info.num_children != 1:
            break
        chain.append(info.node_id)
        sizes.append(info.full_value_len or 0)
    return chain, sizes


def victims(cache, core, full, depth, limit):
    """The FULL victims this cache's next FULL-only evictions take, in their order, each as (chain, sizes) of
    _chain_of, until ``depth`` FULL tokens or ``limit`` victims: stock's walk under the pins this lever would hold now;
    then, under lever N1, the done sessions' tails it keeps (its loop releases those first); stock's walk without pins
    (with nothing to pin, that walk comes first); N1's other tails in its own order. The victim seam of the pre-backup
    lever (bv_sched/pbk2.py walk_victims' signature and contract): reads only, nothing evicted, no walk left open, pins
    released, this lever's state as found (it predicts the arming it would do, and does not arm)."""
    st = getattr(cache, "_haz", None)
    t = None
    if st is not None and not st.off:
        t = st.armed if st.armed is not None else _would_arm(st)
    out, seen, total = [], set(), [0]

    def take(node):
        chain, sizes = _chain_of(core, node)
        total[0] += max(sum(sizes), 1)
        seen.update(chain)
        out.append((chain, sizes))

    def peek():
        tracker = {c: 0 for c in cache.tree_components}
        core.evict_device_start(full, depth)
        try:
            while total[0] < depth and len(out) < limit:
                tracker[full] = total[0]
                step = core.evict_device_next_node(full, tracker)
                cache._apply_eviction_result(step)  # a FULL selection frees nothing; consumed as stock does
                if step.node_id is None:
                    break
                if step.node_id not in seen:
                    take(step.node_id)
        finally:
            core.evict_device_end(full)

    def tails(nodes):
        for node in nodes:
            if total[0] >= depth or len(out) >= limit:
                return
            if node not in seen:
                take(node)

    done, keep = split(cache, t, mutate=False) if t is not None else ([], [])
    n1_done = _n1_done_tails(cache, st, t) if t is not None else []
    if (done or n1_done) and keep:  # the walk under pins, N1's done tails, then the walk without pins
        with _Pins(core, keep):
            peek()
        tails(n1_done)
        peek()
    else:  # nothing pinned: stock's walk, then N1's done tails
        peek()
        tails(n1_done)
    tails(list(getattr(cache, "_n1_locks", None) or ()))
    return out


def attach(cache, cls, attrs, say):
    """Add the lever's methods to the claim's class attributes; on a cache without the calls it needs it stays off."""
    if not HAZ_ON:
        say("HAZ off: stock eviction order")
        return None
    core = getattr(cache, "tree_core", None)
    if core is None or not all(hasattr(core, a) for a in _NEED_CORE) or not all(
            hasattr(cache, a) for a in _NEED_CACHE):
        say("HAZ: this cache lacks the FULL pin / path calls or the device walk; stock eviction order kept")
        return None
    from sglang.srt.mem_cache.kv.plan import TREE_TOKEN

    full = cache.slot_id(TREE_TOKEN)
    if full is None:
        say("HAZ: this tree keeps no token slot; stock eviction order kept")
        return None
    rank = 0
    try:
        if getattr(cache, "tp_group", None) is not None:
            import torch.distributed as dist

            rank = int(dist.get_rank(group=cache.tp_group))
    except Exception:
        rank = -1
    st = _State(full)
    cache._haz = st
    prev_checkpoint = attrs.get("checkpoint") or getattr(cls, "checkpoint")
    prev_release = attrs.get("on_release") or getattr(cls, "on_release")
    prev_reset = attrs.get("reset") or getattr(cls, "reset")
    prev_walk = attrs.get("_evict_device_walk") or getattr(cls, "_evict_device_walk")
    prev_evict = attrs.get("_evict") or getattr(cls, "_evict")
    was = [None, False]  # what the log last said: armed T, off

    def report(when):
        _say_line(st, say, rank, when)

    def changed():
        if (st.armed, st.off) != tuple(was):
            was[:] = [st.armed, st.off]
            report("disarmed: a session went past the terminal count" if st.off else "armed")

    def checkpoint(self, req, *, up_to, **kwargs):
        out = prev_checkpoint(self, req, up_to=up_to, **kwargs)
        if self.disable:
            return out
        node = getattr(req, "last_node", None)
        if req.finished():
            st.final[req.rid] = node
        else:
            if req.rid not in st.live:
                _link(self, st, req, node)
            st.prompt[req.rid] = node
        changed()
        return out

    def on_release(self, req, **kwargs):
        out = prev_release(self, req, **kwargs)
        if not self.disable and _end(self, st, req, bool(kwargs.get("checkpointed", False))):
            changed()
            if st.n["ends"] % PRINT_EVERY == 0:
                report("running")
        return out

    def reset(self):
        # A flush empties the tree: the sessions and their nodes go; what the slice showed (gaps, frontier, terminal
        # count, disarm) stays for the engine's life.
        if st.n["ends"]:
            report("reset")
        st.sess.clear()
        st.index.clear()
        st.live.clear()
        st.prompt.clear()
        st.final.clear()
        st.at.clear()
        st.note(5, st.tick)
        return prev_reset(self)

    def _evict_device_walk(self, ct, walk_quota, request_cnt, tracker, target_reached, demand, satisfied):
        if ct != st.full or st.off or self.disable or not st.full_only:
            # Stock's order for the other components, and for a FULL walk of a request that also asks windows or
            # states, or that carries an allocator callback (see _full_only).
            return prev_walk(self, ct, walk_quota, request_cnt, tracker, target_reached, demand, satisfied)
        st.n["walks"] += 1
        done, keep = split(self)
        changed()
        n1_done = bool(_n1_done_tails(self, st)) if getattr(self, "_n1_locks", None) else False
        if not (done or n1_done) or not keep:
            return prev_walk(self, ct, walk_quota, request_cnt, tracker, target_reached, demand, satisfied)
        st.n["steered"] += 1
        st.n["pins"] += len(keep)
        st.note(8, st.tick, len(keep), *done)
        core = self.tree_core
        with _Pins(core, keep):
            prev_walk(self, ct, walk_quota, request_cnt, tracker, target_reached, demand, satisfied)
        st.n["done_taken"] += sum(1 for n in done if _resident(core, n) is False)
        if tracker[ct] < walk_quota and not target_reached(ct):
            if n1_done:
                # Lever N1's short-eviction loop (its _evict, around this walk) releases a done tail next and walks
                # again; stock's order for the live sessions waits until no done tail is kept.
                st.n["n1_first"] += 1
                st.note(10, st.tick, tracker[ct])
                return None
            st.n["fallbacks"] += 1
            st.note(9, st.tick, tracker[ct])
            prev_walk(self, ct, walk_quota, request_cnt, tracker, target_reached, demand, satisfied)
        return None

    def _evict(self, params, *args, **kwargs):
        # Records whether this eviction asks the FULL pool alone; reads nothing else (no lock, no walk). Inside a
        # request scope (lever N1's loop) the scope's decision stands.
        if st.scope:
            return prev_evict(self, params, *args, **kwargs)
        saved = st.full_only
        st.full_only = _full_only(params, kwargs.get("satisfied"))
        try:
            return prev_evict(self, params, *args, **kwargs)
        finally:
            st.full_only = saved

    attrs["checkpoint"] = checkpoint
    attrs["on_release"] = on_release
    attrs["reset"] = reset
    attrs["_evict"] = _evict
    attrs["_evict_device_walk"] = _evict_device_walk
    say(f"HAZ ON: finished sessions demoted first (armed once {MIN_AT_T}+ sessions idle at the frontier turn count "
        f"outlive the gaps seen, p < {ALPHA:g}; off for good at the first session past it); stock's FULL walk under "
        f"pins")
    return st
