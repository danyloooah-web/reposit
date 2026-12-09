"""GRS: the HiCache ready-count round over stock's shared-memory exchange (stack-k11, main, 2026-12-04).

Stock's UnifiedRadixCache._sync_hicache_ready_counts runs on every scheduler pass. Unless SGLANG_OPT_SCHEDULER_SHM_SYNC
is set (the arena leaves it unset, so its default, off, holds), its _shm_count_exchange() returns None and the round
MIN-reduces the ready counts and the reclaim digest over gloo, the largest CPU cost of a pass on a scheduler pinned to
one vCPU. GR skipped that round from a local queue check, which can split the ranks (Codex review 12-04: a load ack
queued on one rank only). GRS keeps every round of stock and changes only its transport: this tree cache's
_shm_count_exchange returns stock's own ShmTagExchange, so stock's own method takes its shared-memory branch. Every rank
joins every round, as in stock; the digest assertion and the MIN of each column are stock's code; the values returned
equal the gloo reduce's. The exchange is built here, while the tree cache is built, the same point on every rank (its
constructor and in_the_same_node_as are collectives). Layouts stock would not serve this way keep stock's round."""

STATS = {"built": 0}


def _group(cache):
    """Stock's _shm_count_exchange group choice (unified_radix_cache.py:4280-4296), or None where stock keeps gloo."""
    import torch.distributed as dist

    if not dist.is_initialized():
        return None
    # A storage tier (L3) widens each rank's row by its own pool count and can detach on one rank only, which would
    # send the ranks to different transports (Codex review 12-04): GRS serves the L2-only layout alone.
    if getattr(cache, "enable_storage", False):
        return None
    if getattr(cache, "pp_size", 1) > 1 or getattr(cache, "cache_controller", None) is None:
        return None
    groups = [g for g in (getattr(cache, "attn_cp_group", None), getattr(cache, "attn_tp_group", None))
              if g is not None and dist.get_world_size(group=g) > 1]
    if len(groups) > 1:
        return None
    if groups:
        return groups[0]
    return cache.tp_group if getattr(cache, "tp_world_size", 1) > 1 else None


def attach(cls, cache, attrs, say):
    """Put stock's shared-memory exchange behind this cache's _shm_count_exchange, when stock's gloo round runs."""
    if not hasattr(cls, "_sync_hicache_ready_counts") or not hasattr(cls, "_shm_count_exchange"):
        say("GRS: this cache has no ready-count round with a shared-memory branch; stock's round kept")
        return
    group = _group(cache)
    if group is None:
        say("GRS: a storage tier, PP, or no single TP group of more than one rank holds this cache's round; "
            "stock's round kept")
        return
    from sglang.srt.distributed.parallel_state import in_the_same_node_as
    from sglang.srt.environ import envs
    from sglang.srt.managers.scheduler_components.shm_tag_exchange import ShmTagExchange
    from sglang.srt.runtime_context import get_device

    if envs.SGLANG_OPT_SCHEDULER_SHM_SYNC.get():
        say("GRS: SGLANG_OPT_SCHEDULER_SHM_SYNC is set, stock already exchanges through shared memory; nothing to do")
        return
    if get_device().sleep_on_idle:
        say("GRS: --sleep-on-idle is set (stock keeps gloo there: a sleeping rank 0 would leave its peers spinning); "
            "stock's round kept")
        return
    same = in_the_same_node_as(group, source_rank=0)
    if not all(same):
        say(f"GRS: the group spans hosts ({same}); stock's round kept")
        return
    exchange = ShmTagExchange(group, "bvgrs")
    STATS["built"] += 1

    def _shm_count_exchange(self):
        return exchange

    attrs["_shm_count_exchange"] = _shm_count_exchange
    attrs["_grs_exchange"] = exchange
    say(f"GRS ON: the HiCache ready-count round of every pass goes through stock's shared-memory exchange "
        f"({exchange.world} ranks, width {exchange.width}) instead of a gloo MIN reduce; same rounds, same values")
