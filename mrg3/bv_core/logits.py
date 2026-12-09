import copy
import torch
import triton
import triton.language as tl
from bv_core import symm
from bv_sched import rf_late  # lever RFL: the late fence's wait, first in the target logits node

LG1_ON = True
LG1_MAX_TOKENS = 128
LG1_BLOCK = 1024
SPARE = 64
LG1_WARPS = 8
LGB_ON = True


def _say(msg):
    print(f"[bv_logits] {msg}", flush=True)


def _capturing():
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


@triton.jit
def _push_shard(X, Local, Peer, W, x_stride, out_stride, col0, BLOCK: tl.constexpr):
    row = tl.program_id(1).to(tl.int64)
    c = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = c < W
    v = tl.load(X + row * x_stride + c, mask=m)
    off = row * out_stride + col0 + c
    tl.store(Local + off, v, mask=m)
    tl.store(Peer + off, v, mask=m)


def push_rows(x, local, peer, col0, block=None, warps=None):
    t, w = x.shape
    block = block or LG1_BLOCK
    _push_shard[(triton.cdiv(w, block), t)](x, local, peer, w, x.stride(0), local.stride(0), col0, block,
                                            num_warps=warps or LG1_WARPS)


class _PushGather:
    def __init__(self, stock_gatherer, width, local, peer, hdl, rank):
        self.stock = stock_gatherer
        self.width = width
        self.local, self.peer, self.hdl, self.rank = local, peer, hdl, rank
        self.extra = None

    def takes(self, x):
        return (x.dtype == torch.float32 and x.dim() == 2 and x.is_contiguous() and x.shape[1] == self.width
                and 0 < x.shape[0] <= self.local.shape[0] and x.data_ptr() % 16 == 0)

    def __call__(self, x):
        if not self.takes(x):
            return self.stock(x)
        push_rows(x, self.local, self.peer, self.rank * self.width)
        self.hdl.barrier(channel=0)
        return self.local[: x.shape[0]]


def _build(module, width, device):
    import torch.distributed as dist
    import torch.distributed._symmetric_memory as symm_mem
    from sglang.srt.distributed.parallel_state import get_tp_group
    tp = get_tp_group()
    if tp.world_size != 2:
        return None, f"TP world {tp.world_size} (LG1 is the TP2 push)"
    def agree(ok):
        flag = torch.tensor([1 if ok else 0], dtype=torch.int32, device=device)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=tp.device_group)
        return int(flag.item()) == 1
    why, gatherer = "", None
    g = torch.Generator(device="cpu").manual_seed(1234 + tp.rank_in_group)
    x = (torch.randn(8, width, generator=g) * 7).to(device)
    try:
        with torch.inference_mode(False), torch.no_grad():
            raw = symm_mem.empty((LG1_MAX_TOKENS * 2 * width + SPARE,), dtype=torch.float32, device=device)
            buf = raw[: LG1_MAX_TOKENS * 2 * width].view(LG1_MAX_TOKENS, 2 * width)
        with symm.no_multicast():
            hdl = symm_mem.rendezvous(raw, group=tp.device_group)
        rank = hdl.rank
        if rank != tp.rank_in_group:
            raise RuntimeError(f"symm_mem rank {rank} != TP rank {tp.rank_in_group}")
        peer_raw = hdl.get_buffer(1 - rank, (LG1_MAX_TOKENS * 2 * width + SPARE,), torch.float32)
        peer = peer_raw[: LG1_MAX_TOKENS * 2 * width].view(LG1_MAX_TOKENS, 2 * width)
        push_rows(x, buf, buf, rank * width)
        torch.cuda.synchronize(device)
        gatherer = _PushGather(module._logits_gatherer, width, buf, peer, hdl, rank)
        gatherer.extra = (raw[LG1_MAX_TOKENS * 2 * width:].view(torch.int32), peer_raw.data_ptr() + LG1_MAX_TOKENS * 2 * width * 4)
    except Exception as e:
        why = f"{type(e).__name__}: {str(e)[:200]}"
    if not agree(gatherer is not None):
        return None, why or "the other rank's LG1 allocation failed"
    same = False
    try:
        impl = gatherer(x).clone()
        ref = module._logits_gatherer(x).clone()
        same = torch.equal(impl, ref)
        if not same:
            why = f"self-test differs from stock's gather (max |d| {(impl - ref).abs().max().item():.3e})"
    except Exception as e:
        why = f"{type(e).__name__}: {str(e)[:200]}"
    if not agree(same):
        return None, why or "the other rank's LG1 self-test failed"
    return gatherer, None


class _NoCopy:
    def __init__(self, module, gatherer):
        self.module, self.gatherer = module, gatherer
        self.stock = type(module)._copy_logits_to_buffer
        self.local = gatherer.local

    def __call__(self, logits, logits_metadata, use_buffer=True, softcap=None):
        local = self.local
        if (LGB_ON and softcap is None and logits.dtype == torch.float32 and logits.dim() == 2
                and logits.data_ptr() == local.data_ptr() and logits.stride() == local.stride()
                and logits.shape[0] <= local.shape[0] and logits.shape[1] == local.shape[1] == self.module.vocab_size):
            return logits
        return self.stock(self.module, logits, logits_metadata, use_buffer=use_buffer, softcap=softcap)


class _LogitsNode:
    def __init__(self, module, stock):
        self.module, self.stock = module, stock
        self.fast = None
        self.tried = False

    def _prepare_fast(self, lm_head):
        self.tried = True
        if not getattr(self.module, "use_fp32_lm_head", False) or not getattr(
                self.module, "do_tensor_parallel_all_gather", False):
            _say("LG1 OFF: not the FP32 TP-gathered logits path")
            return
        weight = getattr(lm_head, "weight", None)
        if weight is None or weight.dim() != 2:
            _say("LG1 OFF: no lm_head weight shard")
            return
        width = int(weight.shape[0])
        gatherer, why = _build(self.module, width, weight.device)
        if gatherer is None:
            _say(f"LG1 OFF: {why}")
            return
        fast = copy.copy(self.module)
        fast._logits_gatherer = gatherer
        if (LGB_ON and isinstance(gatherer, _PushGather)
                and 2 * width == getattr(self.module, "vocab_size", -1)):
            fast._copy_logits_to_buffer = _NoCopy(fast, gatherer)
            _say(f"LGB ON: the gathered logits are next_token_logits directly (vocab {2 * width}, no buffer copy)")
        else:
            _say(f"LGB OFF: not LG1's push gatherer, or 2 x shard width {2 * width} != vocab_size "
                 f"{getattr(self.module, 'vocab_size', None)}")
        self.fast = fast
        self._lhp(fast, gatherer, lm_head)
        _say(f"LG1 push logits gather ON: shard width {width}, up to {LG1_MAX_TOKENS} rows, "
             f"{LG1_MAX_TOKENS * 2 * width * 4 / 2**20:.0f} MiB symmetric buffer; self-test equal on both ranks")

    def _lhp(self, fast, gatherer, lm_head):
        if not isinstance(gatherer, _PushGather):
            return
        from bv_core import lhp
        try:
            if lhp.prepare(self.module, gatherer, lm_head):
                lhp.wire(fast, gatherer, self.module.shard_softcap)
        except Exception as exc:
            if lhp._S.started:
                raise
            lhp._S.ok = False
            _say(f"LHP OFF: {type(exc).__name__}: {str(exc)[:200]}")

    def __call__(self, input_ids, hidden_states, lm_head, *args, **kwargs):
        if LG1_ON and not self.tried and not _capturing():
            self._prepare_fast(lm_head)
        if self.fast is None:
            return self.stock(input_ids, hidden_states, lm_head, *args, **kwargs)
        from bv_core import lhp
        mode = getattr(kwargs.get("logits_metadata", args[0] if args else None), "forward_mode", None)
        lhp._S.mode = mode is not None and bool(mode.is_decode() or mode.is_target_verify())
        try:
            return type(self.module).forward(self.fast, input_ids, hidden_states, lm_head, *args, **kwargs)
        finally:
            lhp._S.mode = False


def prepare_logits(module):
    from bv_core import lmq
    lmq.prebuild()
    if type(module).__name__ != "Inkling2LogitsProcessor":
        raise TypeError(f"bv_logits serves Inkling2LogitsProcessor, got {type(module).__name__}")
    return _LogitsNode(module, stock=module.forward)


def forward_logits(prepared, *args, **kwargs):
    # lever RFL: wait here for the result readbacks recorded by rf2.py, ahead of the verify epilogue. The metadata is
    # the 4th argument (input_ids, hidden_states, lm_head, logits_metadata), as _LogitsNode reads it.
    mode = getattr(kwargs.get("logits_metadata", args[3] if len(args) > 3 else None), "forward_mode", None)
    rf_late.enter(verify=bool(mode is not None and mode.is_target_verify()))
    return prepared(*args, **kwargs)
