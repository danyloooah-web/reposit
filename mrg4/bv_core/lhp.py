import os
import torch
from bv_core import gbench, levlog, logits

LHP_ON = True
ROWS = (1, 8, 40, 64, 72, 96, 128)
MAX_ROWS = 128
MIN_GAIN, REPEATS = 1.03, 3
_CUH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lhp.cuh")


class _S:
    mod = None
    ok = None
    why = ""
    wins = ()
    served = 0
    started = False
    mode = False
    sms = 0
    epoch = None
    counter = None
    peer_counter = 0
    hdl = None
    out = None
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_lhp] {msg}", flush=True)


def _module():
    if _S.mod is None:
        from sglang.kernels.jit.utils import load_jit
        _S.mod = load_jit("bv_lhp", "", cuda_files=[_CUH], cuda_wrappers=[("run", "bv_lhp::run")])
    return _S.mod


def _quant_applies(lm_head):
    from sglang.srt.layers.logits_processor import should_apply_lm_head_quant_method
    return should_apply_lm_head_quant_method(lm_head, getattr(lm_head, "quant_method", None))


def takes(h, weight):
    return (LHP_ON and _S.ok is True and h.dim() == 2 and 0 < h.shape[0] <= MAX_ROWS and h.dtype == torch.bfloat16 and h.is_contiguous() and h.shape[1] == weight.shape[1] and h.data_ptr() % 16 == 0
            and min(ROWS, key=lambda s: abs(s - h.shape[0])) in _S.wins)


def launch(gather, weight, h, softcap, pad_start):
    from bv_core import lmq
    if lmq.serves(h, weight):
        return lmq.launch_push(gather, h, softcap, pad_start, _S)
    out = gather.local[: h.shape[0]]
    _S.mod.run(weight, h, gather.local, gather.peer.data_ptr(), _S.peer_counter, _S.counter.data_ptr(), _S.epoch.data_ptr(), gather.rank * gather.width, _S.sms, float(softcap), int(pad_start))
    return out


class _Tagged:
    def __init__(self, gather):
        self.gather, self.tag = gather, None

    def __call__(self, x):
        if self.tag is not None and x.data_ptr() == self.tag.data_ptr() and x.shape == self.tag.shape:
            out, self.tag = self.tag, None
            return out
        return self.gather(x)


def wire(fast, gatherer, softcap):
    tagged = _Tagged(gatherer)
    stock_head = type(fast)._compute_lm_head
    pad = fast.config.vocab_size
    def head(hidden_states, lm_head, embedding_bias=None, *, out=None):
        weight = getattr(lm_head, "weight", None)
        if (_S.mode and embedding_bias is None and weight is not None and not (hasattr(lm_head, "set_lora") and hasattr(lm_head, "apply_lora")) and not _quant_applies(lm_head) and fast.logit_scale is None
                and weight.shape[0] == gatherer.width and takes(hidden_states, weight)):
            tagged.tag = launch(gatherer, weight, hidden_states, softcap, pad)
            _S.served += 1
            return tagged.tag
        return stock_head(fast, hidden_states, lm_head, embedding_bias, out=out)
    fast._logits_gatherer = tagged
    fast._compute_lm_head = head


def _diagnose(rows, ref, got, gatherer, pad, softcap):
    try:
        ne = ref.view(torch.int32) != got.view(torch.int32)
        w, r = gatherer.width, gatherer.rank
        own, peer = ne[:, r * w:(r + 1) * w], ne[:, (1 - r) * w:(2 - r) * w]
        i = ne.nonzero()[0].tolist() if bool(ne.any()) else [0, 0]
        say(f"LHP mismatch at {rows} rows on rank {r}: {int(own.sum())} own-half words, {int(peer.sum())} peer-half words, {int(ne.any(1).sum())} rows, first [{i[0]},{i[1]}] ref {ref[i[0], i[1]].item():.9g} got {got[i[0], i[1]].item():.9g}; pad {pad} of {2 * w}, softcap {softcap}, weight {w} x 2304")
    except Exception as exc:
        say(f"LHP mismatch at {rows} rows (no detail: {type(exc).__name__})")


def prepare(module, gatherer, lm_head):
    import torch.distributed as dist
    from sglang.srt.distributed.parallel_state import get_tp_group
    if not LHP_ON or _S.ok is not None:
        return False
    tp = get_tp_group()
    dev, why, cases, fine = lm_head.weight.device, "", [], False
    def agree(ok):
        flag = torch.tensor([int(ok)], device=dev)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=tp.device_group)
        return bool(flag.item())
    def share(values):
        t = torch.tensor(values, dtype=torch.float64, device=dev)
        dist.all_reduce(t, op=dist.ReduceOp.SUM, group=tp.device_group)
        return t.tolist()
    weight, softcap, pad = lm_head.weight, module.shard_softcap, module.config.vocab_size
    try:
        if _quant_applies(lm_head):
            raise ValueError("a quantized lm_head")
        if weight.dtype != torch.bfloat16 or weight.dim() != 2 or weight.shape[1] != 2304 or softcap is None or module.logit_scale is not None or getattr(module, "defer_verify_gather", False) or getattr(module, "sharded_verify", False):
            raise ValueError(f"lm_head shard {tuple(weight.shape)} {weight.dtype}, softcap {softcap}, logit_scale {module.logit_scale}")
        _S.sms = torch.cuda.get_device_properties(dev).multi_processor_count
        if gatherer.extra is None:
            raise ValueError("LG1's allocation has no spare words")
        _S.counter, _S.peer_counter = gatherer.extra[0][:1], gatherer.extra[1]
        _S.counter.zero_()
        _S.epoch = torch.zeros(2, dtype=torch.int32, device=dev)
        _module()
        fine = True
    except Exception as exc:
        why = f"{type(exc).__name__}: {str(exc)[:240]}"
    sms = torch.tensor([_S.sms, -_S.sms] if fine else [0, 0], device=dev)
    dist.all_reduce(sms, op=dist.ReduceOp.MAX, group=tp.device_group)
    fine = fine and int(sms[0]) == -int(sms[1]) == _S.sms
    if not agree(fine):
        _S.ok = False
    else:
        _S.started = True
        good, stock_head = True, type(module)._compute_lm_head
        refs = {}
        for rows in ROWS:
            h = (torch.randn((rows, 2304), generator=torch.Generator(device="cpu").manual_seed(680 + rows)) * 3).to(torch.bfloat16).to(dev)
            x = stock_head(module, h, lm_head)
            for _ in range(REPEATS):
                gatherer.hdl.barrier(channel=0)
                ref = gatherer(x).clone()
                ref[..., pad:] = float("-inf")
                gatherer.local[:rows].zero_()
                gatherer.hdl.barrier(channel=0)
                got = launch(gatherer, weight, h, softcap, pad)
                torch.cuda.synchronize()
                if not torch.equal(ref.view(torch.int32), got.view(torch.int32)):
                    if good:
                        _diagnose(rows, ref, got, gatherer, pad, softcap)
                    good = False
            refs[rows] = h
        if not agree(good):
            why = "the launch differs from stock's GEMM + softcap + LG1's push" if not good else "the other rank's check failed"
            _S.ok = False
        else:
            times = []
            for rows in ROWS:
                a = gbench.graph_us(lambda h=refs[rows]: _chain(module, stock_head, gatherer, lm_head, h, softcap), dev)
                b = gbench.graph_us(lambda h=refs[rows]: launch(gatherer, weight, h, softcap, pad), dev)
                times += [a, b]
                gbench._empty()
            total = share(times)
            cases = [[[rows], round(total[2 * i] / 2, 1), round(total[2 * i + 1] / 2, 1), total[2 * i] >= MIN_GAIN * total[2 * i + 1]] for i, rows in enumerate(ROWS)]
            _S.wins = tuple(c[0][0] for c in cases if c[3])
            levlog.line("LHP", "timing", cases=cases, failed="")
            why = "stock GEMM + softcap + LG1 push / LHP us: " + ", ".join(f"{c[0][0]}: {c[1]} / {c[2]}" for c in cases) + f"; serves near {_S.wins}"
            _S.ok = bool(_S.wins)
    levlog.line("LHP", "verdict", ok=bool(_S.ok), why=why)
    say(f"LHP {'ON' if _S.ok else 'OFF (LG1 + stock)'}: {why}")
    if _S.ok:
        from bv_core import lmq
        lmq.prepare(module, gatherer, lm_head, _S, agree, share)
    return _S.ok


def _chain(module, stock_head, gatherer, lm_head, h, softcap):
    x = stock_head(module, h, lm_head)
    return gatherer(x)
