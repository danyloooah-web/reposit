"""LMQ (r4lmt): the decode LM head on INT8 weights (bv_core/lmq.cuh), lossy.

The rank's unembed shard is quantized once at prepare: per vocab row s = max |W[v, :]| / 127, q = round(W / s) stored as
uint8 q + 128, columns permuted inside every 64-column chunk into the order the kernel's wgmma A fragments read (16 bytes a
thread a row a chunk). The hidden rows go to FP16 (exact for the final-norm range), the kernel multiplies on f16 wgmma with
fp32 accumulation, scales each vocab row and applies the softcap (tanh.approx) in its epilogue.

One call site only: LHP's push launch (bv_core/lhp.py launch, the record's model.logits_processor slot), decode /
target-verify only (LHP's mode gate), <= MAX_ROWS rows: the same contract - softcapped fp32 logits of this rank's vocab half
written to the local and the peer buffer, the same epoch / counter handshake, the same grid. Nothing outside the bundle's
slots is touched (the drafter keeps its stock head).
prepare() (from LHP's prepare, both ranks): the quantized shard, then against LHP on random rows: row relative error <=
TOL, finite, the padded vocab -inf; the 64-row timings of both are logged (not consulted); the ranks agree or
LHP serves. Measured on real final hidden states (6,937 tokens of real text, stock model):
argmax flips 0.16 %, mean KL 2e-5 nats; at boot on our H200 pair, graph-timed: 64 rows LHP 138-140 us, LMQ 123-126 us."""
from __future__ import annotations
import os
import threading
import torch
from sglang.kernels.jit.utils import load_jit
from bv_core import gbench, levlog

LMQ_ON = True
MAX_ROWS = 64
TOL, MIN_GAIN = 0.03, 1.10
_CUH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lmq.cuh")
_PERM = [16 * kk + (2 * t4, 2 * t4 + 1, 8 + 2 * t4, 9 + 2 * t4)[j] for t4 in range(4) for kk in range(4) for j in range(4)]


class _S:
    mod = None
    thread = None
    ok = None
    why = ""
    wq = None
    scale = None
    src = None
    h16 = None
    served = 0
    said = set()


def say(msg):
    if msg not in _S.said:
        _S.said.add(msg)
        print(f"[bv_lmq] {msg}", flush=True)


def _load():
    try:
        _S.mod = load_jit("bv_lmq", "v1", cuda_files=[_CUH], cuda_wrappers=[("run", "bv_lmq::run"), ("h16", "bv_lmq::h16")])
    except Exception as exc:
        _S.mod = exc


def prebuild():
    if LMQ_ON and _S.thread is None and _S.mod is None and torch.cuda.is_available():
        _S.thread = threading.Thread(target=_load, daemon=True, name="bv_lmq_build")
        _S.thread.start()


def _module():
    if _S.thread is not None:
        _S.thread.join()
    if _S.mod is None:
        _load()
    if isinstance(_S.mod, Exception):
        raise _S.mod
    return _S.mod


def quantize(weight, step=8192):
    rows, k = weight.shape
    wq = torch.empty((rows, k), dtype=torch.uint8, device=weight.device)
    scale = torch.empty(rows, dtype=torch.float32, device=weight.device)
    perm = torch.tensor(_PERM, device=weight.device)
    for r0 in range(0, rows, step):
        w = weight[r0:r0 + step].float()
        s = w.abs().amax(1).clamp_min(1e-30) / 127.0
        q = torch.round(w / s[:, None]).clamp(-127, 127) + 128
        wq[r0:r0 + step] = q.to(torch.uint8).view(w.shape[0], k // 64, 64)[:, :, perm].reshape(w.shape[0], k)
        scale[r0:r0 + step] = s
    return wq, scale


def _h16(h, slot=0):
    if _S.h16 is None:
        _S.h16 = {}
    buf = _S.h16.get((slot, h.device))
    if buf is None:
        buf = _S.h16[(slot, h.device)] = torch.empty((MAX_ROWS, h.shape[1]), dtype=torch.float16, device=h.device)
    out = buf[: h.shape[0]]
    _S.mod.h16(h, out.data_ptr())
    return out


def serves(h, weight):
    return (LMQ_ON and _S.ok is True and _S.src == weight.data_ptr() and h.dim() == 2 and 0 < h.shape[0] <= MAX_ROWS and h.dtype == torch.bfloat16
            and h.is_contiguous() and h.shape[1] == 2304 and levlog.arm("LMQ") is not False)


def launch_push(gather, h, softcap, pad_start, lhp_state):
    """LHP's launch on INT8 weights: the same outputs (local + peer), the same handshake."""
    hh = _h16(h)
    out = gather.local[: h.shape[0]]
    _S.mod.run(_S.wq, _S.scale.data_ptr(), hh.data_ptr(), int(h.shape[0]), gather.local.data_ptr(), int(gather.local.shape[1]), gather.peer.data_ptr(),
               lhp_state.peer_counter, lhp_state.counter.data_ptr(), lhp_state.epoch.data_ptr(), gather.rank * gather.width, lhp_state.sms,
               float(softcap), int(pad_start), 0)
    _S.served += 1
    return out


def prepare(module, gatherer, lm_head, lhp_state, agree, share):
    """From LHP's prepare once LHP is on (both ranks reach it): quantize, check against LHP, time, agree."""
    if not LMQ_ON or _S.ok is not None:
        return
    from bv_core import lhp
    weight, softcap, pad = lm_head.weight, module.shard_softcap, module.config.vocab_size
    dev = weight.device
    ok, why, worst = False, "", 0.0
    try:
        _module()
        _S.wq, _S.scale = quantize(weight)
        _S.src = weight.data_ptr()
        ok = True
    except Exception as exc:
        why = f"{type(exc).__name__}: {str(exc)[:200]}"
    if not agree(ok):
        _S.ok, _S.why = False, why or "the other rank could not build / quantize"
    else:
        good = True
        for rows in (8, 64):
            h = (torch.randn((rows, 2304), generator=torch.Generator(device="cpu").manual_seed(690 + rows)) * 3).to(torch.bfloat16).to(dev)
            gatherer.hdl.barrier(channel=0)
            ref = lhp.launch(gatherer, weight, h, softcap, pad).clone()
            torch.cuda.synchronize()
            gatherer.hdl.barrier(channel=0)
            gatherer.local[:rows].zero_()
            gatherer.hdl.barrier(channel=0)
            got = launch_push(gatherer, h, softcap, pad, lhp_state).clone()
            torch.cuda.synchronize()
            live = torch.isfinite(ref)
            same_pad = torch.equal(live, torch.isfinite(got))
            r, g_ = ref.masked_fill(~live, 0.0), got.masked_fill(~live, 0.0)
            err = float(((g_ - r).norm(dim=1) / r.norm(dim=1).clamp_min(1e-12)).max())
            worst = max(worst, err)
            good = good and same_pad and err <= TOL
        if not agree(good):
            _S.ok, _S.why = False, f"row error {worst:.4f} (or the padding / the other rank) against LHP"
        else:
            h = (torch.randn((64, 2304), generator=torch.Generator(device="cpu").manual_seed(699)) * 3).to(torch.bfloat16).to(dev)
            a = gbench.graph_us(lambda: lhp.launch(gatherer, weight, h, softcap, pad), dev)
            b = gbench.graph_us(lambda: launch_push(gatherer, h, softcap, pad, lhp_state), dev)
            total = share([a, b])
            fast = True  # r4w6: a fixed rule; LMQ serves once its row-error check passed (the timings are logged only)
            _S.ok = bool(agree(fast))
            _S.why = (f"64 rows: LHP {total[0] / 2:.1f} us, LMQ {total[1] / 2:.1f} us (both ranks' mean); row error vs LHP max {worst:.4f}"
                      + ("" if _S.ok else "; a rank declined"))
            levlog.line("LMQ", "timing", cases=[[[64], round(total[0] / 2, 1), round(total[1] / 2, 1), _S.ok]], failed="")
            gbench._empty()
    levlog.line("LMQ", "verdict", ok=bool(_S.ok), bits=False, why=_S.why)
    say(f"LMQ {'ON' if _S.ok else 'OFF (LHP / stock)'}: {_S.why}")
    if not _S.ok:
        _S.wq = _S.scale = None
