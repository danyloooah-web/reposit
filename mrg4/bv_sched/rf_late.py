"""Lever RFL (rf2late): RF2's race fence, waited at the target logits node instead of the forward's start.

RF2 orders the scheduler's result readback (Scheduler._copy_result_to_cpu on copy_stream, reading views of the DSpark
verify epilogue's static buffers that the next verify replay rewrites) ahead of the next forward by making
forward_stream wait for copy_stream at every scheduler iteration's start, so each forward's first kernel waits for the
previous step's readback (~25 us idle per decode step in nsys). Those buffers are written only by the verify epilogue,
which runs after the target logits node of a later forward, so the fence keeps RF2's place for its event and moves the
wait to that node:
- record(copy_stream) at every scheduler iteration's start, where RF2 waited (rf2.py): the one event takes every
  readback queued on copy_stream so far;
- enter(), first in every call of the target logits node (logits.forward_logits): the current stream waits for the
  event's latest record. Eager, that is cudaStreamWaitEvent at the call; in a CUDA graph capture the external event
  becomes an event-wait node that takes the event's latest record when the graph is launched.
The logits path's first kernels are not launched with programmatic dependent launch, so the wait cuts no PDL edge.

Failure is loud: the event is created by a record outside any capture at its first use (graph runners warm every
shape eagerly before capturing), a first use inside a capture raises, and armed() lets the scheduler refuse to go on
when a forward ran while no logits call had ever waited, or (speculative decoding on) a decode step ran while no
TARGET_VERIFY logits call had ever waited, or the layer node witnessed a TARGET_VERIFY capture while no logits wait
was ever captured in one (eager warmup waits alone do not fence a graph's replays). A graph runner may capture late:
with no verify capture witnessed yet, the witness rule stays silent, so a late capture never stops the engine.
"""

from __future__ import annotations

import torch

_state = {"event": None, "waits": 0, "verify_waits": 0, "verify_captured_waits": 0, "verify_captures": 0}


def _require(ok: bool, why: str) -> None:
    if not ok:
        raise RuntimeError(f"RFL late fence: {why}")


def _event(stream):
    """The fence's one event, created by a record on `stream` at its first use, never inside a capture."""
    event = _state["event"]
    if event is None:
        _require(not torch.cuda.is_current_stream_capturing(),
                 "its event is first used inside a CUDA graph capture, which would keep no wait node")
        event = torch.cuda.Event(external=True)
        event.record(stream)
        _state["event"] = event
    return event


def record(copy_stream) -> None:
    """The event takes everything queued on copy_stream so far."""
    _event(copy_stream).record(copy_stream)


def enter(verify: bool) -> None:
    """The current stream waits for the event's latest record: eager at this call, captured as an external event-wait
    node resolved at the graph's launch. `verify`: this call is a TARGET_VERIFY forward's (counted on its own, since
    the verify epilogue is what rewrites the readback's buffers)."""
    stream = torch.cuda.current_stream()
    event = _event(stream)
    _require(int(event.cuda_event) != 0, "its event was never created, so the wait would enqueue nothing")
    event.wait(stream)
    _state["waits"] += 1
    if verify:
        _state["verify_waits"] += 1
        if torch.cuda.is_current_stream_capturing():
            _state["verify_captured_waits"] += 1  # the wait is a node of the TARGET_VERIFY graph being captured


def witness(forward_batch) -> None:
    """First in every layer-node call (bv_node.k2nodes.forward_layer): counts TARGET_VERIFY forwards being captured,
    an independent witness that a verify graph exists, so a verify graph whose logits node never waited inside the
    capture is caught, and not hidden by eager verify waits (warmups) arming the fence."""
    if forward_batch.forward_mode.is_target_verify() and torch.cuda.is_current_stream_capturing():
        _state["verify_captures"] += 1


def armed(verify: bool) -> bool:
    """Whether a logits call has waited at least once (eagerly or in a capture); with `verify`, whether a
    TARGET_VERIFY logits call has: waits from decode or prefill calls alone must not arm the fence for a verify graph
    captured without its wait."""
    if _state["verify_captures"] > 0 and _state["verify_captured_waits"] == 0:
        return False  # a TARGET_VERIFY graph was captured and no logits wait was captured in any: replays unfenced
    return _state["waits"] > 0 and (not verify or _state["verify_waits"] > 0)
