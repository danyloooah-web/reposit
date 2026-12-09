from bv_sched import rf_late  # lever RFL (k11): RF2's event recorded here, waited at the target logits node (rf_late.py)
from bv_sched import lbd  # lever LBD (k11): a lone return's host load behind decode steps (lbd.py)
from bv_sched import p2_ink as _p2  # lever P2 (ink2x): joint-forward hold
try:
    from bv_sched import p1_ink as _p1
except Exception:
    _p1 = None

# How P2's hold and LBD's preload share the lone-turn case (merge of 41308d2b and b9acd9a5):
# 0: LBD decides first (its K-pass deferral), then P2 may hold further; P2 holding means no admission, so no preload.
# 1: P2 stands aside for one admission pass when LBD has an untried lone turn whose last match showed >= MIN host hits.
# 2: P2 stands aside for one admission pass whenever LBD has an untried lone turn (the copy then overlaps P2's wait).
P2_LBD_YIELD = 1


class _S:
    calls = 0
    waits = 0
    yields = 0
    said = False


def _yield_to_lbd(self):
    if P2_LBD_YIELD == 0:
        return False
    rid = lbd.candidate()
    if rid is None:
        return False
    if P2_LBD_YIELD == 1:
        req = next((r for r in self.waiting_queue if r.rid == rid), None)
        if req is None or getattr(req, "host_hit_length", 0) < lbd.MIN_TOKENS:
            return False
    _S.yields += 1
    return True


def should_defer_prefill(stock):
    def _should_defer_prefill(self, running_batch):
        forward, copy = getattr(self, "forward_stream", None), getattr(self, "copy_stream", None)
        _S.calls += 1
        if forward is not None and copy is not None and copy != forward:
            last = self.last_batch
            if last is not None:
                # with speculative decoding every decode step runs a TARGET_VERIFY forward, whose epilogue rewrites
                # the readback's buffers: a verify-mode logits wait must exist, not just any wait
                mode = last.forward_mode
                verify = (not self.spec_algorithm.is_none()) and bool(mode.is_decode() or mode.is_target_verify())
                if not rf_late.armed(verify=verify):
                    raise RuntimeError("[bv_rf2] RFL: a forward ran and no target logits call"
                                       + (" in TARGET_VERIFY mode" if verify else "")
                                       + " has waited for the result readbacks: the logits claim is not serving it")
            rf_late.record(copy)
            _S.waits += 1
            if not _S.said:
                _S.said = True
                print("[bv_rf2] RF2 ON (RFL): copy_stream recorded before each forward, waited at the target logits "
                      f"node; P2 {'ON' if _p2.P2_ON else 'OFF'}, LBD {'ON' if lbd.ON else 'OFF'}, "
                      f"P2_LBD_YIELD {P2_LBD_YIELD}", flush=True)
        elif not _S.said:
            _S.said = True
            print(f"[bv_rf2] RF2 OFF: streams forward {forward is not None} copy {copy is not None}", flush=True)
        if lbd.defer(self, running_batch):
            if _p2.P2_ON:
                _p2.should_defer(self, running_batch, True)  # bookkeeping only ("record" pass): P2 sees every pass
            return True
        decision = stock(self, running_batch)
        if _p2.P2_ON:
            held = _p2.should_defer(self, running_batch, decision)  # always asked, so its departure counts stay exact
            if held and not decision and _yield_to_lbd(self):
                return False  # one admission pass: LBD may start the turn's host load, which then overlaps the wait
            return held
        if _p1 is not None and _p1.P1_ON:
            return _p1.should_defer(self, running_batch, decision)
        return decision
    _should_defer_prefill.__name__ = getattr(stock, "__name__", "_should_defer_prefill")
    return _should_defer_prefill
