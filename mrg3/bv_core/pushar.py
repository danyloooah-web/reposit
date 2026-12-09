import contextlib
import torch

PUSH_ON = True
PUSH_MAX = 1535
LINE = 16


class _S:
    ok = None
    why = ""
    small = False
    served = 0


@contextlib.contextmanager
def small(on):
    saved, _S.small = _S.small, bool(on) and _S.ok is True and PUSH_ON
    try:
        yield
    finally:
        _S.small = saved


def takes(rows):
    return PUSH_ON and _S.ok is True and 0 < rows <= PUSH_MAX


def serves(x, group):
    return x.dim() == 2 and takes(x.shape[0]) and x.dtype is torch.bfloat16 and group.world_size == 2 and x.is_contiguous()


def _tp():
    from sglang.srt.models.inkling_common import inkling2_moe
    return inkling2_moe.get_parallel().attn_tp_group


def reduce(x):
    _S.served += 1
    return _tp().all_reduce(x)


def check(device):
    import torch.distributed as dist
    if not PUSH_ON:
        return False, "off"
    try:
        group = _tp()
        if group.world_size != 2:
            return False, f"world {group.world_size}"
        comm = getattr(group, "ca_comm", None)
        gen = torch.Generator(device=device).manual_seed(35 + dist.get_rank(group.device_group))
        ok, why = True, ""
        for rows in (64, 512, PUSH_MAX):
            x = (torch.randn((rows, 2304), generator=gen, device=device) * torch.exp(torch.randn((rows, 1), generator=gen, device=device))).to(torch.bfloat16)
            keep, ref = x.clone(), x.float()
            dist.all_reduce(ref, group=group.device_group)
            push = comm is not None and not comm.disabled and comm.uses_one_shot_push(x.numel() * 2)
            got = group.all_reduce(x)
            if not push or not torch.equal(got.view(torch.int16), ref.to(torch.bfloat16).view(torch.int16)) or not torch.equal(x.view(torch.int16), keep.view(torch.int16)):
                ok, why = False, f"{rows} rows: push {push}, equal {torch.equal(got, ref.to(torch.bfloat16))}, input kept {torch.equal(x, keep)}"
        return ok, why or "push sum = NCCL's FP32 sum in BF16 at 64 / 512 / max rows"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {str(exc)[:160]}"
