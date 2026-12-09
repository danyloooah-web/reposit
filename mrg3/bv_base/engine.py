from __future__ import annotations

CHUNK = 32768


def prefill_adder(stock):
    class PrefillAdder(stock):
        def __init__(self, page_size, tree_cache, token_to_kv_pool_allocator, running_batch, new_token_ratio,
                     rem_input_tokens, rem_chunk_tokens, *args, **kwargs):
            if rem_chunk_tokens is not None and rem_chunk_tokens > 0:
                rem_chunk_tokens = max(rem_chunk_tokens, CHUNK)
                rem_input_tokens = max(rem_input_tokens, CHUNK)
            super().__init__(page_size, tree_cache, token_to_kv_pool_allocator, running_batch, new_token_ratio,
                             rem_input_tokens, rem_chunk_tokens, *args, **kwargs)
    PrefillAdder.__module__ = stock.__module__
    PrefillAdder.__qualname__ = stock.__qualname__
    return PrefillAdder
