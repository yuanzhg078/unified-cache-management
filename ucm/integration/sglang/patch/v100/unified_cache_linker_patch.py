# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Scheduler prepares transfers; the outer worker alone enables model hooks."""

from collections import deque
from contextlib import contextmanager
from functools import wraps

import torch
from sglang.srt.mem_cache.hicache_storage import PoolHitPolicy, PoolName, PoolTransfer
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    UnifiedCacheLinker,
    UnifiedCacheLinkerWrapper,
)
from sglang.srt.mem_cache.utils import get_storage_hash_str
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.session.streaming_session import is_virtual_node
from sglang.srt.utils.device import async_d2h

from ucm.integration.sglang.ucm_layerwise_linker import (
    UcmLayerWiseLinker,
    device_module,
)

from .layerwise_put_patch import _active_linker
from .layerwise_source_patch import SourcePages


def _ranges(wrapper, batch, i):
    req = batch.reqs[i]
    cache = wrapper.cache
    page = cache.page_size
    start = batch.prefix_lens[i]
    key = RadixKey(
        req.full_untruncated_fill_ids,
        req.extra_key,
        cache_salt=req.cache_salt,
        is_bigram=cache.tree_core.is_eagle,
        limit=start + batch.extend_lens[i],
    )
    first = max(start, req.kv.cache_protected_len) // page
    end = len(key) // page
    if first >= end or req.skip_radix_cache_insert:
        return []
    slots = cache.req_to_token_pool.req_to_token[req.kv.req_pool_idx]
    ranges = [
        (
            PoolTransfer(PoolName.KV, device_indices=slots[first * page : end * page]),
            first,
            end,
        )
    ]
    sources = wrapper.cache_linker.sources
    window = sources.window
    if window is not None:
        evicted = req.kv.get_evicted_seqlen(window.window_sub_pool)
        begin = max(first, (evicted + page - 1) // page, end - window.full_window_pages)
        if begin < end:
            window_slots = window._translate_full_to_swa(
                slots[begin * page : end * page]
            )
            ranges.append(
                (
                    PoolTransfer(
                        window.pool_name,
                        device_indices=window_slots,
                        hit_policy=PoolHitPolicy.TRAILING_PAGES,
                    ),
                    begin,
                    end,
                )
            )

    # Track the snapshot SGLang will write. Only the native checkpoint
    # allocates a replacement for the donated slot.
    if (
        sources.mamba is not None
        and batch.mamba_prefill_track_mask_cpu
        and batch.mamba_prefill_track_mask_cpu[i]
        and req.session is None
        and not req.finished()
        and sources.mamba.checkpoint_takes_state_slot(req)
    ):
        boundary = req.kv.mamba_last_track_seqlen
        last, offset = divmod(boundary, page)
        if offset == 0 and first < last <= end:
            ranges.append(
                (
                    PoolTransfer(
                        PoolName.MAMBA,
                        device_indices=batch.mamba_track_indices[i : i + 1],
                        hit_policy=PoolHitPolicy.TRAILING_PAGES,
                    ),
                    last - 1,
                    last,
                )
            )
    return req, key, ranges


def _hash_pages(cache, req, key, ranges):
    page = cache.page_size
    last = ranges[0][2]
    # A private GET extends prefix_lens without extending the tree anchor.
    anchor = 0
    prior = None
    if (
        req.kv.cache_protected_len
        and req.last_node is not None
        and not is_virtual_node(req.last_node)
    ):
        prior = cache.get_last_hash_value(req.last_node)
        if prior:
            # load_back_is_cache_owned() is false for the external linker.
            # Only matching/checkpointing advances this tree-owned prefix.
            anchor = req.kv.cache_protected_len
    hashes = get_storage_hash_str(key[anchor : last * page], prior, page_size=page)
    for transfer, lo, hi in ranges:
        transfer.keys = hashes[lo - anchor // page : hi - anchor // page]


def _copy_indices(transfers, copy_stream):
    # Coalesce by dtype. Do not convert or read GPU values on the scheduler.
    groups = {}
    for request in transfers:
        for t in request:
            if t.device_indices.device.type != "cpu":
                groups.setdefault(t.device_indices.dtype, []).append(t)
    if not groups:
        return None
    flat = []
    for group in groups.values():
        parts = [t.device_indices.reshape(-1) for t in group]
        flat.append(
            (
                group,
                torch.cat(parts) if len(parts) > 1 else parts[0],
                [p.numel() for p in parts],
            )
        )
    copy_stream.wait_stream(device_module.current_stream())
    with device_module.stream(copy_stream):
        for group, slots, sizes in flat:
            host = async_d2h(slots)
            for t, view in zip(group, host.split(sizes)):
                t.device_indices = view
        ready = device_module.Event()
        ready.record()
    return ready


def prepare_layerwise_save(self, batch, *, copy_stream):
    count = len(batch.reqs) - len(batch.decoding_reqs or ())
    rows = [row for i in range(count) if (row := _ranges(self, batch, i))]
    if not rows:
        return
    linker = self.cache_linker
    transfers = [[t for t, _, _ in ranges] for _, _, ranges in rows]
    if self.pending_saves and not linker.sources.has_headroom(self.cache, transfers):
        return
    ready = _copy_indices(transfers, copy_stream)
    for req, key, ranges in rows:
        _hash_pages(self.cache, req, key, ranges)
    if linker.start_layer_wise_saving(transfers, indices_ready=ready):
        self._prepared_save = transfers, ready


@contextmanager
def layerwise_saving(self):
    prepared, self._prepared_save = self._prepared_save, None
    if prepared is None:
        yield
        return
    transfers, ready = prepared
    linker = self.cache_linker
    token = _active_linker.set(linker)
    success = False
    try:
        yield linker
        success = True
    finally:
        _active_linker.reset(token)
        if ready is not None:
            ready.synchronize()
        refs, blocks = linker.sources.pin(transfers)
        completion = linker.finish_layer_wise_saving(success)
        linker.sources.link_sources(blocks, completion)
        self.pending_saves.append((completion, refs))


def _check_hicache_events(wrapper):
    # Extend the existing MIN, keeping the native second round for node results.
    reduce = wrapper.cache._all_reduce_attn_groups
    minimum = torch.distributed.ReduceOp.MIN
    completed = successful = 0
    for future, _ in wrapper.pending_saves:
        if not future.done():
            break
        if successful == completed and future.result():
            successful += 1
        completed += 1
    counts = torch.tensor(
        [wrapper.num_completed_offloads(), completed, successful],
        dtype=torch.int,
        device="cpu",
    )
    reduce(counts, minimum)
    n, k, s = counts.tolist()
    results = wrapper.take_completed_offloads(n)
    if results:
        successes = torch.tensor(results, dtype=torch.int, device="cpu")
        reduce(successes, minimum)
        wrapper.commit_completed_offloads([bool(x) for x in successes.tolist()])
    # MIN identifies only the first failure. Later outcomes remain unknown.
    for i in range(min(k, s + 1)):
        completion, refs = wrapper.pending_saves.popleft()
        if i >= s:
            wrapper.cache_linker.invalidate_failed_receipts(completion)
        wrapper.cache_linker.sources.release(refs)
    wrapper.check_prefetch_events()


def _attach(wrapper):
    wrapper.pending_saves = deque()
    wrapper._prepared_save = None
    sources = SourcePages(wrapper)
    original_size = wrapper.prefetch_size
    original_clear = wrapper._clear_state

    def clear():
        while wrapper.pending_saves:
            sources.release(wrapper.pending_saves.popleft()[1])
        sources.clear()
        original_clear()

    wrapper._clear_state = clear
    wrapper.prefetch_size = lambda pool: (
        original_size(pool) + sources.deferred_size(pool)
    )
    wrapper.cache.check_hicache_events = lambda: _check_hicache_events(wrapper)


def _start(self, request_transfers, *, indices_ready=None):
    return False


def _save(self, layer_id, ready_event=None):
    raise NotImplementedError


def _finish(self, success):
    raise NotImplementedError


def install_protocol():
    if hasattr(UnifiedCacheLinkerWrapper, "prepare_layerwise_save"):
        return
    UnifiedCacheLinker.start_layer_wise_saving = _start
    UnifiedCacheLinker.save_layer = _save
    UnifiedCacheLinker.finish_layer_wise_saving = _finish
    cls = UnifiedCacheLinkerWrapper
    original = cls.__init__

    @wraps(original)
    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        if isinstance(self.cache_linker, UcmLayerWiseLinker):
            _attach(self)

    cls.__init__ = init
    cls.prepare_layerwise_save = prepare_layerwise_save
    cls.layerwise_saving = layerwise_saving


def wrap_execution(scheduler):
    worker = scheduler.model_worker
    run = scheduler.run_batch
    forward = worker.forward_batch_generation
    modes = (ForwardMode.EXTEND, ForwardMode.MIXED)

    @wraps(run)
    def run_batch(batch, *args, **kwargs):
        if batch.forward_mode in modes:
            batch.tree_cache.linker.prepare_layerwise_save(
                batch, copy_stream=scheduler.copy_stream
            )
        return run(batch, *args, **kwargs)

    @wraps(forward)
    def forward_batch_generation(batch, *args, **kwargs):
        if batch.forward_mode not in modes:
            return forward(batch, *args, **kwargs)
        with batch.tree_cache.linker.layerwise_saving() as linker:
            result = forward(batch, *args, **kwargs)
            # Eagle publishes next_draft_input after Draft Extend and DSpark
            # after inject_prefill. A target-only result cannot satisfy these layers.
            if (
                linker is not None
                and linker.packed_layers
                and result.next_draft_input is not None
            ):
                for layer in sorted(
                    linker.packed_layers & linker.active_plan.remaining_layers
                ):
                    linker.save_layer(layer)
            return result

    scheduler.run_batch = run_batch
    worker.forward_batch_generation = forward_batch_generation
