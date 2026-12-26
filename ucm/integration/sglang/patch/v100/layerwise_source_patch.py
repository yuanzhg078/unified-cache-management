# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Keep static device pages alive until the scheduler retires every reader."""

from collections import Counter, defaultdict
from functools import wraps

import torch
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.unified_cache.components import ComponentType


class SourcePages:
    def __init__(self, wrapper):
        self.linker = wrapper.cache_linker
        self.linker.sources = self
        cache = wrapper.cache
        alloc = cache.token_to_kv_pool_allocator
        self.page_size = cache.page_size
        self._pinned_pages = defaultdict(Counter)
        self._deferred_free = defaultdict(set)
        self._receipts_by_source = defaultdict(lambda: defaultdict(set))
        self._sources_by_key = {}
        self._releasers = {}
        self.mamba = None
        self.window = next(
            (
                w
                for w in wrapper._windows
                if w not in wrapper._skipped_windows and w.pool_name == PoolName.SWA
            ),
            None,
        )
        full = getattr(alloc, "full_attn_allocator", alloc)
        if getattr(alloc, "swa_req_ring", False):
            self.window = None
        self._wrap_free(PoolName.KV, full, "_release_page_ids")
        if self.window is not None:
            self._wrap_free(PoolName.SWA, alloc.swa_attn_allocator, "_release_page_ids")
        if cache.enable_mamba_extra_buffer:
            # The v1.0 direct pool assembler already rejects INT8 checkpoints.
            self.mamba = cache.components[ComponentType.MAMBA]
            self._wrap_free(PoolName.MAMBA, alloc.state_slots, "free")
            self._wrap_mamba_allocation(wrapper.pending_saves)

    def _wrap_mamba_allocation(self, pending_saves):
        allocate = self.mamba._try_alloc_mamba_slot
        pinned = self._pinned_pages[PoolName.MAMBA]

        @wraps(allocate)
        def take(req=None):
            slot = allocate(req)
            if slot is None and req is not None and pinned:
                # Native eviction and retry failed. Without donation, lazy
                # prefill can overwrite the tracked slot without freeing it.
                kv = req.kv
                old_slot = kv.mamba_ping_pong_track_buffer[kv.mamba_last_track_idx]
                source = (PoolName.MAMBA, old_slot.item())
                for completion, refs in pending_saves:
                    if source in refs and not completion.done():
                        # Local I/O completion is enough. The scheduler still
                        # owns retirement and cross-rank result processing.
                        completion.result()
            return slot

        self.mamba._try_alloc_mamba_slot = take

    def _wrap_free(self, pool, allocator, method):
        release = getattr(allocator, method)
        self._releasers[pool] = (release, allocator.device)
        pinned = self._pinned_pages[pool]
        receipts = self._receipts_by_source[pool]

        @wraps(release)
        def free(*parts, **kwargs):
            if not pinned and not receipts:
                return release(*parts, **kwargs)
            ids = parts[0] if len(parts) == 1 else torch.cat(parts)
            available = []
            for page in ids.reshape(-1).tolist():
                source = (pool, page)
                for key in receipts.pop(page, ()):
                    origins = self._sources_by_key[key]
                    origins.remove(source)
                    if not origins:
                        self.linker._drop_receipt(key)
                if pinned[page]:
                    self._deferred_free[pool].add(page)
                else:
                    available.append(page)
            if len(available) == ids.numel():
                return release(*parts, **kwargs)
            if available:
                release(ids.new_tensor(available), **kwargs)

        setattr(allocator, method, free)

    def pin(self, requests):
        refs = set()
        blocks = defaultdict(set)
        for transfers in requests:
            for t in transfers:
                size = 1 if t.name == PoolName.MAMBA else self.page_size
                pages = t.device_indices.reshape(-1, size)[:, 0].tolist()
                for key, index in zip(t.keys, pages, strict=True):
                    source = (t.name, index // size)
                    refs.add(source)
                    for bundle in self.linker._bundles:
                        if bundle.source_pool != t.name:
                            continue
                        block = (bundle.name, key)
                        blocks[block].add(source)
        for pool, page in refs:
            self._pinned_pages[pool][page] += 1
        return refs, blocks

    def link_sources(self, blocks, completion):
        for block, origins in blocks.items():
            if self.linker._block_receipts.get(block) is completion:
                self._sources_by_key[block] = origins
                for pool, page in origins:
                    self._receipts_by_source[pool][page].add(block)

    def shared(self, key):
        return len(self._sources_by_key.get(key, ())) > 1

    def unlink(self, key):
        for pool, page in self._sources_by_key.pop(key, ()):
            keys = self._receipts_by_source[pool][page]
            keys.remove(key)
            if not keys:
                del self._receipts_by_source[pool][page]

    def release(self, refs):
        free = defaultdict(list)
        for pool, page in refs:
            pinned = self._pinned_pages[pool]
            pinned[page] -= 1
            if pinned[page]:
                continue
            del pinned[page]
            if page in self._deferred_free[pool]:
                self._deferred_free[pool].remove(page)
                free[pool].append(page)
        for pool, pages in free.items():
            release, device = self._releasers[pool]
            release(torch.tensor(pages, dtype=torch.int64, device=device))

    def deferred_size(self, pool):
        count = len(self._deferred_free.get(pool, ()))
        return count if pool == PoolName.MAMBA else count * self.page_size

    def has_headroom(self, cache, requests):
        # A previous batch still holds sources. Leave room for a step of
        # the same size using the scheduler's free + evictable pool counts.
        # These are logical units on every rank, before writer selection.
        demand = Counter()
        for transfers in requests:
            for t in transfers:
                if t.name != PoolName.MAMBA and self._pinned_pages[t.name]:
                    demand[t.name] += t.device_indices.numel()
        for pool, units in demand.items():
            if pool == PoolName.SWA:
                component = self.window.component_type
            else:
                component = ComponentType.FULL
            available = cache._pool_available(component)
            if units > available + cache.tree_core.component_evictable_size(component):
                return False
        return True

    def clear(self):
        for receipts in self._receipts_by_source.values():
            receipts.clear()
        self._sources_by_key.clear()
