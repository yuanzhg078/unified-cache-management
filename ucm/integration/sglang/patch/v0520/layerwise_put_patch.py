"""SGLang 0.5.20 and 0.5.21 hooks for the opt-in UCM layerwise PUT linker."""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps

import torch

from ucm.logger import init_logger

logger = init_logger(__name__)

_scheduled_save = ContextVar("ucm_scheduled_save", default=None)
_active_saver = ContextVar("ucm_active_saver", default=None)


@dataclass
class _ForwardSave:
    batch: object
    cache_put: _CachePut
    planned: bool = False
    completed: bool = False


class _CachePut:
    def __init__(self, cache, linker):
        self.cache = cache
        self.linker = linker
        self.pp_prefixes = None
        self.lookup_local = linker.lookup if getattr(cache, "pp_size", 1) > 1 else None
        self.pp_forwarded_output_work = []

    def probe_pp_prefixes(self, requests):
        from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
        from sglang.srt.mem_cache.radix_cache import RadixKey
        from sglang.srt.mem_cache.utils import get_storage_hash_str

        page_size = self.cache.page_size
        hashes_by_rid, local_hits = {}, {}
        for req in requests:
            if req.positional_embed_overrides is not None:
                continue
            ids = req.origin_input_ids + req.output_ids
            key = RadixKey(
                ids,
                req.extra_key,
                is_bigram=self.cache.tree_core.is_eagle,
                limit=req._compute_max_prefix_len(len(ids)),
                cache_salt=req.cache_salt,
            )
            end = len(key) // page_size * page_size
            if not end:
                continue
            hashes = get_storage_hash_str(key[:end], None, page_size=page_size)
            hashes_by_rid[req.rid] = hashes
            ready = len(hashes)
            # Some Stores expose a block while its layer PUTs are still in flight.
            for index, page_key in enumerate(hashes):
                if any(
                    not receipt.done() or not receipt.result()
                    for receipt in self.linker.get_layerwise_receipts((page_key,))
                ):
                    ready = index
                    break
            hit = []
            if ready:
                hit = self.lookup_local(
                    req.rid,
                    [PoolTransfer(PoolName.KV, keys=hashes[:ready])],
                    resume=False,
                )
            local_hits[req.rid] = (hashes[-1], hit[-1] if hit else 0)

        # The mixed PP loop forwards requests before entering this step on
        # every microbatch. Request-level match calls are conditional.
        stage_hits = [None] * self.cache.pp_size
        torch.distributed.all_gather_object(
            stage_hits, local_hits, group=self.cache.pp_group
        )
        prefixes = {}
        for rid, hashes in hashes_by_rid.items():
            end = len(hashes)
            for hits in stage_hits:
                last_hash, hit = hits.get(rid, (None, 0))
                end = min(end, hit) if last_hash == hashes[-1] else 0
            if end:
                prefixes[rid] = hashes[:end]
        return prefixes

    def lookup(self, rid, transfers):
        if self.pp_prefixes is None:
            return self.lookup_local(rid, transfers)
        from sglang.srt.mem_cache.hicache_storage import PoolName

        prefix = self.pp_prefixes.get(rid)
        keys = next((t.keys for t in transfers if t.name == PoolName.KV), None)
        if not prefix or not keys:
            return []
        try:
            start = prefix.index(keys[0])
        except ValueError:
            return []
        count = min(len(keys), len(prefix) - start)
        if prefix[start : start + count] != list(keys[:count]):
            return []
        return list(range(1, count + 1))

    def prepare(self, batch):
        from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
        from sglang.srt.mem_cache.radix_cache import RadixKey
        from sglang.srt.mem_cache.utils import get_storage_hash_str

        page_size = self.cache.page_size
        requests, slices = [], []
        prefill_count = len(batch.reqs) - len(batch.decoding_reqs or ())
        for req, start, end in zip(
            batch.reqs[:prefill_count],
            batch.prefix_lens[:prefill_count],
            batch.seq_lens_cpu[:prefill_count].tolist(),
            strict=True,
        ):
            first = max(start, req.kv.cache_protected_len) // page_size
            key = RadixKey(
                req.get_fill_ids(),
                req.extra_key,
                cache_salt=req.cache_salt,
                is_bigram=self.cache.tree_core.is_eagle,
            )
            last = min(end, len(key)) // page_size
            if first >= last:
                continue
            hashes = get_storage_hash_str(
                key[: last * page_size], None, page_size=page_size
            )
            requests.append(hashes[first:last])
            slices.append(
                self.cache.req_to_token_pool.req_to_token[
                    req.kv.req_pool_idx, first * page_size : last * page_size
                ]
            )
        if not slices:
            return -1
        # Pinning needs the physical page IDs on the scheduler. Reuse this
        # single host snapshot when the offload worker builds the addresses.
        slots = torch.cat(slices).cpu().split([part.numel() for part in slices])
        return self.linker.begin_layerwise_save(
            [
                PoolTransfer(PoolName.KV, device_indices=part, keys=keys)
                for part, keys in zip(slots, requests, strict=True)
            ]
        )

    def check_events(self):
        cache, wrapper, linker = self.cache, self.cache.linker, self.linker
        minimum = torch.distributed.ReduceOp.MIN
        counts = torch.tensor(
            [
                wrapper.num_completed_loads(),
                wrapper.num_completed_offloads(),
                linker.num_completed_saves(),
            ],
            dtype=torch.int,
            device="cpu",
        )
        cache._all_reduce_attn_groups(counts, minimum)
        if self.pp_prefixes is not None:
            torch.distributed.all_reduce(counts, op=minimum, group=cache.pp_group)
        load_count, offload_count, save_count = counts.tolist()
        wrapper.drain_loads(load_count)
        results = wrapper.take_completed_offloads(
            offload_count
        ) + linker.take_completed_saves(save_count)
        if results:
            successes = torch.tensor(results, dtype=torch.int, device="cpu")
            cache._all_reduce_attn_groups(successes, minimum)
            if self.pp_prefixes is not None:
                torch.distributed.all_reduce(
                    successes, op=minimum, group=cache.pp_group
                )
            wrapper.commit_completed_offloads(
                [bool(result) for result in successes[:offload_count].tolist()]
            )
            # Source pages can be freed after every rank finished, on either outcome.
            linker.commit_completed_saves(save_count)


def bind(cache, worker, linker):
    """Attach the request-time hooks after the registry constructs the linker."""
    pool = worker.model_runner.token_to_kv_pool
    set_kv = pool.set_mla_kv_buffer
    allocator = cache.token_to_kv_pool_allocator
    release = allocator._release_page_ids
    _install_hooks()

    cache_put = _CachePut(cache, linker)
    cache._ucm_layerwise_put = cache_put
    cache.check_hicache_events = cache_put.check_events
    layer_start = 0
    if cache_put.lookup_local is not None:
        layer_start = pool.start_layer
        linker.lookup = cache_put.lookup
        _install_pp_hook()
    protected_size = cache.protected_size
    # The tree no longer counts pages it has returned to the allocator.
    cache.protected_size = lambda: protected_size() + linker.deferred_source_tokens()
    worker._ucm_layerwise_saver = linker.saver

    @wraps(set_kv)
    def set_mla_kv_buffer(layer, *args, **kwargs):
        result = set_kv(layer, *args, **kwargs)
        if torch.compiler.is_compiling():
            return result
        saver = _active_saver.get()
        if saver is not None:
            saver.save_layer(layer.layer_id - layer_start)
        return result

    pool.set_mla_kv_buffer = set_mla_kv_buffer

    def release_page_ids(*page_ids):
        if not linker.has_saved_pages():
            return release(*page_ids)
        ids = torch.cat(page_ids)
        allowed = linker.filter_free_pages(ids.tolist())
        if len(allowed) == ids.numel():
            return release(*page_ids)
        if allowed:
            release(ids.new_tensor(allowed))

    allocator._release_page_ids = release_page_ids
    linker.release_source_pages = lambda ids: release(
        torch.tensor(ids, dtype=torch.int64, device=allocator.device)
    )
    logger.info(
        "UCM layerwise saver enabled: pp_rank=%d layer_start=%d tp_rank=%d writer=%s",
        getattr(cache, "pp_rank", 0),
        layer_start,
        linker._tp_rank,
        linker._save_owner,
    )


def _install_pp_hook():
    from sglang.srt.managers.scheduler import Scheduler

    schedule = Scheduler.get_next_batch_to_run
    if getattr(schedule, "_ucm_pp_prefix", False):
        return
    exchange_outputs = (
        Scheduler._pp_commit_send_output_work_and_preprocess_output_tensors
    )

    @wraps(schedule)
    def get_next_batch_to_run(self, *args, **kwargs):
        cache_put = getattr(self.tree_cache, "_ucm_layerwise_put", None)
        if cache_put is None or cache_put.lookup_local is None:
            return schedule(self, *args, **kwargs)
        if self.pp_outputs is not None and not self.pp_group.is_last_rank:
            # The next stage can still be waiting for this result from the
            # previous slot. Post its relay before the PP rendezvous.
            cache_put.pp_forwarded_output_work = self._pp_send_dict_to_next_stage(
                self.pp_outputs.tensors, async_send=True, msg_type="output"
            )
            self.pp_outputs = None
        cache_put.pp_prefixes = cache_put.probe_pp_prefixes(self.waiting_queue)
        try:
            return schedule(self, *args, **kwargs)
        finally:
            cache_put.pp_prefixes = None

    @wraps(exchange_outputs)
    def exchange_pp_outputs(self, *args, **kwargs):
        result = exchange_outputs(self, *args, **kwargs)
        cache_put = getattr(self.tree_cache, "_ucm_layerwise_put", None)
        if cache_put is not None and cache_put.pp_forwarded_output_work:
            # Hand the relayed result back to SGLang's send queue after it
            # commits the previous slot, so it waits at the original boundary.
            self.send_output_work.extend(cache_put.pp_forwarded_output_work)
            cache_put.pp_forwarded_output_work.clear()
        return result

    get_next_batch_to_run._ucm_pp_prefix = True
    Scheduler.get_next_batch_to_run = get_next_batch_to_run
    Scheduler._pp_commit_send_output_work_and_preprocess_output_tensors = (
        exchange_pp_outputs
    )


def _patch_scheduler(scheduler, worker_cls):
    run = scheduler.Scheduler.run_batch
    resolve = scheduler.resolve_forward_inputs
    forward = worker_cls.forward_batch_generation

    @wraps(run)
    def run_batch(self, batch, *args, **kwargs):
        cache_put = getattr(self.tree_cache, "_ucm_layerwise_put", None)
        if (
            cache_put is None
            or batch.prefill_input_ids_cpu is None
            or not self.is_generation
            or (
                not self.enable_overlap
                and self.enable_pdmux
                and batch.forward_mode.is_split_prefill()
            )
        ):
            return run(self, batch, *args, **kwargs)
        batch.save_index = -1
        state = _ForwardSave(batch, cache_put)
        token = _scheduled_save.set(state)
        success = False
        try:
            result = run(self, batch, *args, **kwargs)
            success = state.completed
            return result
        finally:
            if batch.save_index >= 0:
                cache_put.linker.finish_forward(batch.save_index, success)
                batch.save_index = -1
            _scheduled_save.reset(token)

    @wraps(resolve)
    def resolve_forward_inputs(batch, *args, **kwargs):
        result = resolve(batch, *args, **kwargs)
        state = _scheduled_save.get()
        if state is not None and state.batch is batch and not state.planned:
            state.planned = True
            batch.save_index = state.cache_put.prepare(batch)
        return result

    @wraps(forward)
    def forward_batch_generation(self, batch, *args, **kwargs):
        state = _scheduled_save.get()
        saver = getattr(self, "_ucm_layerwise_saver", None)
        if (
            state is None
            or state.batch is not batch
            or batch.save_index < 0
            or saver is None
        ):
            return forward(self, batch, *args, **kwargs)
        saver.consumer_index = batch.save_index
        token = _active_saver.set(saver)
        try:
            result = forward(self, batch, *args, **kwargs)
            state.completed = True
            return result
        finally:
            saver.consumer_index = -1
            _active_saver.reset(token)

    scheduler.Scheduler.run_batch = run_batch
    scheduler.resolve_forward_inputs = resolve_forward_inputs
    worker_cls.forward_batch_generation = forward_batch_generation


def _patch_graph(runner_cls):
    capture = runner_cls.capture

    @wraps(capture)
    def capture_prefill(self, *args, **kwargs):
        token = _active_saver.set(None)
        try:
            return capture(self, *args, **kwargs)
        finally:
            _active_saver.reset(token)

    runner_cls.capture = capture_prefill


def _install_hooks():
    from sglang.srt.managers import scheduler, tp_worker

    if getattr(scheduler.Scheduler.run_batch, "_ucm_layerwise_put", False):
        return
    from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
        PrefillCudaGraphRunner,
    )

    _patch_graph(PrefillCudaGraphRunner)
    _patch_scheduler(scheduler, tp_worker.TpModelWorker)
    scheduler.Scheduler.run_batch._ucm_layerwise_put = True
