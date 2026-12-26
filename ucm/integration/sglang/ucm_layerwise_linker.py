# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""SGLang 1.0 layerwise writes. Only the scheduler owns receipts and active_plan."""

from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict, deque
from concurrent.futures import Future
from dataclasses import dataclass, field, replace
from queue import Empty, Queue

import torch
from sglang.srt.mem_cache.hicache_storage import PoolTransfer

from ucm.integration.sglang.metrics import finish_timing, start_timing
from ucm.integration.sglang.ucm_direct_linker import (
    _LAYERWISE_POLL_INTERVAL_S,
    UcmDirectLinker,
    _PendingOffload,
    _PoolBundle,
    device_module,
)

logger = logging.getLogger(__name__)


@dataclass
class _SavePlan:
    transfers: list
    remaining_layers: set[int]
    coverage: set[tuple]
    indices_ready: object
    completion: Future = field(default_factory=Future)
    prepared: dict | None = None
    forward_success: bool | None = None
    failed: bool = False
    pending_layer_count: int = field(init=False)

    def __post_init__(self):
        self.pending_layer_count = len(self.remaining_layers)


@dataclass
class _LayerPut:
    plan: _SavePlan
    layer_id: int
    ready_event: object


@dataclass(slots=True)
class _NodeAck:
    dependencies: tuple
    missing: _PendingOffload | None
    to_submit: list[tuple[list[_PoolBundle] | None, list[PoolTransfer]]] | None = None


def _merge(transfers):
    """Merge only after indices_ready. Sidecars share their source's CPU tensor."""
    groups = defaultdict(list)
    for transfer in transfers:
        groups[transfer.name].append(transfer)
    result, views = [], {}
    for group in groups.values():
        if len(group) == 1:
            result.append(group[0])
            continue
        key = tuple(id(t.host_indices) for t in group)
        if key not in views:
            views[key] = torch.cat([t.host_indices.reshape(-1) for t in group])
        result.append(
            replace(
                group[0],
                host_indices=views[key],
                keys=[k for t in group for k in t.keys],
            )
        )
    return result


class UcmLayerWiseLinker(UcmDirectLinker):
    def __init__(self, *args, **kwargs):
        self.active_plan = None
        self._save_lock = threading.Lock()
        self.put_wait_queue = Queue()
        self._block_receipts = {}
        self._receipt_keys = defaultdict(set)
        self.sources = None
        super().__init__(*args, **kwargs)
        self.packed_layers = {
            layer
            for entry in self.pools.values()
            for layer, mapped in entry.layer_mapping.items()
            if not isinstance(mapped, int) and len(mapped) > 1
        }
        self.put_wait_thread = threading.Thread(
            target=self._put_wait_worker,
            daemon=True,
            name=f"ucm-put-wait-tp{self._tp_rank}",
        )
        self.put_wait_thread.start()

    def start_layer_wise_saving(self, request_transfers, *, indices_ready=None):
        selected, coverage, layers = [], set(), set()
        for request in request_transfers:
            if not request:
                continue
            expanded = self._expand(request, allow_partial=True, allow_missing_kv=True)
            by_name = {t.name: t for t in expanded}
            local = self._partition_offload(expanded)
            owned = {t.name for t in local}
            for bundle in self._bundles:
                name = bundle.entries[0].name
                # resolve_transfers fans out a single logical source to every
                # physical member of its bundle, with identical page keys.
                if not all(entry.name in by_name for entry in bundle.entries):
                    continue
                coverage.update((bundle.name, k) for k in by_name[name].keys)
                if name in owned:
                    layers.update(bundle.layers)
            selected.extend(local)
        if not coverage:
            return False
        self.active_plan = _SavePlan(selected, layers, coverage, indices_ready)
        return True

    def save_layer(self, layer_id, ready_event=None):
        plan = self.active_plan
        if layer_id not in plan.remaining_layers:
            return
        plan.remaining_layers.remove(layer_id)
        if ready_event is None:
            ready_event = device_module.Event()
            ready_event.record()
        self._offload_queue.put(_LayerPut(plan, layer_id, ready_event))

    def finish_layer_wise_saving(self, success):
        plan, self.active_plan = self.active_plan, None
        # A locally missed hook must not change the set of node dependencies
        # on this rank. The failed Future is retired by the shared MIN.
        if success:
            for key in plan.coverage:
                self._drop_receipt(key)
                self._block_receipts[key] = plan.completion
            self._receipt_keys[plan.completion] = plan.coverage
        with self._save_lock:
            plan.forward_success = success and not plan.remaining_layers
            plan.pending_layer_count -= len(plan.remaining_layers)
            result = self._save_result(plan)
        if result is not None:
            plan.completion.set_result(result)
        return plan.completion

    @staticmethod
    def _save_result(plan):
        if plan.forward_success is not None and not plan.pending_layer_count:
            return plan.forward_success and not plan.failed
        return None

    def _finish_save_layer(self, plan, success):
        with self._save_lock:
            plan.failed |= not success
            plan.pending_layer_count -= 1
            result = self._save_result(plan)
        if result is not None:
            plan.completion.set_result(result)

    def _drop_receipt(self, key, future=None):
        current = self._block_receipts.get(key)
        if current is None or (future is not None and current is not future):
            return
        del self._block_receipts[key]
        keys = self._receipt_keys[current]
        keys.remove(key)
        if not keys:
            del self._receipt_keys[current]
        if self.sources is not None:
            self.sources.unlink(key)

    def invalidate_failed_receipts(self, completion):
        for key in tuple(self._receipt_keys.get(completion, ())):
            self._drop_receipt(key, completion)

    def offload(self, transfers, session_id=None):
        if not self._block_receipts:
            return super().offload(transfers, session_id)
        dependencies, missing, claimed = {}, [], []
        for t in transfers:
            if not t.keys:
                continue
            # Packed draft and ordinary layers may use distinct Stores even
            # for the same logical KV page. Share slices only for equal gaps.
            by_gap = defaultdict(list)
            for bundle in self._bundles:
                if bundle.source_pool != t.name:
                    continue
                gaps = []
                for i, page in enumerate(t.keys):
                    key = (bundle.name, page)
                    future = self._block_receipts.get(key)
                    if future is None:
                        gaps.append(i)
                    else:
                        dependencies[future] = None
                        claimed.append(key)
                if gaps:
                    by_gap[tuple(gaps)].append(bundle)
            missing.extend((t, gaps, bundles) for gaps, bundles in by_gap.items())
        if not dependencies:
            return super().offload(transfers, session_id)
        jobs = []
        for t, gaps, bundles in missing:
            if len(gaps) != len(t.keys):
                slots = t.device_indices.reshape(len(t.keys), -1)
                t = replace(
                    t,
                    keys=[t.keys[i] for i in gaps],
                    device_indices=torch.cat([slots[i] for i in gaps]),
                )
            expanded = self._expand([t], allow_partial=True, allow_missing_kv=True)
            selected = self._partition_offload(expanded)
            if selected:
                jobs.append((bundles, selected))
        pending = None
        if jobs:
            pending = _PendingOffload(0, [], [], self._record_transfer_events())
        self._offload_queue.put(_NodeAck(tuple(dependencies), pending, jobs or None))
        for key in claimed:
            if self.sources is None or not self.sources.shared(key):
                self._drop_receipt(key)
        return True

    def _try_submit_layer(self, work):
        plan = work.plan
        try:
            if plan.prepared is None:
                if plan.indices_ready is not None and not plan.indices_ready.query():
                    return False
                pages = self._page_transfers(
                    _merge(plan.transfers), for_io=True, lazy_addresses=True
                )
                plan.prepared = self.adapter.prepare_offload(pages)
            if not work.ready_event.query():
                return False
            tasks, error = self.adapter.submit_prepared_offload_layer(
                plan.prepared, work.layer_id
            )
        except Exception:
            logger.exception("Layer PUT submission failed for layer %s", work.layer_id)
            self._finish_save_layer(plan, False)
            return True
        if error is not None:
            logger.error("Partial layer PUT: %s", error)
        if tasks:
            self.put_wait_queue.put((work, tasks, error is None))
        else:
            self._finish_save_layer(plan, False)
        return True

    def _submit_node_offload(self, pending, jobs, ready_events, observation):
        # The caller queried both events. Never block this thread on a
        # partially submitted node: _poll_node_offload drains those handles.
        if observation is not None:
            observation.start()
        timings = pending.timings
        try:
            start_timing(timings, "offload_prepare_duration_ms", self._metrics_enabled)
            for bundles, transfers in jobs:
                pending.transfers.extend(
                    self._page_transfers(transfers, for_io=True, bundles=bundles)
                )
            finish_timing(timings, "offload_prepare_duration_ms")
            start_timing(timings, "offload_io_duration_ms", self._metrics_enabled)
            self.adapter.submit_node_into(pending.transfers, pending.tasks)
        except Exception:
            logger.exception("UCM node PUT submit failed, tp_rank=%d", self._tp_rank)
            pending.result = False
            if not pending.tasks:
                finish_timing(timings, "offload_prepare_duration_ms")
                finish_timing(timings, "offload_io_duration_ms")
                if observation is not None:
                    observation.finish(False)

    def _offload_worker(self):
        layers, nodes = deque(), deque()
        queue = self._offload_queue
        next_poll = 0.0
        while True:
            try:
                item = queue.get(
                    timeout=max(0.0, next_poll - time.perf_counter())
                    if layers or nodes
                    else None
                )
            except Empty:
                pass
            else:
                if item is None:
                    queue.task_done()
                    return
                if isinstance(item, _LayerPut):
                    if self._try_submit_layer(item):
                        queue.task_done()
                    else:
                        layers.append(item)
                elif isinstance(item, _NodeAck):
                    nodes.append(item)
                else:
                    transfers, events, observation = item
                    if transfers:
                        pending = _PendingOffload(
                            0, [], [], events, observation=observation
                        )
                        nodes.append(_NodeAck((), pending, [(None, transfers)]))
                    else:
                        # An empty rank still owes one result in FIFO order.
                        nodes.append(_NodeAck((), None))
                    del transfers, events, observation
                del item
            # A fresh layer is tried immediately. Don't rescan every deferred
            # event and node for each of the model's layer notifications.
            if time.perf_counter() < next_poll:
                continue
            next_poll = time.perf_counter() + _LAYERWISE_POLL_INTERVAL_S
            for _ in range(len(layers)):
                work = layers.popleft()
                if self._try_submit_layer(work):
                    queue.task_done()
                else:
                    layers.append(work)
                del work
            for node in nodes:
                pending = node.missing
                if pending is None:
                    continue
                if node.to_submit is not None:
                    if not all(e.query() for e in pending.ready_events):
                        continue
                    self._submit_node_offload(
                        pending,
                        node.to_submit,
                        pending.ready_events,
                        pending.observation,
                    )
                    node.to_submit = None
                if pending.result is None or pending.tasks:
                    self._poll_node_offload(pending)
            while nodes:
                node = nodes[0]
                pending = node.missing
                # A later Store can fail while an earlier one is still reading.
                if pending is not None and (pending.result is None or pending.tasks):
                    break
                if not all(f.done() for f in node.dependencies):
                    break
                ok = pending is None or pending.result
                self._offload_results.put(
                    ok and all(f.result() for f in node.dependencies)
                )
                nodes.popleft()
                queue.task_done()
            if not nodes and not layers:
                next_poll = 0.0

    def _put_wait_worker(self):
        pending = deque()
        queue = self.put_wait_queue
        next_poll = 0.0
        while True:
            try:
                item = queue.get(
                    timeout=max(0.0, next_poll - time.perf_counter())
                    if pending
                    else None
                )
            except Empty:
                pass
            else:
                if item is None:
                    queue.task_done()
                    return
                pending.append(item)
                del item
            if time.perf_counter() < next_poll:
                continue
            next_poll = time.perf_counter() + _LAYERWISE_POLL_INTERVAL_S
            for _ in range(len(pending)):
                work, tasks, ok = pending.popleft()
                try:
                    if not all(self.adapter.check(t) for t in tasks):
                        pending.append((work, tasks, ok))
                        continue
                except Exception:
                    ok = False
                    logger.exception("Layer PUT check failed")
                try:
                    self.adapter.wait(tasks)
                except Exception:
                    ok = False
                    logger.exception("Layer PUT wait failed")
                self._finish_save_layer(work.plan, ok)
                queue.task_done()
                del work, tasks
            if not pending:
                next_poll = 0.0

    def reset(self):
        super().reset()
        self.put_wait_queue.join()
        self._block_receipts.clear()
        self._receipt_keys.clear()

    def _stop_workers(self):
        super()._stop_workers()
        self.put_wait_queue.put(None)
        self.put_wait_thread.join()
