"""Agree on mixed PP cache hits before rank zero admits the request."""

from concurrent.futures import Future
from contextvars import ContextVar
from functools import wraps
from queue import Empty, Queue
from threading import Thread
from weakref import WeakValueDictionary

import torch
from sglang.srt.managers.io_struct import (
    BatchTokenizedGenerateReqInput,
    TokenizedGenerateReqInput,
)
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.utils import get_storage_hash_str

from ucm.logger import init_logger

logger = init_logger(__name__)


def _requests(items):
    for item in items:
        if isinstance(item, TokenizedGenerateReqInput):
            yield item
        elif isinstance(item, BatchTokenizedGenerateReqInput):
            yield from item.batch


class PrefixAgreement:
    def __init__(self, cache, linker):
        self.cache = cache
        self.linker = linker
        self.local_lookup = linker.lookup
        self.group = torch.distributed.new_group(backend="gloo")
        self.leader = torch.distributed.get_rank(self.group) == 0
        self.jobs = Queue()
        self.pending = None
        self.error = None
        self.decisions = {}
        self.active = WeakValueDictionary()
        self.thread = Thread(target=self._run, daemon=True, name="ucm-pp-prefix")
        self.thread.start()

    def _keys(self, req):
        if (
            not req.input_ids
            or req.input_embeds is not None
            or req.positional_embed_overrides is not None
            or req.mm_inputs is not None
            or req.session_id is not None
        ):
            return []
        limit = len(req.input_ids) - 1
        if req.return_logprob and req.logprob_start_len >= 0:
            limit = min(limit, req.logprob_start_len)
        extra = req.extra_key
        if req.lora_id is not None:
            extra = (extra or "") + req.lora_id
        key = RadixKey(
            req.input_ids,
            extra,
            is_bigram=self.cache.tree_core.is_eagle,
            limit=limit,
            cache_salt=req.cache_salt,
        )
        end = len(key) // self.cache.page_size * self.cache.page_size
        return (
            get_storage_hash_str(key[:end], None, page_size=self.cache.page_size)
            if end
            else []
        )

    def poll(self, pull):
        if self.error is not None:
            raise RuntimeError("PP prefix agreement stopped") from self.error
        if self.pending is not None:
            items, future = self.pending
            if not future.done():
                return []
            future.result()
            self.pending = None
            return items
        items = pull()
        requests = [
            req
            for req in _requests(items or ())
            if req.input_ids is not None and len(req.input_ids) > self.cache.page_size
        ]
        if not requests:
            return items
        future = Future()
        self.pending = items, future
        self.jobs.put((requests, future))
        return []

    def _local_count(self, rid, keys):
        try:
            hits = self.local_lookup(
                rid, [PoolTransfer(PoolName.KV, keys=keys)], resume=False
            )
            # A Store can expose the key as soon as its first layer is created.
            # Check writer receipts after the Store snapshot, including on ranks
            # whose Store lookup is delegated to a replica owner.
            for i, count in enumerate(hits):
                receipts = self.linker.get_layerwise_receipts((keys[i],))
                if count != i + 1 or any(
                    not f.done() or not f.result() for f in receipts
                ):
                    return i
            return len(hits)
        except Exception:
            logger.exception("PP external prefix probe failed for %s", rid)
        return 0

    def _run(self):
        future = None
        try:
            while True:
                message = [None]
                if self.leader:
                    # Keep the waiting peers' Gloo broadcast alive on idle servers.
                    try:
                        job = self.jobs.get(timeout=30)
                    except Empty:
                        job = ((), None)
                    if job is not None:
                        requests, future = job
                        message[0] = []
                        for req in requests:
                            try:
                                keys = self._keys(req)
                            except Exception:
                                logger.exception(
                                    "PP prefix key construction failed for %s", req.rid
                                )
                                continue
                            if keys:
                                message[0].append((req.rid, keys))
                torch.distributed.broadcast_object_list(
                    message, src=0, group=self.group
                )
                if message[0] is None:
                    return
                probes = message[0]
                if probes:
                    counts = torch.tensor(
                        [self._local_count(rid, keys) for rid, keys in probes],
                        dtype=torch.int,
                        device="cpu",
                    )
                    torch.distributed.all_reduce(
                        counts, op=torch.distributed.ReduceOp.MIN, group=self.group
                    )
                    for (rid, keys), count in zip(probes, counts.tolist(), strict=True):
                        if count:
                            self.decisions[rid] = keys[:count]
                    # Install on every rank before admission on the normal request channel.
                    torch.distributed.barrier(group=self.group)
                if future is not None:
                    future.set_result(None)
                    future = None
        except Exception as exc:
            if future is not None:
                future.set_exception(exc)
            self.error = exc
            logger.exception("PP prefix agreement worker stopped")

    def lookup(self, rid, transfers, *, resume=True):
        req = self.active.get(rid)
        prefix = getattr(req, "_ucm_pp_prefix", ())
        keys = next((t.keys for t in transfers if t.name == PoolName.KV), None)
        if not keys or not prefix:
            return []
        try:
            offset = prefix.index(keys[0])
        except ValueError:
            return []
        count = min(len(keys), len(prefix) - offset)
        return (
            list(range(1, count + 1))
            if list(keys[:count]) == prefix[offset : offset + count]
            else []
        )

    def close(self):
        if self.leader and self.thread.is_alive():
            self.jobs.put(None)
        self.thread.join()
        torch.distributed.destroy_process_group(self.group)


def bind_pp(cache, linker):
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.runtime_context import get_parallel

    if (
        get_parallel().dp_size != 1
        or torch.distributed.get_world_size() != cache.pp_size * linker._tp_size
    ):
        linker.lookup = lambda *args, **kwargs: []
        logger.warning("PP external reads require a single TP/PP replica")
        return
    agreement = PrefixAgreement(cache, linker)
    cache._ucm_pp_agreement = agreement
    linker.lookup = agreement.lookup
    close = linker.close

    def close_linker():
        if not linker._closed:
            agreement.close()
        close()

    linker.close = close_linker
    _install_ingress(Scheduler)


def _install_ingress(Scheduler):
    from sglang.srt.managers.scheduler_components.request_receiver import (
        SchedulerRequestReceiver,
    )

    ingest = Scheduler.ingest_requests
    if getattr(ingest, "_ucm_pp", False):
        return
    enqueue = Scheduler._add_request_to_queue
    pull = SchedulerRequestReceiver._pull_raw_reqs
    current = ContextVar("ucm_pp_ingress", default=None)

    @wraps(pull)
    def pull_raw(receiver):
        state = current.get()
        if state is not None and state.leader:
            return state.poll(lambda: pull(receiver))
        return pull(receiver)

    @wraps(ingest)
    def ingest_requests(self):
        state = getattr(self.tree_cache, "_ucm_pp_agreement", None)
        token = current.set(state)
        try:
            items = ingest(self)
            if state is not None:
                for req in _requests(items):
                    state.decisions.pop(req.rid, None)
            return items
        finally:
            current.reset(token)

    @wraps(enqueue)
    def enqueue_request(self, req, *args, **kwargs):
        state = getattr(self.tree_cache, "_ucm_pp_agreement", None)
        if state is not None and req.rid in state.decisions:
            req._ucm_pp_prefix = state.decisions.pop(req.rid)
            state.active[req.rid] = req
        return enqueue(self, req, *args, **kwargs)

    ingest_requests._ucm_pp = True
    SchedulerRequestReceiver._pull_raw_reqs = pull_raw
    Scheduler.ingest_requests = ingest_requests
    Scheduler._add_request_to_queue = enqueue_request
