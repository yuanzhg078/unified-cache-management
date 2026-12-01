"""PP admission tests with a two-rank CPU collective and SGLang request doubles."""

import sys
from concurrent.futures import Future
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from queue import Queue
from threading import Barrier, Event, Thread
from types import SimpleNamespace
from weakref import WeakValueDictionary

import numpy as np
import pytest
from common.sglang_utils import load_source


@dataclass
class Request:
    rid: str
    input_ids: list


class Receiver:
    def __init__(self, requests):
        self.requests = requests

    def _pull_raw_reqs(self):
        result, self.requests = self.requests, []
        return result


@pytest.mark.parametrize("remote_pages,expected", [(0, []), (2, [1]), (3, [1, 2])])
def test_pp_admission_and_device_tail(monkeypatch, remote_pages, expected):
    barrier = Barrier(2, timeout=4)
    shared = {}
    gate = Event()
    entered = Event()
    states = []
    transfer = lambda name, keys: SimpleNamespace(name=name, keys=keys)
    req = Request("r", list(range(13)))
    pending = Future()
    for rank in range(2):

        def broadcast(message, *, src, group, rank=rank):
            if rank == src:
                shared["message"] = message[0]
            barrier.wait()
            message[0] = shared["message"]
            barrier.wait()

        def reduce(counts, *, op, group, rank=rank):
            shared[rank] = counts.copy()
            barrier.wait()
            counts[:] = np.minimum(shared[0], shared[1])
            barrier.wait()

        dist = SimpleNamespace(
            new_group=lambda **_: None,
            get_rank=lambda _, r=rank: r,
            broadcast_object_list=broadcast,
            all_reduce=reduce,
            ReduceOp=SimpleNamespace(MIN="min"),
            barrier=lambda **_: barrier.wait(),
            destroy_process_group=lambda _: None,
        )
        module = load_source(
            "ucm/integration/sglang/patch/v0520/pp_prefix.py",
            torch=SimpleNamespace(distributed=dist, int=int, tensor=np.asarray),
            Thread=Thread,
            Queue=Queue,
            Future=Future,
            WeakValueDictionary=WeakValueDictionary,
            PoolTransfer=transfer,
            PoolName=SimpleNamespace(KV="kv"),
            TokenizedGenerateReqInput=Request,
            BatchTokenizedGenerateReqInput=tuple,
            ContextVar=ContextVar,
            wraps=wraps,
        )
        module.torch.tensor = lambda values, **kwargs: np.array(values)

        def lookup(rid, transfers, *, resume, rank=rank):
            entered.set()
            assert gate.wait(3)
            return list(range(1, len(transfers[0].keys) + 1))

        receipts = lambda keys, r=rank: (
            {pending} if r == 1 and keys[0] == remote_pages else set()
        )
        state = module.PrefixAgreement(
            SimpleNamespace(page_size=4),
            SimpleNamespace(lookup=lookup, get_layerwise_receipts=receipts),
        )
        state._keys = lambda _: [0, 1, 2]
        states.append(state)

    leader, peer = states

    class Scheduler:
        def __init__(self, state, requests):
            self.tree_cache = SimpleNamespace(_ucm_pp_agreement=state)
            self.receiver = Receiver(requests)

        def ingest_requests(self):
            items = self.receiver._pull_raw_reqs()
            for item in items:
                self._add_request_to_queue(item)
            return items

        def _add_request_to_queue(self, req):
            pass

    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.managers.scheduler_components.request_receiver",
        SimpleNamespace(SchedulerRequestReceiver=Receiver),
    )
    monkeypatch.setattr(Receiver, "_pull_raw_reqs", Receiver._pull_raw_reqs)
    module._install_ingress(Scheduler)
    first = Scheduler(leader, [req])
    last = Scheduler(peer, [])
    try:
        assert first.ingest_requests() == []
        assert entered.wait(2)
        assert first.ingest_requests() == []
        assert last.ingest_requests() == []
        gate.set()
        leader.pending[1].result(timeout=3)
        assert first.ingest_requests() == [req]
        last.receiver.requests = [Request(req.rid, req.input_ids)]
        received = last.ingest_requests()
        assert received[0].rid == req.rid
        for state in states:
            assert state.lookup("r", [transfer("kv", [1, 2])]) == expected
            assert state.lookup("r", [transfer("kv", ["other"])]) == []
            assert not state.decisions
        short = Request("short", [1, 2])
        first.receiver.requests = [short]
        assert first.ingest_requests() == [short]
        assert leader.pending is None
    finally:
        gate.set()
        leader.close()
        peer.close()
