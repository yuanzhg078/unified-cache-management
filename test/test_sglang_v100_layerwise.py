# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""CPU tests of the v1.0 scheduler/worker boundary and asynchronous PUT path."""

import sys
import threading
from collections import Counter, defaultdict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from queue import Empty, Queue
from types import SimpleNamespace as NS
from unittest.mock import Mock, call

import pytest
from common.sglang_utils import linker_module, load_source

torch = pytest.importorskip("torch")
ROOT = "ucm/integration/sglang/"
PATCH = ROOT + "patch/v100/"
pool = NS(KV="kv", SWA="swa", MAMBA="mamba", FULL="full")
active = ContextVar("active", default=None)
hooks = load_source(
    PATCH + "layerwise_put_patch.py", torch=torch, ContextVar=ContextVar
)
sources = load_source(
    PATCH + "layerwise_source_patch.py",
    torch=torch,
    PoolName=pool,
    ComponentType=pool,
    Counter=Counter,
    defaultdict=defaultdict,
)
wrapper = load_source(
    PATCH + "unified_cache_linker_patch.py",
    torch=torch,
    PoolName=pool,
    ForwardMode=NS(EXTEND=1, MIXED=2),
    _active_linker=active,
    contextmanager=contextmanager,
    deque=deque,
)
mod = load_source(
    ROOT + "ucm_layerwise_linker.py",
    torch=torch,
    Future=Future,
    Queue=Queue,
    Empty=Empty,
    deque=deque,
    defaultdict=defaultdict,
    _LAYERWISE_POLL_INTERVAL_S=0.001,
    _PendingOffload=linker_module._PendingOffload,
    UcmDirectLinker=linker_module.UcmDirectLinker,
    start_timing=linker_module.start_timing,
    finish_timing=linker_module.finish_timing,
)


@dataclass
class Transfer:
    name: str
    keys: list = None
    device_indices: object = None
    host_indices: object = None
    hit_policy: object = None


def kv(*keys):
    return Transfer("kv", list(keys), torch.arange(4, 4 + len(keys) * 4))


@pytest.fixture
def linker(monkeypatch):
    def init(self):
        self._offload_queue = Queue()
        self._offload_results = Queue()
        self._tp_rank = 0
        self._dump_ranks = (0,)
        self._metrics_enabled = False
        entry = NS(name="kv", layer_mapping={0: 0, 1: 1})
        self._bundles = [
            NS(name="group", source_pool="kv", layers=(0, 1), entries=[entry])
        ]
        self.pools = {"kv": entry}
        self._expand = lambda ts, **kwargs: [
            replace(t, host_indices=t.device_indices) for t in ts
        ]
        self._page_transfers = lambda ts, **kwargs: ts
        self._record_transfer_events = list
        self._wait_transfer_events = lambda events: 0
        self.adapter = Mock()
        self.adapter.prepare_offload.side_effect = lambda ts: {0: ts, 1: ts}
        self.adapter.submit_prepared_offload_layer.side_effect = (
            lambda prepared, layer: ([layer], None)
        )
        self.adapter.check.return_value = True
        self.adapter.submit_node_into.side_effect = lambda ts, tasks: tasks.append(
            "node"
        )
        self._offload_thread = threading.Thread(
            target=self._offload_worker, daemon=True
        )
        self._offload_thread.start()

    monkeypatch.setattr(linker_module.UcmDirectLinker, "__init__", init)
    obj = mod.UcmLayerWiseLinker()
    yield obj
    for queue in (obj._offload_queue, obj.put_wait_queue):
        queue.put(None)
    obj._offload_thread.join(timeout=1)
    obj.put_wait_thread.join(timeout=1)


def test_layer_ready_before_finish_does_not_publish_early(linker):
    ready = threading.Event()
    linker.start_layer_wise_saving(
        [[kv("a")], [kv("b")]], indices_ready=NS(query=ready.is_set)
    )
    done = linker.active_plan.completion
    for layer in (0, 0, 1):
        linker.save_layer(layer, NS(query=lambda: True))
    assert not linker.adapter.prepare_offload.called
    ready.set()
    linker._offload_queue.join()
    linker.put_wait_queue.join()
    assert not done.done()
    assert linker.finish_layer_wise_saving(True).result(timeout=1)
    assert linker.adapter.submit_prepared_offload_layer.call_count == 2
    merged = linker.adapter.prepare_offload.call_args.args[0]
    assert merged[0].keys == ["a", "b"]
    assert merged[0].host_indices.numel() == 8


def test_node_waits_for_both_batches_and_only_writes_missing(linker):
    first, second = Future(), Future()
    linker._block_receipts = {("group", "a"): first, ("group", "c"): second}
    linker._receipt_keys = {first: {("group", "a")}, second: {("group", "c")}}
    assert linker.offload([kv("a", "b", "c")])
    second.set_result(True)
    assert not linker.num_completed_offloads()
    first.set_result(True)
    assert linker._offload_results.get(timeout=2)
    gap = linker.adapter.submit_node_into.call_args.args[0][0]
    assert gap.keys == ["b"]
    assert gap.host_indices.tolist() == [8, 9, 10, 11]
    assert not linker._block_receipts


def test_deferred_repair_submits_once_and_preserves_empty_rank_order(linker):
    prior = Future()
    linker._block_receipts = {("group", "a"): prior}
    linker._receipt_keys = {prior: {("group", "a")}}
    queried, ready, reaped = (threading.Event() for _ in range(3))

    def query():
        queried.set()
        return ready.is_set()

    linker._record_transfer_events = lambda: [NS(query=query)]
    linker.adapter.wait.side_effect = lambda tasks: reaped.set()
    assert linker.offload([kv("a", "b")])
    linker._offload_queue.put(([], [], None))
    assert queried.wait(2)
    linker.adapter.submit_node_into.assert_not_called()
    ready.set()
    assert reaped.wait(2)
    assert not linker.num_completed_offloads()
    prior.set_result(False)
    assert linker._offload_results.get(timeout=2) is False
    assert linker._offload_results.get(timeout=2) is True
    linker.adapter.submit_node_into.assert_called_once()
    linker.adapter.wait.assert_called_once_with(["node"])


def test_idle_offload_worker_polls_next_ready_item_immediately(monkeypatch):
    # Both items arrive within one poll interval. The first leaves no work
    # to retry, so the second must finish without advancing the clock.
    monkeypatch.setattr(mod, "time", NS(perf_counter=lambda: 1.0))
    linker = Mock()
    queue = Queue()
    linker._offload_queue = queue
    done = Future()
    done.set_result(True)
    queue.put(mod._NodeAck((done,), None))
    queue.put(mod._NodeAck((done,), None))
    queue.put(None)
    mod.UcmLayerWiseLinker._offload_worker(linker)
    assert queue.unfinished_tasks == 0


@pytest.mark.parametrize("timeout", [False, True])
def test_layer_wait_drains_in_submit_order_without_blocking_submissions(linker, timeout):
    waiting, submitted, release = (threading.Event() for _ in range(3))
    layers = range(20)
    linker._bundles[0].layers = layers

    def submit(prepared, layer):
        if layer == layers[-1]:
            submitted.set()
        return [layer], None

    def wait(tasks):
        if tasks == [0]:
            waiting.set()
            release.wait(5)
            if timeout:
                raise TimeoutError("ASU PUT timed out")

    linker.adapter.submit_prepared_offload_layer.side_effect = submit
    linker.adapter.wait.side_effect = wait
    linker.start_layer_wise_saving([[kv("a")]])
    ready = NS(query=lambda: True)
    linker.save_layer(0, ready)
    try:
        assert waiting.wait(2)
        for layer in layers[1:]:
            linker.save_layer(layer, ready)
        result = linker.finish_layer_wise_saving(True)
        assert submitted.wait(2)
        assert not result.done()
        linker.adapter.wait.assert_called_once_with([0])
    finally:
        release.set()
    assert result.result(timeout=2) is (not timeout)
    linker.adapter.check.assert_not_called()
    assert linker.adapter.wait.call_args_list == [call([layer]) for layer in layers]


def test_layer_wait_drains_partial_submission_before_shutdown():
    linker = Mock(put_wait_queue=Queue())
    plan = object()
    linker.put_wait_queue.put((mod._LayerPut(plan, 0, None), [1, 2], False))
    linker.put_wait_queue.put(None)
    mod.UcmLayerWiseLinker._put_wait_worker(linker)
    linker.adapter.check.assert_not_called()
    linker.adapter.wait.assert_called_once_with([1, 2])
    linker._finish_save_layer.assert_called_once_with(plan, False)
    assert linker.put_wait_queue.unfinished_tasks == 0


def test_missing_layer_fails_after_submitted_put_drains(linker):
    release = threading.Event()
    linker.adapter.wait.side_effect = lambda tasks: release.wait(5)
    linker.start_layer_wise_saving([[kv("a")]])
    linker.save_layer(0, NS(query=lambda: True))
    result = linker.finish_layer_wise_saving(True)
    try:
        assert not result.done()
        assert linker._block_receipts[("group", "a")] is result
    finally:
        release.set()
    assert not result.result(timeout=2)
    linker.adapter.wait.assert_called_once()


def test_empty_rank_and_old_failure_do_not_erase_new_receipt(linker):
    linker._dump_ranks = (1,)
    for _ in range(2):
        assert linker.start_layer_wise_saving([[kv("a")]])
        result = linker.finish_layer_wise_saving(True)
        assert result.result(timeout=1)
        if not _:
            previous = result
    linker.invalidate_failed_receipts(previous)
    assert linker._block_receipts[("group", "a")] is result
    linker.adapter.prepare_offload.assert_not_called()


def test_source_page_reused_only_after_last_reader(linker):
    release = Mock()
    allocator = NS(device="cpu", _release_page_ids=release)
    cache = NS(
        token_to_kv_pool_allocator=allocator,
        page_size=4,
        enable_mamba_extra_buffer=False,
    )
    src = sources.SourcePages(NS(cache=cache, cache_linker=linker, _windows=()))
    t = kv("a")
    refs, blocks = src.pin([[t]])
    linker.start_layer_wise_saving([[t]])
    linker.active_plan.remaining_layers.clear()
    linker.active_plan.pending_layer_count = 0
    result = linker.finish_layer_wise_saving(True)
    src.link_sources(blocks, result)
    src.pin([[t]])
    allocator._release_page_ids(torch.tensor([1, 3]))
    assert not linker._block_receipts
    assert release.call_args.args[0].tolist() == [3]
    assert src.deferred_size("kv") == 4
    src.release(refs)
    assert release.call_count == 1
    src.release(refs)
    assert release.call_args.args[0].tolist() == [1]
    assert not src.deferred_size("kv")


def test_same_key_two_physical_sources_survives_first_free(linker):
    allocator = NS(device="cpu", _release_page_ids=Mock())
    cache = NS(
        token_to_kv_pool_allocator=allocator,
        page_size=4,
        enable_mamba_extra_buffer=False,
    )
    src = sources.SourcePages(NS(cache=cache, cache_linker=linker, _windows=()))
    t = kv("a")
    reqs = [[t], [replace(t, device_indices=t.device_indices + 4)]]
    linker._dump_ranks = (1,)
    linker.start_layer_wise_saving(reqs)
    refs, blocks = src.pin(reqs)
    completion = linker.finish_layer_wise_saving(True)
    src.link_sources(blocks, completion)
    src.release(refs)
    allocator._release_page_ids(torch.tensor([1]))
    assert linker._block_receipts[("group", "a")] is completion
    allocator._release_page_ids(torch.tensor([2]))
    assert not linker._block_receipts
    assert not src._sources_by_key


def test_swa_pressure_falls_back_before_copy(linker, monkeypatch):
    allocator = NS(device="cpu", _release_page_ids=Mock())
    available = {"full": 8, "window": 2}
    cache = NS(
        token_to_kv_pool_allocator=allocator,
        page_size=4,
        enable_mamba_extra_buffer=False,
        _pool_available=available.get,
        tree_core=NS(component_evictable_size=lambda ct: 1),
    )
    src = sources.SourcePages(NS(cache=cache, cache_linker=linker, _windows=()))
    src.window = NS(component_type="window")
    prior = [[Transfer("swa", ["old"], torch.arange(4, 8))]]
    refs, _ = src.pin(prior)
    w = NS(
        cache=cache,
        cache_linker=linker,
        pending_saves=[(Future(), refs)],
        _prepared_save=None,
    )

    def ranges(w, b, i):
        return (
            None,
            None,
            [(kv("new"), 0, 1), (Transfer("swa", ["new"], torch.arange(8, 12)), 0, 1)],
        )

    monkeypatch.setattr(wrapper, "_ranges", ranges)
    monkeypatch.setattr(wrapper, "_copy_indices", Mock())
    wrapper.prepare_layerwise_save(
        w, NS(reqs=[object()], decoding_reqs=None), copy_stream=None
    )
    assert linker.active_plan is None
    assert w._prepared_save is None
    wrapper._copy_indices.assert_not_called()
    available["window"] = 3
    assert src.has_headroom(cache, prior)


def test_outer_worker_seals_while_put_is_pending_and_unbinds_on_error(linker):
    completed = threading.Event()
    linker.adapter.wait.side_effect = lambda tasks: completed.wait(5)
    linker.sources = Mock()
    linker.sources.pin.return_value = ("refs", {})
    transfers = [[kv("a")]]
    w = NS(cache_linker=linker, pending_saves=deque())
    linker.start_layer_wise_saving(transfers)
    ready = Mock()
    w._prepared_save = (transfers, ready)
    try:
        with pytest.raises(ValueError, match="failed"), wrapper.layerwise_saving(w):
            assert active.get() is linker
            linker.save_layer(0, NS(query=lambda: True))
            raise ValueError("failed")
        assert active.get() is None and linker.active_plan is None
        assert w._prepared_save is None
        ready.synchronize.assert_called_once()
        future, refs = w.pending_saves[0]
        assert refs == "refs" and not future.done()
        assert not linker._block_receipts
    finally:
        completed.set()
    assert not future.result(timeout=2)


def test_later_batch_completes_before_earlier_without_overwriting_plan(linker):
    first_ready = threading.Event()
    futures = []
    for key in ("a", "b"):
        linker.start_layer_wise_saving([[kv(key)]])
        event = NS(query=first_ready.is_set if key == "a" else lambda: True)
        for layer in (0, 1):
            linker.save_layer(layer, event)
        futures.append(linker.finish_layer_wise_saving(True))
    assert futures[1].result(timeout=2)
    assert not futures[0].done()
    first_ready.set()
    assert futures[0].result(timeout=2)
    assert linker.adapter.wait.call_count == 4


def test_reduce_only_prefix_and_preserve_native_offload_results():
    calls = []

    def reduce(values, op):
        calls.append(values.tolist())
        if len(calls) == 1:
            values[2] = 1  # peer failed the second batch
            values[1] = 2

    futures = [Future() for _ in range(3)]
    for future in futures:
        future.set_result(True)
    w = Mock()
    w.pending_saves = deque(zip(futures, range(3)))
    w.cache._all_reduce_attn_groups = reduce
    w.num_completed_offloads.return_value = 1
    w.take_completed_offloads.return_value = [True]
    wrapper._check_hicache_events(w)
    assert calls == [[1, 3, 3], [1]]
    assert len(w.pending_saves) == 1
    w.cache_linker.invalidate_failed_receipts.assert_called_once_with(futures[1])
    w.commit_completed_offloads.assert_called_once_with([True])
    w.check_prefetch_events.assert_called_once()


def test_scheduler_prepares_before_native_input_resolution():
    trace = []

    @contextmanager
    def bind():
        trace.append("bind")
        yield
        trace.append("finish")

    w = NS(
        prepare_layerwise_save=lambda *a, **kw: trace.append("prepare"),
        layerwise_saving=bind,
    )
    worker = NS(forward_batch_generation=lambda batch: trace.append("model"))

    def run(batch):
        trace.append("resolve")
        worker.forward_batch_generation(batch)

    scheduler = NS(model_worker=worker, run_batch=run, copy_stream=object())
    wrapper.wrap_execution(scheduler)
    for mode in (2, 0):
        scheduler.run_batch(NS(tree_cache=NS(linker=w), forward_mode=mode))
    assert trace == [
        "prepare",
        "resolve",
        "bind",
        "model",
        "finish",
        "resolve",
        "model",
    ]


def test_deepseek_window_commit_and_dsa_boundary():
    trace = []

    class Backend:
        def forward(self, *args, **kwargs):
            trace.append("attention")

        def store_mla(self, *args):
            trace.append("store")

    hooks._patch_deepseek(Backend)
    hooks._patch_mla(Backend)
    model = Backend()
    model.token_to_kv_pool = NS(request_window=None)
    layer = NS(layer_id=0)
    token = hooks._active_linker.set(NS(packed_layers=set(), save_layer=trace.append))
    try:
        model.store_mla(layer)
        model.forward(None, None, None, layer, None, save_kv_cache=False)
        model.token_to_kv_pool.request_window = object()
        model.forward(None, None, None, layer, None, save_kv_cache=False)
    finally:
        hooks._active_linker.reset(token)
    assert trace == ["store", 0, 0, "attention", "attention", 0]


@pytest.mark.parametrize(
    "document", [{}, {"use_layerwise": False}, {"use_layerwise": True}]
)
@pytest.mark.parametrize(
    "module, configured",
    [
        ("ucm_direct_linker", "UcmDirectLinker"),
        ("ucm_direct_linker", "UcmLayerWiseLinker"),
        ("ucm_layerwise_linker", "UcmLayerWiseLinker"),
    ],
)
def test_yaml_selects_linker_without_changing_launch_args(
    monkeypatch, module, configured, document
):
    startup = load_source(PATCH + "__init__.py")
    args = {
        "linker_module_path": f"ucm.integration.sglang.{module}",
        "linker": configured,
        "linker_extra_config": {"UCM_CONFIG_FILE": "asu.yaml"},
        "load_mode": "prefetch",
        "prefetch_policy": "best_effort",
    }
    memory = NS(
        enable_unified_cache_external_linker=True,
        unified_cache_external_linker_backend="dynamic",
        unified_cache_external_linker_config=args,
    )
    context = NS(override=lambda tag, **kw: vars(memory).update(kw))
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.runtime_context",
        NS(get_context=lambda: context, get_memory=lambda: memory),
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.mem_cache.unified_cache.linker_factory",
        NS(
            get_startup_linker_config=lambda: (
                memory.unified_cache_external_linker_config.copy()
            )
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "ucm.integration.sglang.ucm_connector",
        NS(_load_extra_config_from_yaml=lambda path: document),
    )
    enabled = document.get("use_layerwise", False)
    assert startup._select_linker() is enabled
    assert args["linker"] == configured
    assert args["linker_module_path"] == f"ucm.integration.sglang.{module}"
    assert memory.unified_cache_external_linker_config == {
        **args,
        "linker_module_path": (
            "ucm.integration.sglang.ucm_layerwise_linker"
            if enabled
            else "ucm.integration.sglang.ucm_direct_linker"
        ),
        "linker": "UcmLayerWiseLinker" if enabled else "UcmDirectLinker",
    }


@pytest.mark.parametrize("enabled", [False, True])
def test_startup_installs_hooks_without_replacing_legacy_class(monkeypatch, enabled):
    startup = load_source(PATCH + "__init__.py")
    startup.__package__ = "ucm.integration.sglang.patch.v100"
    startup._select_linker = lambda: enabled
    trace = []
    legacy = linker_module.UcmLayerWiseLinker
    direct = NS(UcmLayerWiseLinker=legacy)

    class Scheduler:
        model_config = NS(hf_config=object())

        def init_model_worker(self):
            assert direct.UcmLayerWiseLinker is legacy
            trace.append("capture")

    for name, module in {
        "sglang.srt.managers.scheduler": NS(Scheduler=Scheduler),
        "ucm.integration.sglang": NS(ucm_direct_linker=direct),
        "ucm.integration.sglang.ucm_layerwise_linker": mod,
        f"{startup.__package__}.layerwise_put_patch": NS(
            install_layerwise_hooks=lambda config: trace.append("hooks")
        ),
        f"{startup.__package__}.unified_cache_linker_patch": NS(
            install_protocol=lambda: trace.append("protocol"),
            wrap_execution=lambda scheduler: trace.append("wrap"),
        ),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    startup.apply()
    Scheduler().init_model_worker()
    assert direct.UcmLayerWiseLinker is legacy
    expected = ["protocol", "hooks", "capture", "wrap"] if enabled else ["capture"]
    assert trace == expected


@pytest.mark.parametrize("draft", [True, False])
def test_packed_layer_requires_outer_draft_result(draft):
    trace = []
    linker = NS(
        packed_layers={0},
        active_plan=NS(remaining_layers={0}),
        save_layer=lambda layer: trace.append(layer),
    )

    @contextmanager
    def bind():
        yield linker
        trace.append("finish")

    def forward(batch):
        trace.append("target")
        if draft:
            trace.append("draft")
        return NS(next_draft_input=object() if draft else None)

    worker = NS(forward_batch_generation=forward)
    scheduler = NS(model_worker=worker, run_batch=Mock())
    wrapper.wrap_execution(scheduler)
    w = NS(layerwise_saving=bind)
    worker.forward_batch_generation(NS(tree_cache=NS(linker=w), forward_mode=1))
    assert trace == (
        ["target", "draft", 0, "finish"] if draft else ["target", "finish"]
    )


def test_private_get_tail_is_hashed_but_only_new_full_pages_are_saved(
    monkeypatch, linker
):
    trace = []
    monkeypatch.setattr(wrapper, "PoolTransfer", Transfer, raising=False)
    monkeypatch.setattr(
        wrapper, "PoolHitPolicy", NS(TRAILING_PAGES="tail"), raising=False
    )
    monkeypatch.setattr(
        wrapper, "RadixKey", lambda ids, extra, **kw: ids[: kw["limit"]], raising=False
    )
    monkeypatch.setattr(wrapper, "is_virtual_node", lambda node: False, raising=False)

    def hashes(tail, prior, page_size):
        trace.append((list(tail), prior))
        return ["get", "new1", "new2"]

    monkeypatch.setattr(wrapper, "get_storage_hash_str", hashes, raising=False)
    monkeypatch.setattr(wrapper, "_copy_indices", lambda *a: trace.append("copy"))
    req = NS(
        full_untruncated_fill_ids=list(range(24)),
        extra_key=None,
        cache_salt=None,
        last_node=9,
        skip_radix_cache_insert=False,
        kv=NS(cache_protected_len=4, req_pool_idx=0, get_evicted_seqlen=lambda _: 0),
    )
    batch = NS(
        reqs=[req, object()],
        decoding_reqs=[object()],
        prefix_lens=[10],
        extend_lens=[7],
    )
    cache = NS(
        page_size=4,
        tree_core=NS(is_eagle=False),
        req_to_token_pool=NS(req_to_token=torch.arange(24).reshape(1, -1)),
        get_last_hash_value=lambda node: "tree",
    )
    window = NS(
        window_sub_pool="swa",
        full_window_pages=1,
        pool_name="swa",
        _translate_full_to_swa=lambda slots: slots + 100,
    )
    linker.sources = NS(window=window, mamba=None)
    w = NS(cache=cache, cache_linker=linker, pending_saves=deque())
    wrapper.prepare_layerwise_save(w, batch, copy_stream=None)
    assert trace == ["copy", (list(range(4, 16)), "tree")]
    full, swa = w._prepared_save[0][0]
    assert full.keys == ["new1", "new2"]
    assert full.device_indices.tolist() == list(range(8, 16))
    assert swa.keys == ["new2"]
    assert swa.device_indices.tolist() == list(range(112, 116))


def test_partial_node_submission_does_not_block_next_layer_or_release_early(linker):
    started, complete, submitted = (threading.Event() for _ in range(3))

    def partial(ts, tasks):
        tasks.append("slow")
        started.set()
        raise RuntimeError("second store failed")

    linker.adapter.submit_node_into.side_effect = partial
    linker.adapter.check.side_effect = lambda t: t != "slow" or complete.is_set()
    linker.adapter.submit_prepared_offload_layer.side_effect = lambda _, layer: (
        [layer],
        submitted.set(),
    )
    linker._offload_queue.put(([kv("node")], [], None))
    assert started.wait(2)
    linker.start_layer_wise_saving([[kv("new")]])
    for layer in (0, 1):
        linker.save_layer(layer, NS(query=lambda: True))
    future = linker.finish_layer_wise_saving(True)
    assert submitted.wait(2)
    assert future.result(timeout=2)
    assert not linker.num_completed_offloads()
    complete.set()
    assert not linker._offload_results.get(timeout=2)
    linker.adapter.wait.assert_any_call(["slow"])


def test_only_missing_store_is_submitted_for_same_logical_page(linker):
    other = NS(name="packed", source_pool="kv", entries=[linker.pools["kv"]])
    linker._bundles.append(other)
    prior = Future()
    prior.set_result(True)
    linker._block_receipts = {("group", "a"): prior}
    linker._receipt_keys = {prior: {("group", "a")}}
    linker._page_transfers = Mock(side_effect=lambda ts, **kw: ts)
    assert linker.offload([kv("a")])
    assert linker._offload_results.get(timeout=2)
    assert linker._page_transfers.call_args.kwargs["bundles"] == [other]


def test_min_counts_done_after_failure_but_retires_only_through_first_failure():
    futures = [Future() for _ in range(3)]
    for f, ok in zip(futures, (True, False, True)):
        f.set_result(ok)
    w = Mock()
    w.pending_saves = deque(zip(futures, range(3)))
    w.num_completed_offloads.return_value = 0
    w.take_completed_offloads.return_value = []
    wrapper._check_hicache_events(w)
    assert w.cache._all_reduce_attn_groups.call_count == 1
    assert w.cache._all_reduce_attn_groups.call_args.args[0].tolist() == [0, 3, 1]
    assert list(w.pending_saves) == [(futures[-1], 2)]
    w.cache_linker.invalidate_failed_receipts.assert_called_once_with(futures[1])


@pytest.fixture
def mamba_cache(linker, monkeypatch):
    allocate = Mock(return_value=torch.tensor([11]))
    component = NS(
        checkpoint_takes_state_slot=Mock(return_value=True),
        _try_alloc_mamba_slot=allocate,
    )
    alloc = NS(
        device="cpu",
        _release_page_ids=Mock(),
        state_slots=NS(device="cpu", free=Mock()),
    )
    cache = NS(
        token_to_kv_pool_allocator=alloc,
        page_size=4,
        enable_mamba_extra_buffer=True,
        components={"mamba": component},
    )
    w = NS(
        cache=cache,
        cache_linker=linker,
        _windows=(),
        prefetch_size=lambda pool: 0,
        _clear_state=Mock(),
    )
    monkeypatch.setattr(wrapper, "SourcePages", sources.SourcePages, raising=False)
    wrapper._attach(w)
    return w, component, allocate, linker.sources


def test_mamba_only_deferred_frees_count_toward_prefetch_size(mamba_cache):
    w, _, _, src = mamba_cache
    alloc = w.cache.token_to_kv_pool_allocator
    refs, _ = src.pin([[Transfer("mamba", ["a"], torch.tensor([7]))]])
    assert w.prefetch_size("mamba") == 0
    original_free = src._releasers["mamba"][0]
    alloc.state_slots.free(torch.tensor([7]), owned=True)
    original_free.assert_not_called()
    assert w.prefetch_size("mamba") == 1
    # A different pool should not touch the tensor to check MAMBA readers.
    opaque = object()
    alloc._release_page_ids(opaque)
    src._releasers["kv"][0].assert_called_once_with(opaque)
    src.release(refs)
    assert original_free.call_args.args[0].tolist() == [7]
    assert w.prefetch_size("mamba") == 0


@pytest.fixture
def mamba_prefill(linker, mamba_cache, monkeypatch):
    w, _, _, _ = mamba_cache
    cache = w.cache
    monkeypatch.setattr(wrapper, "PoolTransfer", Transfer, raising=False)
    monkeypatch.setattr(
        wrapper, "PoolHitPolicy", NS(TRAILING_PAGES="tail"), raising=False
    )
    monkeypatch.setattr(
        wrapper, "RadixKey", lambda ids, extra, **kw: ids[: kw["limit"]], raising=False
    )
    monkeypatch.setattr(
        wrapper,
        "get_storage_hash_str",
        lambda tokens, *a, **kw: tokens[3::4],
        raising=False,
    )
    cache.req_to_token_pool = NS(req_to_token=torch.arange(4, 20).reshape(2, 8))
    cache.tree_core = NS(is_eagle=False, component_evictable_size=lambda _: 0)
    linker._bundles.append(
        NS(name="state", source_pool="mamba", layers=(2,), entries=[NS(name="mamba")])
    )
    reqs = [
        NS(
            rid=rid,
            session=None,
            finished=lambda: False,
            skip_radix_cache_insert=False,
            full_untruncated_fill_ids=[rid + str(j) for j in range(1, 9)],
            extra_key=None,
            cache_salt=None,
            last_node=None,
            kv=NS(
                cache_protected_len=0,
                req_pool_idx=i,
                mamba_last_track_seqlen=8,
                mamba_ping_pong_track_buffer=torch.tensor([12, 7 + 2 * i]),
                mamba_last_track_idx=1,
                mamba_next_track_idx=0,
            ),
        )
        for i, rid in enumerate(("a", "b"))
    ]
    batch = NS(
        reqs=reqs,
        prefix_lens=[0, 0],
        extend_lens=[8, 8],
        decoding_reqs=None,
        enable_overlap=True,
        chunked_req=None,
        mamba_prefill_track_mask_cpu=[True, True],
        mamba_track_indices=torch.tensor([7, 9]),
    )
    return w, batch


def test_mamba_prefill_uses_tracked_slots_without_allocating(
    linker, mamba_prefill, mamba_cache
):
    w, batch = mamba_prefill
    _, _, allocate, src = mamba_cache
    # Even under pressure, only native checkpointing can ask for a slot.
    allocate.return_value = None
    refs, _ = src.pin([[Transfer("mamba", ["prev"], torch.tensor([5]))]])
    w.pending_saves.append((Future(), refs))
    wrapper.prepare_layerwise_save(w, batch, copy_stream=None)
    requests, _ = w._prepared_save
    assert [ts[0].keys for ts in requests] == [["a4", "a8"], ["b4", "b8"]]
    assert [ts[1].device_indices.item() for ts in requests] == [7, 9]
    assert linker.active_plan.remaining_layers == {0, 1, 2}
    with wrapper.layerwise_saving(w):
        for layer in (0, 1, 2):
            linker.save_layer(layer, NS(query=lambda: True))
    assert w.pending_saves[-1][0].result(timeout=2)
    assert linker.adapter.submit_prepared_offload_layer.call_count == 3
    allocate.assert_not_called()
    assert w.prefetch_size("mamba") == 0
    for ts in requests:
        assert linker.offload(ts)
        assert linker._offload_results.get(timeout=2)
    linker.adapter.submit_node_into.assert_not_called()


def test_mamba_success_and_load_never_inspect_tracking_slot(mamba_cache):
    w, component, allocate, src = mamba_cache
    refs, _ = src.pin([[Transfer("mamba", ["a"], torch.tensor([7]))]])
    w.pending_saves.append((Future(), refs))
    req = object()  # Any attempt to read req.kv would fail.
    assert component._try_alloc_mamba_slot(req) is allocate.return_value
    allocate.assert_called_once_with(req)
    allocate.return_value = None
    assert component._try_alloc_mamba_slot() is None


def test_mamba_failure_filters_by_pool_and_last_physical_slot(
    mamba_prefill, mamba_cache
):
    w, batch = mamba_prefill
    _, component, allocate, src = mamba_cache
    allocate.return_value = None
    assert component._try_alloc_mamba_slot(object()) is None  # no pinned states
    readers = []
    for pool_name, slot in [("kv", 7), ("mamba", 12), ("mamba", 7), ("mamba", 7)]:
        size = 1 if pool_name == "mamba" else src.page_size
        indices = torch.arange(slot * size, (slot + 1) * size)
        refs, _ = src.pin([[Transfer(pool_name, ["key"], indices)]])
        future = Mock(spec=Future)
        future.done.return_value = False
        readers.append(future)
        w.pending_saves.append((future, refs))
    # S7 is the last snapshot. S12 is the next ping-pong position.
    assert component._try_alloc_mamba_slot(batch.reqs[0]) is None
    for other in readers[:2]:
        other.result.assert_not_called()
    for reader in readers[2:]:
        reader.result.assert_called_once_with()
        reader.done.return_value = True
    assert component._try_alloc_mamba_slot(batch.reqs[0]) is None
    assert len(w.pending_saves) == 4
    for reader in readers[2:]:
        reader.result.assert_called_once_with()


@pytest.mark.parametrize("success", [True, False])
def test_mamba_failed_replacement_waits_for_local_put_without_retiring(
    linker, mamba_prefill, mamba_cache, success
):
    w, batch = mamba_prefill
    _, component, allocate, src = mamba_cache
    allocate.return_value = None
    waiting, release = threading.Event(), threading.Event()

    def wait(tasks):
        if tasks == [2]:
            release.wait(5)
            if not success:
                raise RuntimeError("ASU PUT failed")

    linker.adapter.wait.side_effect = wait
    wrapper.prepare_layerwise_save(w, batch, copy_stream=None)
    with wrapper.layerwise_saving(w):
        for layer in (0, 1, 2):
            linker.save_layer(layer, NS(query=lambda: True))
    completion, refs = w.pending_saves[0]
    result = completion.result

    def observe_wait():
        allocate.assert_called_once_with(batch.reqs[0])
        waiting.set()
        return result(timeout=3)

    completion.result = observe_wait
    with ThreadPoolExecutor(max_workers=1) as executor:
        checkpoint = executor.submit(component._try_alloc_mamba_slot, batch.reqs[0])
        try:
            assert waiting.wait(2) and not checkpoint.done()
        finally:
            release.set()
        assert checkpoint.result(timeout=2) is None
    assert result() is success
    assert list(w.pending_saves) == [(completion, refs)]
    assert src._pinned_pages["mamba"][7] == 1


def test_final_prefill_uses_native_checkpoint_and_original_slot(
    linker, mamba_prefill, mamba_cache
):
    w, batch = mamba_prefill
    _, component, allocate, _ = mamba_cache
    # A deferred checkpoint and a branch snapshot in the same overlapped batch.
    component.checkpoint_takes_state_slot.side_effect = [False, True]
    batch.reqs[1].kv.mamba_last_track_seqlen = 4
    wrapper.prepare_layerwise_save(w, batch, copy_stream=None)
    (a, b), _ = w._prepared_save
    assert len(a) == 1
    assert b[1].keys == ["b4"] and b[1].device_indices.tolist() == [9]
    allocate.assert_not_called()
    with wrapper.layerwise_saving(w):
        for layer in (0, 1, 2):
            linker.save_layer(layer, NS(query=lambda: True))
    assert w.pending_saves[-1][0].result(timeout=2)
    # A's later node has a state that was not part of the early PUT.
    assert linker.offload([a[0], Transfer("mamba", ["a8"], torch.tensor([7]))])
    assert linker._offload_results.get(timeout=2)
    repair = linker.adapter.submit_node_into.call_args.args[0]
    assert [(t.name, t.keys) for t in repair] == [("mamba", ["a8"])]


def test_untracked_and_unaligned_state_keep_both_dsa_transfers(
    mamba_prefill, mamba_cache
):
    w, batch = mamba_prefill
    _, component, allocate, _ = mamba_cache
    batch.mamba_prefill_track_mask_cpu[0] = False
    batch.reqs[1].kv.mamba_last_track_seqlen = 6
    wrapper.prepare_layerwise_save(w, batch, copy_stream=None)
    requests, _ = w._prepared_save
    assert [[t.name for t in ts] for ts in requests] == [["kv"], ["kv"]]
    component.checkpoint_takes_state_slot.assert_called_once_with(batch.reqs[1])
    allocate.assert_not_called()


def test_kda_replay_reuses_breakpoint_but_hands_off_unique_events(monkeypatch):
    class Capture:
        def __exit__(self, *args):
            return False

    class Backend:
        def forward_extend(self, layer):
            return layer.layer_id

    stream, callback = Mock(), Mock()
    cuda = NS(
        is_current_stream_capturing=lambda: True,
        Stream=lambda: stream,
        Event=Mock(side_effect=lambda **kw: Mock()),
    )
    monkeypatch.setattr(hooks, "torch", NS(cuda=cuda, compiler=torch.compiler))
    monkeypatch.setattr(hooks, "get_stream", lambda name: stream, raising=False)
    monkeypatch.setattr(
        hooks,
        "make_external_event",
        lambda device: device.Event(external=True),
        raising=False,
    )
    capture = Capture()
    capture._current_graph = object()
    capture.cuda_graph = NS(_segments=[], _break_fns=[callback])
    hooks._patch_kda(Backend, Capture, lambda: capture)
    assert Backend().forward_extend(NS(layer_id=3)) == 3
    graph_event = capture._ucm_layers[0][0][1]
    assert not capture.__exit__(None, None, None)
    assert len(capture.cuda_graph._break_fns) == 1
    handed = []
    for _ in range(2):
        linker = NS(
            packed_layers=set(), active_plan=NS(remaining_layers={3}), save_layer=Mock()
        )
        token = hooks._active_linker.set(linker)
        try:
            capture.cuda_graph._break_fns[0]()
        finally:
            hooks._active_linker.reset(token)
        layer, ready = linker.save_layer.call_args.args
        assert layer == 3
        ready.record.assert_called_once_with(stream)
        handed.append(ready)
    assert handed[0] is not handed[1]
    assert callback.call_count == 2
    assert stream.wait_event.call_count == 2
    stream.wait_event.assert_called_with(graph_event)
