"""Layer submission, completion ordering and failure draining."""

import queue
import types
import unittest
from concurrent.futures import Future
from functools import wraps
from unittest.mock import Mock, patch

from common.sglang_utils import linker_module, load_source


class LoadWorkerTest(unittest.TestCase):
    def run_worker(
        self,
        *,
        fail_submit=None,
        fail_wait=None,
        fail_check=None,
        forward_event=False,
        supports_prerequisite=False,
        handle=42,
        prefetch=False,
        cancelled=False,
        owned_layers=None,
    ):
        events = []
        submitted = []
        reaped = set()
        obj = object.__new__(linker_module.UcmDirectLinker)
        obj.num_layers = 4
        obj._owned_layers = owned_layers
        obj._report_layer_split_failure = lambda error: events.append(
            ("fatal", str(error))
        )
        obj._tp_rank = 0
        obj._dp_rank = obj._attn_dp_rank = 0
        obj._requires_load_finish = True
        obj._load_queue = queue.Queue()
        obj._load_results = {
            0: types.SimpleNamespace(
                set_result=lambda ok: events.append(("result", ok))
            )
        }
        obj._page_transfers = lambda transfers, **kwargs: transfers
        obj.layer_done_counter = types.SimpleNamespace(
            complete=lambda batch, layer: events.append(("complete", layer)),
            fail=lambda batch, error: events.append(("fail", str(error))),
        )

        def submit(prepared, layer, prerequisite_handle=0, *, on_submit_error=None):
            self.assertEqual(
                on_submit_error is not None, owned_layers is not None and not prefetch
            )
            self.assertIn(("indices_ready", None), events)
            if forward_event:
                if supports_prerequisite and handle:
                    self.assertNotIn(("forward_done", None), events)
                    self.assertEqual(prerequisite_handle, handle)
                else:
                    self.assertIn(("forward_done", None), events)
                    self.assertEqual(prerequisite_handle, 0)
            events.append(("submit", layer))
            if layer == fail_submit:
                error = RuntimeError("submit failed")
                if on_submit_error is not None:
                    on_submit_error(error)
                raise error
            submitted.append(layer)
            return [layer]

        def check(layer):
            self.assertIsNone(owned_layers, "split GET must use Wait without Check")
            self.assertNotIn(layer, reaped)
            if layer == fail_check:
                raise RuntimeError("check failed")
            # First layer finishes while later layers are still being submitted.
            return layer == 0 and len(submitted) >= 2

        def wait(tasks):
            for layer in tasks:
                self.assertNotIn(layer, reaped)
                reaped.add(layer)
                events.append(("wait", layer))
                if layer == fail_wait:
                    raise RuntimeError("wait failed")

        obj.adapter = types.SimpleNamespace(
            supports_transfer_prerequisite=supports_prerequisite,
            prepare_load=lambda transfers: transfers,
            submit_prepared_load_layer=submit,
            check=check,
            wait=wait,
        )
        ready_events = [
            types.SimpleNamespace(
                synchronize=lambda: events.append(("indices_ready", None))
            )
        ]
        if forward_event:
            ready_events.append(
                types.SimpleNamespace(
                    cuda_event=handle,
                    synchronize=lambda: events.append(("forward_done", None)),
                )
            )
        transfer = types.SimpleNamespace(page_keys=("page1", "page2"))
        if prefetch:
            future = Future()
            future.add_done_callback(
                lambda f: events.append(
                    ("result", "cancelled" if f.cancelled() else f.result())
                )
            )
            if cancelled:
                future.cancel()
            obj._load_queue.put(
                linker_module._PrefetchLoad([transfer], ready_events, future)
            )
        else:
            obj._load_queue.put((0, {"req": [transfer]}, ready_events))
        obj._load_queue.put(None)
        obj._load_worker()
        self.assertEqual(obj._load_queue.unfinished_tasks, 0)
        self.assertEqual(reaped, set(submitted))
        return events

    def test_prefetch_completes_after_all_layers_without_layer_notifications(self):
        with patch.object(linker_module, "Future", Future, create=True):
            events = self.run_worker(prefetch=True)
        self.assertEqual(events[-1], ("result", True))
        self.assertEqual(len([e for e in events if e[0] == "wait"]), 4)
        self.assertFalse(any(e[0] in ("complete", "fail") for e in events))

    def test_prefetch_failures_drain_before_future_completion(self):
        for failure in ({"fail_submit": 2}, {"fail_wait": 1}, {"fail_check": 0}):
            with self.subTest(**failure):
                events = self.run_worker(prefetch=True, **failure)
                self.assertEqual(events[-1], ("result", False))
                self.assertFalse(any(e[0] in ("complete", "fail") for e in events))

    def test_cancelled_prefetch_never_touches_device(self):
        events = self.run_worker(prefetch=True, cancelled=True)
        self.assertEqual(events, [("result", "cancelled")])

    def test_prefetch_entry_records_dependencies_and_rejects_unavailable_worker(self):
        obj = object.__new__(linker_module.UcmDirectLinker)
        obj.num_layers = 4
        obj._closed = False
        obj._load_thread = types.SimpleNamespace(is_alive=lambda: True)
        obj._load_queue = queue.Queue()
        obj._expand = lambda transfers, **kwargs: transfers
        obj._freeze_gc_once = lambda: None
        ready = [object()]
        obj._record_transfer_events = lambda: ready
        transfers = [object()]
        with patch.object(linker_module, "Future", Future, create=True):
            future = obj.prefetch(transfers)
            task = obj._load_queue.get_nowait()
            self.assertIs(task.future, future)
            self.assertIs(task.ready_events, ready)
            self.assertIs(task.transfers, transfers)
            self.assertFalse(future.done())
            self.assertIsNone(obj.prefetch([]))
            obj._closed = True
            self.assertIsNone(obj.prefetch(transfers))
            obj._closed = False
            obj._load_thread = types.SimpleNamespace(is_alive=lambda: False)
            self.assertIsNone(obj.prefetch(transfers))
        self.assertTrue(obj._load_queue.empty())

    def test_submission_continues_and_ready_layers_publish_early(self):
        events = self.run_worker()
        self.assertLess(events.index(("submit", 1)), events.index(("wait", 0)))
        self.assertLess(events.index(("complete", 0)), events.index(("submit", 2)))
        self.assertLess(events.index(("submit", 3)), events.index(("wait", 1)))
        self.assertEqual([e[1] for e in events if e[0] == "complete"], list(range(4)))
        self.assertEqual(events[-1], ("result", True))

    def test_failures_drain_submitted_layers(self):
        for kwargs in ({"fail_submit": 2}, {"fail_wait": 1}, {"fail_check": 0}):
            with self.subTest(**kwargs):
                events = self.run_worker(**kwargs)
                self.assertEqual(events[-1], ("result", False))
                failure = next(i for i, e in enumerate(events) if e[0] == "fail")
                self.assertTrue(
                    all(i < failure for i, e in enumerate(events) if e[0] == "wait")
                )

    def test_split_get_submits_only_owned_layers_before_waiting(self):
        with patch.object(linker_module.logger, "info") as info:
            events = self.run_worker(owned_layers=(2, 3))
        message, *args = info.call_args.args
        self.assertEqual(
            message % tuple(args),
            "[LayerSplit] GET complete mode=layer_wise cp_rank=0 tp_rank=0 "
            "layers=2-3 pages=2 load_batch_id=0 request_ids=['req']",
        )
        self.assertEqual(
            events,
            [
                ("indices_ready", None),
                ("submit", 2),
                ("submit", 3),
                ("wait", 2),
                ("complete", 2),
                ("wait", 3),
                ("complete", 3),
                ("result", True),
            ],
        )

    def test_split_failure_signals_only_for_layerwise_get(self):
        for failure, message, drain_layer in (
            ({"fail_submit": 3}, "submit failed", 2),
            ({"fail_wait": 2}, "wait failed", 3),
        ):
            with self.subTest(failure=message):
                events = self.run_worker(owned_layers=(2, 3), **failure)
                self.assertEqual(events.count(("fatal", message)), 1)
                self.assertLess(
                    events.index(("fatal", message)), events.index(("wait", drain_layer))
                )
                self.assertEqual(events[-1], ("result", False))

                events = self.run_worker(
                    owned_layers=(2, 3), prefetch=True, **failure
                )
                self.assertNotIn(("fatal", message), events)
                self.assertNotIn(("fail", message), events)
                self.assertEqual(events[-2:], [("wait", drain_layer), ("result", False)])

    def test_empty_split_keeps_load_completion_order_without_store_tasks(self):
        self.assertEqual(
            self.run_worker(owned_layers=()),
            [("indices_ready", None), ("result", True)],
        )

    def test_split_pool_excludes_placeholders_and_preserves_global_layers(self):
        split = load_source(
            "ucm/integration/sglang/dsa_layer_split.py",
            PoolName=types.SimpleNamespace(KV="kv", INDEXER="indexer"),
            LayerWiseLoadCounter=object,
        )
        placeholder = types.SimpleNamespace(shape=(0,))
        buffer = types.SimpleNamespace(shape=(128,))
        pool = types.SimpleNamespace(
            layer_num=5,
            start_layer=0,
            page_size=64,
            kv_buffer=[placeholder] * 3 + [buffer] * 2,
            index_k_with_scale_buffer=[placeholder] * 3 + [buffer] * 2,
        )
        group = Mock()
        assembler = types.SimpleNamespace(
            DevicePoolEntry=types.SimpleNamespace, DevicePoolGroup=group
        )
        with patch.dict(
            "sys.modules",
            {"sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler": assembler},
        ):
            split.build_device_pool_group(pool, 64, (3, 4))
            entries, layers, page_size = group.call_args.args
            self.assertEqual((layers, page_size), (5, 64))
            self.assertEqual([entry.name for entry in entries], ["kv", "indexer"])
            for entry in entries:
                self.assertEqual(entry.components, [[buffer, buffer]])
                self.assertEqual(entry.layer_mapping, {3: 0, 4: 1})
            self.assertFalse(entries[0].rows_are_pages)
            self.assertTrue(entries[1].rows_are_pages)
            split.build_device_pool_group(pool, 64, ())
            group.assert_called_with([], 5, 64, rank_replicated=True)

    def test_split_counter_reclaims_batch_after_last_owned_layer(self):
        counters = load_source(
            "ucm/integration/sglang/patch/v0520/layerwise_load_counter.py",
            Future=Future,
        )
        split = load_source(
            "ucm/integration/sglang/dsa_layer_split.py",
            wraps=wraps,
            LayerWiseLoadCounter=counters.LayerWiseLoadCounter,
        )
        broadcast = Mock()
        pool = types.SimpleNamespace(
            layer_num=5,
            start_layer=0,
            _broadcast_tensor_from_owner=broadcast,
        )
        counter = split.DsaLayerSplitLoadCounter(pool, (2, 3))
        batch = counter.update_producer()
        counter.set_consumer(batch)
        futures = counter.futures[batch]
        self.assertEqual(len(futures), 2)
        with patch.object(Future, "result", side_effect=AssertionError("unexpected wait")):
            pool._broadcast_tensor_from_owner("kv", 1)
        broadcast.assert_called_once_with("kv", 1)
        broadcast.reset_mock()
        with (
            patch.object(futures[0], "result", side_effect=RuntimeError("not ready")),
            self.assertRaisesRegex(RuntimeError, "not ready"),
        ):
            pool._broadcast_tensor_from_owner("kv", 2)
        broadcast.assert_not_called()
        counter.complete(batch, 2)
        self.assertTrue(futures[0].done())
        self.assertFalse(futures[1].done())
        pool._broadcast_tensor_from_owner("kv", 2)
        broadcast.assert_called_once_with("kv", 2)
        self.assertIn(batch, counter.futures)
        counter.complete(batch, 3)
        self.assertIn(batch, counter.futures)
        pool._broadcast_tensor_from_owner("kv", 3)
        broadcast.assert_called_with("kv", 3)
        self.assertNotIn(batch, counter.futures)
        self.assertTrue(counter.finish(batch))
        counter.close()
        self.assertIs(pool._broadcast_tensor_from_owner, broadcast)

        empty_counter = split.DsaLayerSplitLoadCounter(pool, ())
        self.addCleanup(empty_counter.close)
        empty_batch = empty_counter.update_producer()
        self.assertEqual(empty_batch, 0)
        self.assertNotIn(empty_batch, empty_counter.futures)
        self.assertTrue(empty_counter.finish(empty_batch))

    def test_forward_event_is_passed_to_every_layer(self):
        events = self.run_worker(forward_event=True, supports_prerequisite=True)
        self.assertEqual(events[-1], ("result", True))

    def test_forward_event_falls_back_to_cpu_wait(self):
        for supports, handle in ((False, 42), (True, 0)):
            with self.subTest(supports=supports, handle=handle):
                events = self.run_worker(
                    forward_event=True,
                    supports_prerequisite=supports,
                    handle=handle,
                )
                self.assertLess(
                    events.index(("indices_ready", None)),
                    events.index(("forward_done", None)),
                )
                self.assertEqual(events[-1], ("result", True))

    def test_start_records_indices_and_forward_on_their_streams(self):
        records = []
        forward_stream = object()

        def event():
            index = len(records)
            records.append(None)
            return types.SimpleNamespace(
                record=lambda stream=None: records.__setitem__(index, stream)
            )

        obj = object.__new__(linker_module.UcmDirectLinker)
        obj._pending_loads = {"req": [object()]}
        obj.forward_stream = forward_stream
        obj._requires_load_finish = False
        obj._freeze_gc_once = lambda: None
        obj.layer_done_counter = types.SimpleNamespace(update_producer=lambda: 0)
        obj._load_queue = queue.Queue()
        with patch.object(
            linker_module, "device_module", types.SimpleNamespace(Event=event)
        ):
            self.assertEqual(obj.start_layer_wise_loading(), 0)
        self.assertEqual(records, [None, forward_stream])
        self.assertEqual(len(obj._load_queue.get()[2]), 2)

    def test_native_transfer_ready_is_reused_for_load_and_dump(self):
        obj = object.__new__(linker_module.UcmDirectLinker)
        ready_events = [object(), object()]
        obj.forward_stream = object()
        obj._pending_loads = {"req": [object()]}
        obj._requires_load_finish = False
        obj._freeze_gc_once = lambda: None
        obj.layer_done_counter = types.SimpleNamespace(update_producer=lambda: 0)
        obj._load_queue = queue.Queue()
        obj._offload_queue = queue.Queue()
        obj._dump_ranks = (0,)
        obj._tp_rank = 0
        obj._expand = lambda transfers, **kwargs: transfers
        streams = []

        def record_ready(linker):
            streams.append(linker.forward_stream)
            return types.SimpleNamespace(events=ready_events)

        with patch.object(
            linker_module.UcmDirectLinker,
            "record_transfer_ready",
            record_ready,
            create=True,
        ):
            obj.start_layer_wise_loading()
            self.assertTrue(obj.offload([types.SimpleNamespace(keys=("a",))]))
        self.assertIs(obj._load_queue.get()[2], ready_events)
        self.assertIs(obj._offload_queue.get()[1], ready_events)
        self.assertEqual(streams, [obj.forward_stream, obj.forward_stream])

    def test_legacy_transfer_ready_without_forward_stream(self):
        obj = object.__new__(linker_module.UcmDirectLinker)
        obj.forward_stream = None
        recorded = []
        event = types.SimpleNamespace(record=lambda: recorded.append(True))
        with patch.object(
            linker_module, "device_module", types.SimpleNamespace(Event=lambda: event)
        ):
            self.assertEqual(obj._record_transfer_events(), [event])
        self.assertEqual(recorded, [True])
