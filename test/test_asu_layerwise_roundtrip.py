# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from common.sglang_utils import adapter_module, pipeline_module

from examples import asu_layerwise_roundtrip as bench


def test_group_uses_latest_gpu_per_layer_on_shared_timeline():
    rounds = {
        6: dict(bench.summarize([2, 6, 7]), start_ns=0, first_submit_ns=100_000),
        2: dict(
            bench.summarize([3, 4, 8]), start_ns=1_000_000, first_submit_ns=1_300_000
        ),
    }
    group = bench.all_ready_round(rounds)
    assert group["start_skew_ms"] == 1.0
    assert group["submit_skew_ms"] == 1.2
    assert group["ready_ms"] == [4, 6, 9]
    assert group["delta_ms"] == [None, 2, 3]
    assert group["last_gpu"] == [2, 6, 2]
    assert group["min_compute_ms"] == 2.5


def test_gpu_list_preserves_writer_and_rejects_duplicates():
    assert bench.gpu_list("4,0,1") == [4, 0, 1]
    with pytest.raises(argparse.ArgumentTypeError):
        bench.gpu_list("4,0,4")
    with pytest.raises(argparse.ArgumentTypeError):
        bench.gpu_list("-1,0")


def test_collect_identifies_worker_exiting_before_barrier():
    parent, child = bench.mp.Pipe()
    child.close()
    with parent, pytest.raises(RuntimeError, match="GPU 5 worker exited early"):
        bench.collect({5: parent}, timeout=5)


def test_multi_gpu_cli_json(tmp_path, monkeypatch):
    output = tmp_path / "out" / "result.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "asu_layerwise_roundtrip.py",
            "--model",
            "v41",
            "--gpus",
            "4,2",
            "--repeat",
            "1",
            "--json",
            str(output),
        ],
    )
    monkeypatch.delenv("UCM_CONFIG_FILE", raising=False)

    def launch(args, config, groups, page_size, token):
        return {
            gpu: [dict(bench.summarize(list(range(40))), start_ns=0, first_submit_ns=0)]
            for gpu in args.gpus
        }

    monkeypatch.setattr(bench, "launch_workers", launch)
    bench.main()
    data = json.loads(output.read_text())
    assert data["writer"] == 4
    assert data["gpus"] == [4, 2]
    assert data["devices"]["4"]["runs"][0]["delta_ms"][1] == 1
    assert data["all_ready"]["summary"]["worst_min_compute_ms"] == 1


def test_threshold_uses_critical_prefix_not_average_or_largest_gap():
    # L0 stalls 5 ms. A 3 ms gap after L1 needs only 2 ms/layer because
    # L1 had 1 ms of slack. The last layer does not determine the threshold.
    result = bench.summarize([5, 6, 9, 9.5])
    assert result["delta_ms"] == [None, 1, 3, 0.5]
    assert result["min_compute_ms"] == 2
    assert result["critical_layer"] == 2


def test_medians_use_each_round_own_gaps_and_limits():
    runs = [bench.summarize(times) for times in ([1, 5, 5], [4, 5, 9], [7, 7, 8])]
    summary = bench.aggregate(runs)
    assert summary["ready_ms"] == [4, 5, 8]
    assert summary["delta_ms"] == [None, 1, 1]
    assert summary["median_min_compute_ms"] == 2.5
    assert summary["worst_min_compute_ms"] == 4


def test_load_overlaps_and_drains_after_failure():
    pending = []

    def submit(prepared, layer):
        if layer == 2:
            raise RuntimeError("failed GET")
        return [layer]

    adapter = SimpleNamespace(
        prepare_load=lambda _: {0: [], 1: [], 2: []},
        submit_prepared_load_layer=submit,
        check=lambda _: False,
        wait=pending.extend,
    )
    with pytest.raises(RuntimeError, match="failed GET"):
        bench.measure_get(adapter, [])
    assert pending == [0, 1]


def test_ordered_ready_includes_preparation_and_all_stores():
    events = []
    adapter = SimpleNamespace(
        prepare_load=lambda _: {0: ["swa", "c2"], 1: ["swa"]},
        submit_prepared_load_layer=lambda prepared, layer: prepared[layer],
        check=lambda t: t != "c2",
        wait=events.append,
    )
    clock = iter([0, 1000000, 3000000, 4500000])
    result = bench.measure_get(adapter, [], clock=lambda: next(clock))
    assert result["prepare_ms"] == 1
    assert result["ready_ms"] == [3, 4.5]
    assert result["delta_ms"] == [None, 1.5]
    assert events == [["swa", "c2"], ["swa"]]


def test_custom_config_does_not_silently_remap_namespaces(tmp_path):
    path = tmp_path / "config.yaml"
    doc = yaml.safe_load(bench.DEFAULT_CONFIG.read_bytes())
    config = doc["ucm_connectors"][0]["ucm_connector_config"]
    config["kv_ns_ids"] = {"dsa": "300"}
    path.write_text(yaml.safe_dump(doc))
    _, groups = bench.layout("glm53", 3, False)
    with pytest.raises(ValueError, match="mamba"):
        bench.read_config(path, "glm53", groups)


class MemoryPipeline:
    """Native pipeline stand-in. Copy each registered fragment on Wait."""

    def __init__(self, config, buffers):
        self.sizes = config["tensor_size_list"]
        self.regions = {base: buffers[base] for base in config["gpu_kv_buffer_addrs"]}
        self.blocks = {}
        self.inflight = {}
        self.index = 0

    def Dump(self, ids, shards, addresses, prerequisite):
        self.index += 1
        self.inflight[self.index] = (True, ids, shards, addresses)
        return self.index

    def Load(self, ids, shards, addresses, prerequisite, distribute):
        task = self.Dump(ids, shards, addresses, prerequisite)
        self.inflight[task] = (False, ids, shards, addresses)
        return task

    def Check(self, task):
        assert task in self.inflight
        return False

    def Wait(self, task):
        dump, ids, shards, addresses = self.inflight.pop(task)
        assert addresses.shape == (len(shards), len(self.sizes))
        for row, shard in enumerate(shards):
            for i, size in enumerate(self.sizes):
                addr = int(addresses[row, i])
                base = max(b for b in self.regions if b <= addr)
                view = self.regions[base][addr - base : addr - base + size]
                assert len(view) == size
                key = (ids.reshape(-1, 16)[row].tobytes(), int(shard), i)
                if dump:
                    assert key not in self.blocks
                    self.blocks[key] = view.copy()
                else:
                    view[:] = self.blocks[key]


@pytest.mark.parametrize("draft", [False, True])
@pytest.mark.parametrize(
    "model,layer_count", [("glm52", 78), ("glm53", 45), ("v41", 40)]
)
def test_roundtrip_through_adapter(tmp_path, monkeypatch, model, layer_count, draft):
    buffers = {}
    stores = {}

    def allocate(size):
        array = np.random.default_rng(len(buffers)).integers(
            1, 256, size, dtype=np.uint8
        )
        buffers[array.ctypes.data] = array
        return array.ctypes.data

    def create(name, config, module):
        assert config["tensor_layout"] == "sglang_l1"
        store = object.__new__(pipeline_module.UcmPipelineStore)
        suffix = config["unique_id"].split("_")[-1]
        stores[suffix] = store.store_ = MemoryPipeline(config, buffers)
        return store

    monkeypatch.setitem(sys.modules, "ucm.store.pipeline.connector", pipeline_module)
    monkeypatch.setattr(
        adapter_module,
        "UcmConnectorFactoryV1",
        SimpleNamespace(create_connector=create),
        raising=False,
    )
    page_size, groups = bench.layout(model, 2, draft)
    config = bench.read_config(bench.DEFAULT_CONFIG, model, groups)
    config["storage_backends"] = [str(tmp_path)]
    adapter = adapter_module.UcmDirectStoreAdapter(
        connector_name="UcmPipelineStore",
        module_path=None,
        store_config=config,
        identity={"model": model},
    )
    meta, transfers = bench.build_transfers(
        adapter_module, groups, page_size, ("K0", "K1"), allocate
    )
    adapter.register_device_pools(meta)
    assert set(stores) == {g.suffix for g in groups}
    if model == "glm52":
        assert page_size == 64 and stores["dsa"].sizes == [8448, 73728]
    elif model == "glm53":
        assert page_size == 256 and stores["dsa"].sizes == [8448, 262144]
        assert stores["mamba"].sizes == [524288, 18432]
        assert transfers[-1].page_keys == ("K1",)
        assert len(transfers[-1].layers) == 34
    else:
        assert stores["c1"].sizes == [149760, 17408]
        assert stores["c2"].sizes == [74880, 8704]
        assert transfers[-1].layers == (2, 8, 14)
        assert transfers[0].page_keys == ("K1",)
    if draft:
        packed = next(
            t
            for t in transfers
            if len(t.tensor_size_list) > 1
            and t.tensor_size_list[0] == t.tensor_size_list[1]
        )
        assert packed.layers == {"glm52": (0,), "glm53": (43,), "v41": (0, 1, 2)}[model]
    bench.write_source(adapter, transfers)
    expected = {k: v.copy() for k, v in buffers.items()}
    for data in buffers.values():
        data.fill(0)
    result = bench.measure_get(adapter, transfers)
    assert len(result["ready_ms"]) == layer_count
    assert all(np.array_equal(buffers[k], v) for k, v in expected.items())
    assert all(not store.inflight for store in stores.values())
    adapter.close()


def _cpu_worker(channel, args, config, groups, page_size, token):
    """Exercise the real worker and adapter with CPU buffers and shared test files."""
    buffers = {}
    root = Path(config["storage_backends"][0])

    class Tensor(np.ndarray):
        def to(self, device):
            assert device == args.device
            return self

        def data_ptr(self):
            buffers[self.ctypes.data] = self
            return self.ctypes.data

        def clone(self):
            return self.copy()

        def zero_(self):
            self.fill(0)

    class Blocks:
        def path(self, key):
            block, shard, index = key
            return root / f"{block.hex()}-{shard}-{index}.bin"

        def __contains__(self, key):
            return self.path(key).exists()

        def __setitem__(self, key, value):
            assert args.device == args.gpus[0]
            with self.path(key).open("xb") as stream:
                stream.write(value.tobytes())

        def __getitem__(self, key):
            return np.fromfile(self.path(key), dtype=np.uint8)

    def create(name, settings, module):
        assert settings["device_id"] == args.device
        store = object.__new__(pipeline_module.UcmPipelineStore)
        store.store_ = MemoryPipeline(settings, buffers)
        store.store_.blocks = Blocks()
        return store

    # Only the spawned child sees these module replacements.
    sys.modules["torch"] = SimpleNamespace(
        cuda=SimpleNamespace(set_device=lambda _: None, synchronize=lambda _: None),
        device=lambda _, device: device,
        from_numpy=lambda array: array.view(Tensor),
        equal=np.array_equal,
    )
    sys.modules["ucm.integration.sglang"] = SimpleNamespace(
        ucm_direct_store_adapter=adapter_module
    )
    sys.modules["ucm.store.pipeline.connector"] = pipeline_module
    adapter_module.UcmConnectorFactoryV1 = SimpleNamespace(create_connector=create)
    bench.worker(channel, args, config, groups, page_size, token)


def test_shared_writer_and_repeated_readers(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    args = argparse.Namespace(
        gpus=[3, 0, 1, 2, 4, 5, 6, 7],
        model="v41",
        pages=2,
        warmup=1,
        repeat=2,
        timeout=60,
    )
    groups = [bench.Group("swa1", (0, 1, 2), {"swa": (512,)}, 2)]
    config = {
        "store_pipeline": "ASU",
        "kv_ns_ids": {"swa1": "100"},
        "storage_backends": [str(tmp_path)],
    }
    results = bench.launch_workers(
        args, config, groups, 256, "abcd", target=_cpu_worker
    )
    assert list(results) == args.gpus
    assert len(list(tmp_path.glob("*.bin"))) == 6
    assert all(len(runs) == args.repeat for runs in results.values())
    data = json.loads(json.dumps(bench.multi_report(results, groups)))
    assert list(data["devices"]) == [str(gpu) for gpu in args.gpus]
    assert len(data["all_ready"]["runs"]) == 2
    for gpu in args.gpus:
        summary = data["devices"][str(gpu)]["summary"]
        assert len(summary["delta_ms"]) == 3
        assert summary["worst_min_compute_ms"] >= summary["median_min_compute_ms"] >= 0
