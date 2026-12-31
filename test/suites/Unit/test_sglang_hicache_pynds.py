# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

import sys
from contextlib import ExitStack
from contextvars import ContextVar
from itertools import pairwise
from types import SimpleNamespace

import pytest
from common.sglang_utils import load_source, metrics_module


class HostPool:
    dtype = "uint8"
    layout = "page_first"
    page_size = 4

    def __init__(self, *regions):
        self.regions = regions
        self.buffers = [
            SimpleNamespace(
                device=SimpleNamespace(type="cpu"),
                is_contiguous=lambda: True,
                data_ptr=lambda base=addr: base,
                nbytes=length * 16,
            )
            for addr, length in regions
        ]
        self.kv_buffer = self.buffers[0] if regions else None

    def get_hybrid_pool_buffer(self):
        return self.buffers

    def get_size_per_token(self):
        return sum(size for _, size in self.regions) // self.page_size

    def get_page_buffer_meta(self, indices):
        span = getattr(self, "storage_page_span", self.page_size)
        assert len(indices) % span == 0
        pointers, sizes = [], []
        for i in indices[::span]:
            for addr, size in self.regions:
                pointers.append(addr + i // span * size)
                sizes.append(size)
        return pointers, sizes


class Store:
    def __init__(self, cfg):
        self.cfg = cfg
        self.pages = {}

    def dump_data(self, keys, shards, ptrs):
        self.pages.update(zip(keys, ptrs))
        return 1

    def load_data(self, keys, shards, ptrs):
        assert [self.pages[key] for key in keys] == ptrs
        return 1

    def lookup(self, keys):
        return [key in self.pages for key in keys]

    def lookup_on_prefix(self, keys):
        return (
            next((i for i, hit in enumerate(self.lookup(keys)) if not hit), len(keys))
            - 1
        )

    def wait(self, task):
        assert task == 1


@pytest.fixture
def init_delays():
    return []


@pytest.fixture
def attach(monkeypatch, init_delays):
    torch = SimpleNamespace(arange=lambda n, dtype: list(range(n)), int64=int)
    pynds = load_source(
        "ucm/integration/sglang/pynds.py", torch=torch, pairwise=pairwise
    )
    stores = []

    def create(name, config, module):
        assert name == "UcmPipelineStore" and module is None
        stores.append(Store(config))
        return stores[-1]

    connector = load_source(
        "ucm/integration/sglang/ucm_connector.py",
        definitions={"UnifiedCacheStoreConfig", "SglangUcmConnector"},
        logger=pynds.logger,
        time=SimpleNamespace(sleep=init_delays.append),
        torch=torch,
        ExitStack=ExitStack,
        ContextVar=ContextVar,
        PyNdsPools=pynds.PyNdsPools,
        UcmConnectorFactoryV1=SimpleNamespace(create_connector=create),
        measure_io=metrics_module.measure_io,
    )
    monkeypatch.setattr(
        connector.SglangUcmConnector, "_pool_is_replicated", lambda self, name: True
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.mem_cache.hicache_storage",
        SimpleNamespace(
            PoolHitPolicy=SimpleNamespace(ALL_PAGES="all", TRAILING_PAGES="tail"),
            PoolTransferResult=lambda pages, counts, candidates: (pages, candidates),
        ),
    )
    store_module = load_source(
        "ucm/integration/sglang/unifiedcache_store.py",
        definitions={"UnifiedCacheStore"},
        HiCacheStorage=type(
            "Storage", (), {"register_mem_pool_host": lambda self, pool: None}
        ),
        HostKVCache=HostPool,
        UnifiedCacheStoreConfig=connector.UnifiedCacheStoreConfig,
        SglangUcmConnector=connector.SglangUcmConnector,
        _record_interface_duration=lambda method: method,
        shutdown_metrics_logger=lambda logger: None,
    )

    def make(model, anchor, routes, tp_rank=0):
        config = SimpleNamespace(
            is_mla_model=True,
            tp_rank=tp_rank,
            tp_size=8,
            model_name=model,
            extra_config={
                "kv_connector_extra_config": {
                    "ucm_connector_name": "UcmPipelineStore",
                    "ucm_connector_config": {
                        "store_pipeline": "ASU",
                        "asu_client_backend": "pynds",
                        "kv_ns_ids": routes,
                        "pynds_config_path": "/etc/nds/nds_config.conf",
                    },
                }
            },
        )
        store = store_module.UnifiedCacheStore(config, anchor)
        store.register_mem_host_pool_v2(anchor, "kv")
        return store, stores

    return make


def transfer(name, keys, start=0, span=4, policy="all"):
    return SimpleNamespace(
        name=name,
        keys=keys,
        host_indices=list(range(start, start + span * len(keys))),
        hit_policy=policy,
    )


def test_deepseek_v41_logical_anchor_and_sparse_swa(attach, caplog):
    caplog.set_level("INFO")
    store, stores = attach(
        "DeepSeek-V4.1-Flash", HostPool(), {"swa": 1, "deepseek_v4_c4": 2}
    )
    store.register_mem_host_pool_v2(HostPool((65536, 2048)), "swa")
    store.register_mem_host_pool_v2(HostPool((4096, 1024)), "deepseek_v4_c4")
    assert not stores
    store.on_host_pools_registered()
    store.on_host_pools_registered()
    assert len(stores) == 2
    for s in stores:
        assert s.cfg["host_kv_buffer_addrs"] == [4096, 65536]
        assert s.cfg["host_kv_buffer_sizes"] == [16384, 32768]
        assert s.cfg["pynds_nsids"] == [1, 2]
        assert s.cfg["pynds_page_sizes"] == [2048, 1024]
        assert "storage_backends" not in s.cfg
    assert store.store is None
    keys = ["a", "b", "c"]
    assert store.batch_set_v1(keys, None) == [True] * 3
    compressed = transfer("deepseek_v4_c4", keys)
    swa = transfer("swa", ["a", "c"])
    writes = store.batch_set_v2([compressed, swa])
    assert writes == {"deepseek_v4_c4": [True] * 3, "swa": [True] * 2}
    assert store.batch_get_v2([compressed, swa]) == writes
    assert set(stores[0].pages).isdisjoint(stores[1].pages)
    tail = transfer("swa", ["window"], policy="tail")
    assert store.batch_exists_v2(keys, [compressed, tail]) == (3, [1, 3])
    assert "kv=logical deepseek_v4_c4:prefix=3/3" in caplog.text
    assert "swa:bitmap=2/3,window=1,last_valid_end=3" in caplog.text
    assert "local_restorable_pages=3" in caplog.text
    with pytest.raises(ValueError, match="after initMulti"):
        store.register_mem_host_pool_v2(HostPool((131072, 128)), "draft")


@pytest.mark.parametrize("rank", range(8))
def test_pynds_staggers_once_per_rank(attach, init_delays, rank):
    store, stores = attach(
        "GLM-5.3", HostPool((4096, 1024)), {"kv": 1, "indexer": 2}, tp_rank=rank
    )
    store.register_mem_host_pool_v2(HostPool((65536, 2048)), "indexer")
    store.on_host_pools_registered()
    store.on_host_pools_registered()
    assert len(stores) == 2
    assert init_delays == ([rank * 1.5] if rank else [])


def test_glm53_kv_and_indexer(attach, caplog):
    caplog.set_level("INFO")
    store, stores = attach("GLM-5.3", HostPool((4096, 4096)), {"kv": 1, "indexer": 2})
    indexer = HostPool((131072, 1500))
    indexer.storage_page_span = 8
    store.register_mem_host_pool_v2(indexer, "indexer")
    store.on_host_pools_registered()
    assert store.store is stores[0]
    assert stores[0].cfg["kv_ns_ids"] == "1"
    assert stores[1].cfg["kv_ns_ids"] == "2"
    assert stores[1].cfg["block_size"] == 1500
    keys = ["a", "b"]
    assert store.batch_set_v1(keys, list(range(8))) == [True, True]
    assert store.batch_get_v1(keys, list(range(8))) == [True, True]
    side = transfer("indexer", ["a"], start=8, span=8)
    assert store.batch_set_v2([side]) == {"indexer": [True]}
    # The storage backend must not change UCM's primary or side-pool keys.
    encode = store.connector._encode_key
    assert encode("a_GLM-5.3") in stores[0].pages
    assert encode("a_GLM-5.3__pool_indexer__component_0") in stores[1].pages
    assert list(stores[1].pages.values()) == [[131072 + 1500]]
    info = SimpleNamespace(extra_info={"request_id": "glm-test"})
    assert store.batch_exists_v2(keys, [side], info) == (1, [1])
    assert "request_id=glm-test tp_rank=0 pages=2" in caplog.text
    assert "kv:prefix=2/2 indexer:prefix=1/2 local_restorable_pages=1" in caplog.text
    assert store.batch_get_v2([side]) == {"indexer": [True]}
    stores[0].pages.clear()
    assert store.batch_exists_v2(keys, [side]) == (0, [])
    assert "kv:prefix=0/2 indexer=skipped local_restorable_pages=0" in caplog.text


def test_split_anchor_needs_all_components(attach, caplog):
    caplog.set_level("INFO")
    pool = HostPool((4096, 1024), (65536, 256))
    pool.layout = "page_first_kv_split"
    store, stores = attach("GLM-5.3", pool, {"kv.0": 1, "kv.1": 2})
    store.on_host_pools_registered()
    assert store.batch_set_v1(["a"], list(range(4))) == [True]
    assert list(stores[0].pages.values()) == [[4096]]
    assert list(stores[1].pages.values()) == [[65536]]
    assert store.batch_exists(["a"]) == 1
    assert "kv:prefix=1/1 local_restorable_pages=1" in caplog.text
    stores[1].pages.clear()
    assert store.batch_exists(["a"]) == 0


@pytest.mark.parametrize(
    "addr, routes, message",
    [
        (4097, {"kv": 1}, "aligned"),
        (4096, {}, "kv_ns_ids"),
        (4096, {"kv": 0}, "kv_ns_ids"),
        (4096, {"kv": 4294967296}, "kv_ns_ids"),
    ],
)
def test_reject_before_native_init(attach, addr, routes, message):
    store, stores = attach("GLM-5.3", HostPool((addr, 2048)), routes)
    with pytest.raises(ValueError, match=message):
        store.on_host_pools_registered()
    assert not stores
