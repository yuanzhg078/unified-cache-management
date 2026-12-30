# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Collect the complete HiCache host allocation before the first NDS init."""

import logging
from itertools import pairwise

import torch

logger = logging.getLogger(__name__)

# The SDK rereads these regions on reconnect and has no public unregister.
# Keep their owners alive even if SGLang detaches the storage backend.
_registered_buffers = {}


class PyNdsPools:
    def __init__(self, config):
        self.config = config
        self.finalized = False

    @staticmethod
    def page_span(pool):
        return int(
            getattr(pool, "storage_page_span", None)
            or getattr(pool, "logical_page_size", None)
            or pool.page_size
        )

    @staticmethod
    def _collect_buffers(pool, regions):
        getter = getattr(pool, "get_hybrid_pool_buffer", None)
        buffers = getter() if getter else [pool.kv_buffer]
        for tensor in buffers:
            if tensor is None or not tensor.nbytes:
                continue
            addr = tensor.data_ptr()
            if tensor.device.type != "cpu" or not tensor.is_contiguous():
                raise ValueError("PyNDS requires contiguous CPU host buffers")
            if not addr or addr % 4096:
                raise ValueError("PyNDS MR base must be 4096-byte aligned")
            regions[(addr, tensor.nbytes)] = tensor

    def prepare(self, pools):
        """Build one fixed-size store per physical component, sharing all MRs."""
        routes = self.config.get("kv_ns_ids")
        if not isinstance(routes, dict) or not pools:
            raise ValueError("PyNDS requires physical pools and a kv_ns_ids mapping")
        regions = {}
        plans = {}
        sizes = {}
        for name, pool in pools.items():
            self._collect_buffers(pool, regions)
            label = str(getattr(name, "value", name))
            span = self.page_span(pool)
            ptrs, lengths = pool.get_page_buffer_meta(
                torch.arange(span, dtype=torch.int64)
            )
            if not ptrs or len(ptrs) != len(lengths):
                raise ValueError(f"Invalid PyNDS page metadata for {label}")
            if label != "kv" and len(ptrs) != 1:
                raise ValueError(
                    f"PyNDS expects one contiguous page per side pool: {label}"
                )
            plans[name] = []
            for index, (ptr, length) in enumerate(zip(ptrs, lengths)):
                size = int(length)
                if size <= 0 or not any(
                    base <= ptr and ptr + size <= base + n for base, n in regions
                ):
                    raise ValueError(f"Invalid PyNDS page range for {label}[{index}]")
                route = label if len(ptrs) == 1 else f"{label}.{index}"
                nsid = str(routes.get(route, ""))
                if (
                    not nsid.isascii()
                    or not nsid.isdecimal()
                    or not 0 < int(nsid) < 2**32
                ):
                    raise ValueError(
                        f"Missing or invalid kv_ns_ids[{route!r}] ({size} bytes)"
                    )
                nsid = str(int(nsid))
                if sizes.setdefault(nsid, size) != size:
                    raise ValueError(f"PyNDS nsid {nsid} has multiple page sizes")
                if any(c["kv_ns_ids"] == nsid for c in plans[name]):
                    raise ValueError("Split KV components require distinct PyNDS nsids")
                logger.info("PyNDS pool=%s nsid=%s page_bytes=%d", route, nsid, size)
                plans[name].append(
                    dict(
                        self.config,
                        kv_ns_ids=nsid,
                        tensor_size=size,
                        shard_size=size,
                        block_size=size,
                    )
                )

        ranges = sorted(regions)
        for (base, size), (next_base, _) in pairwise(ranges):
            if base + size > next_base:
                raise ValueError("Overlapping PyNDS host allocations")
        if _registered_buffers and _registered_buffers.keys() != regions.keys():
            raise ValueError("PyNDS host memory changed, restart the worker")
        for configs in plans.values():
            for cfg in configs:
                cfg.pop("storage_backends", None)
                cfg.update(
                    host_kv_buffer_addrs=[addr for addr, _ in ranges],
                    host_kv_buffer_sizes=[size for _, size in ranges],
                    pynds_nsids=[int(nsid) for nsid in sizes],
                    pynds_page_sizes=list(sizes.values()),
                )
        _registered_buffers.update(regions)
        return plans
