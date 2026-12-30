# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""ASU PUT/GET benchmark. No model weights or inference server.

    python examples/asu_layerwise_roundtrip.py --model glm52 --pages 64
    python examples/asu_layerwise_roundtrip.py --model glm53 --draft --pages 16
    python examples/asu_layerwise_roundtrip.py --model v41 --draft --repeat 5 --json get.json
    python examples/asu_layerwise_roundtrip.py --model glm52 --gpus 0,1,2,3,4,5,6,7

Use a test namespace: PUT writes fresh keys. The bundled YAML uses fake transport.
For hardware, pass --config with the matching ASU namespaces and transport.
Each GET starts before adapter preparation. ready_ms is the host-observed time
when all stores up to that layer have been reaped, not a device DMA timestamp.
Given ready times R, the minimum constant layer compute time after L0 is
max((R[i] - R[0]) / i for i > 0). This excludes the initial L0 stall and
assumes no compute/IO contention. Layer numbers start at zero.
"""

import argparse
import itertools
import json
import multiprocessing as mp
import os
import time
import uuid
from collections import deque
from dataclasses import dataclass
from multiprocessing.connection import wait
from pathlib import Path
from statistics import median

import numpy as np
import yaml

DEFAULT_CONFIG = Path(__file__).with_name("ucm_asu_sglang.yaml")
# Namespace suffixes and IDs from the example YAML. Only the bundled fake
# transport can automatically switch between its three commented profiles.
NAMESPACES = {
    "glm52": {"dsa": "100", "dsamtp": "101"},
    "glm53": {"dsa": "100", "dsamtp": "101", "mamba": "102"},
    "v41": {"swa1": "100", "swa2": "101", "c1": "102", "c2": "103"},
}


@dataclass(frozen=True)
class Group:
    suffix: str
    layers: tuple[int, ...]
    # PoolName order, then component order within a pool. Raw lengths only:
    # ASU aligns remote offsets to 512 B, not the local fragment lengths.
    pools: dict[str, tuple[int, ...]]
    pages: int

    @property
    def sizes(self):
        return tuple(size for name in sorted(self.pools) for size in self.pools[name])

    @property
    def name(self):
        base = min(self.pools, key=len)
        return f"{base}_{sum(self.sizes)}x{len(self.layers)}"


def layout(model, pages, draft):
    """CUDA/DCP1 per-rank layouts from docs/source/_static/sglang_cache_layers.html."""
    if pages < 1:
        raise ValueError("pages must be positive")
    if model in ("glm52", "glm53"):
        hybrid = model == "glm53"
        page_size = 256 if hybrid else 64
        layers = tuple(range(3, 45, 4)) if hybrid else tuple(range(78))
        # Packed NextN shares L0 on 5.2 and the last DSA layer on 5.3.
        # The latter follows docs/source/developer-guide/sglang_ucm_glm53_flash_linker.md.
        packed = 43 if hybrid else 0
        index = 64 * (128 + 4)
        kv = page_size * (512 if hybrid else 576) * 2
        groups = [
            Group(
                "dsa",
                tuple(i for i in layers if not draft or i != packed),
                {"indexer": (index,), "kv": (kv,)},
                pages,
            )
        ]
        if draft:
            groups.append(
                Group(
                    "dsamtp",
                    (packed,),
                    {"indexer": (index, index), "kv": (kv, kv)},
                    pages,
                )
            )
        if hybrid:
            # One endpoint snapshot, TP8: 8 local heads and 3 conv history slots.
            kda = tuple(i for i in range(45) if i not in layers)
            groups.append(
                Group("mamba", kda, {"mamba": (8 * 128 * 128 * 4, 3 * 3 * 1024 * 2)}, 1)
            )
        return page_size, groups

    if model != "v41":
        raise ValueError(f"Unknown model: {model}")

    # Paged SWA restores only the final page (128 token window). C1/C2
    # consume the full prefix. KV rows round up to 576 bytes per page.
    def kv_bytes(slots):
        return (slots * (448 + 64 * 2 + 8) + 575) // 576 * 576

    swa = kv_bytes(256)
    groups = [Group("swa1", tuple(range(3 if draft else 0, 40)), {"swa": (swa,)}, 1)]
    if draft:
        groups.append(Group("swa2", (0, 1, 2), {"swa": (swa, swa)}, 1))
    for suffix, layers, slots in (("c1", (20,), 256), ("c2", (2, 8, 14), 128)):
        name = f"deepseek_v4_{suffix}"
        groups.append(
            Group(
                suffix,
                layers,
                {name: (kv_bytes(slots),), name + "_indexer": (slots * 68,)},
                pages,
            )
        )
    return 256, groups


def read_config(path, model, groups):
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    (connector,) = doc["ucm_connectors"]
    config = connector["ucm_connector_config"]
    if (
        connector["ucm_connector_name"] != "UcmPipelineStore"
        or connector.get("ucm_connector_module_path")
        or config.get("store_pipeline") != "ASU"
    ):
        raise ValueError("Expected one UcmPipelineStore with store_pipeline: ASU")
    if config.get("asu_trans_provider_backend") == "fake" and config.get(
        "asu_fake_backend_complete_immediately", False
    ):
        raise ValueError(
            "Set asu_fake_backend_complete_immediately: false for GET verification"
        )
    if (
        path.resolve() == DEFAULT_CONFIG.resolve()
        and config.get("asu_trans_provider_backend") == "fake"
        and config.get("kv_ns_ids") in NAMESPACES.values()
    ):
        config["kv_ns_ids"] = NAMESPACES[model].copy()
    ids = config.get("kv_ns_ids")
    if isinstance(ids, dict):
        for group in groups:
            if not isinstance(ids.get(group.suffix), str) or not ids[group.suffix]:
                raise ValueError(
                    f"Missing string kv_ns_ids.{group.suffix} for {model} in {path}"
                )
    elif not isinstance(ids, str) or not ids:
        raise ValueError("Expected kv_ns_ids mapping or namespace string")
    return config


def build_transfers(api, groups, page_size, keys, allocate):
    """Build the same (logical layer, page, fragment) pointer matrices as the linker."""
    metadata, transfers = [], []
    for group in groups:
        source = next((p for p in ("mamba", "swa") if p in group.pools), "kv")
        shape = (len(group.layers), group.pages)
        slots = np.arange(shape[0] * shape[1], dtype=np.uint64).reshape(shape)
        pointers = []
        for pool in sorted(group.pools):
            sizes = group.pools[pool]
            regions = []
            for size in sizes:
                length = slots.size * size
                base = allocate(length)
                regions.append((base, length))
                pointers.append(np.uint64(base) + slots * size)
            schema = tuple((size, 0) for size in sizes)
            metadata.append(
                api.UcmPoolMetadata(
                    name=f"{group.name}.{pool}",
                    pool_name=pool,
                    source_pool=source,
                    store_group=group.name,
                    page_size=page_size,
                    layer_schemas=tuple((i, schema) for i in group.layers),
                    device_buffers=tuple(regions),
                    capacity_pages=group.pages,
                )
            )
        sizes = group.sizes
        transfers.append(
            api.UcmLayerTransfer(
                store_group=group.name,
                source_pool=source,
                pools=tuple(sorted(group.pools)),
                layers=group.layers,
                shard_size=sum(sizes),
                tensor_size_list=sizes,
                page_keys=keys[-group.pages :],
                addresses=np.stack(pointers, axis=-1),
                fragments=tuple((size, 0) for size in sizes) * len(group.layers),
            )
        )
    return metadata, transfers


def write_source(adapter, transfers):
    prepared = adapter.prepare_offload(transfers)
    for layer in sorted(prepared):
        tasks, error = adapter.submit_prepared_offload_layer(prepared, layer)
        # Even a partial submission can have outstanding DMA to drain.
        adapter.wait(tasks)
        if error is not None:
            raise error
        if not tasks:
            raise RuntimeError(f"No PUT task for layer {layer}")


def measure_get(adapter, transfers, clock=time.perf_counter_ns):
    """Observe ordered completion like UcmDirectLinker._load_worker, without inference."""
    pending = deque()
    ready = []
    start = clock()
    prepared = adapter.prepare_load(transfers)
    if sorted(prepared) != list(range(len(prepared))) or len(prepared) < 2:
        raise ValueError("Expected contiguous logical layers starting at 0")
    first_submit = clock()

    def reap():
        adapter.wait(pending.popleft())
        ready.append((clock() - start) / 1e6)

    try:
        for layer in range(len(prepared)):
            tasks = adapter.submit_prepared_load_layer(prepared, layer)
            if not tasks:
                raise RuntimeError(f"No GET task for layer {layer}")
            pending.append(tasks)
            # Do not block submission on an unfinished layer. Multiple stores
            # (e.g. SWA and C2 at L2) must all be ready before publishing it.
            while pending and all(adapter.check(t) for t in pending[0]):
                reap()
        while pending:
            reap()
    finally:
        if pending:
            adapter.wait([task for tasks in pending for task in tasks])
    return {
        **summarize(ready, (first_submit - start) / 1e6),
        "start_ns": start,
        "first_submit_ns": first_submit,
    }


def summarize(ready, prepare_ms=0.0):
    # At constant compute time C, layer i must be ready by ready[0] + i*C.
    # Take the tightest prefix constraint, not max(delta) or mean(delta).
    critical = max(range(1, len(ready)), key=lambda i: (ready[i] - ready[0]) / i)
    return {
        "prepare_ms": prepare_ms,
        "ready_ms": ready,
        "delta_ms": [None] + [b - a for a, b in itertools.pairwise(ready)],
        "min_compute_ms": (ready[critical] - ready[0]) / critical,
        "critical_layer": critical,
    }


def aggregate(runs):
    # Aggregate per-run deltas and thresholds, never difference two medians.
    limits = [r["min_compute_ms"] for r in runs]
    return {
        "ready_ms": [median(values) for values in zip(*(r["ready_ms"] for r in runs))],
        "delta_ms": [None]
        + [median(values) for values in zip(*(r["delta_ms"][1:] for r in runs))],
        "median_min_compute_ms": median(limits),
        "worst_min_compute_ms": max(limits),
    }


def report(summary, groups):
    print("GET medians       stores       ready_ms      delta_ms")
    for i, ready in enumerate(summary["ready_ms"]):
        names = "+".join(g.suffix for g in groups if i in g.layers)
        delta = f"{summary['delta_ms'][i]:.4f}" if i else "-"
        print(f"layer={i:2d}          {names:<11} {ready:10.4f}    {delta:>10}")
    print(f"First layer median: {summary['ready_ms'][0]:.4f} ms")
    print(f"Total GET median: {summary['ready_ms'][-1]:.4f} ms")
    print(
        f"Min compute to hide GET after L0 (ms/layer): "
        f"median={summary['median_min_compute_ms']:.4f} "
        f"worst={summary['worst_min_compute_ms']:.4f}"
    )


def wait_for_start(channel):
    """Start each GET at the same host monotonic deadline, including warmups."""
    channel.send("ready")
    deadline = channel.recv()
    # Sleep until the final millisecond, then avoid scheduler wakeup jitter.
    delay = (deadline - time.perf_counter_ns()) / 1e9
    if delay > 0.001:
        time.sleep(delay - 0.001)
    while time.perf_counter_ns() < deadline:
        pass


def run(args, config, groups, page_size, token, channel=None):
    import torch

    torch.cuda.set_device(args.device)
    from ucm.integration.sglang import ucm_direct_store_adapter as api

    device = torch.device("cuda", args.device)
    buffers = []
    # Same bytes on every GPU, independent of CUDA RNG and SM count.
    rng = np.random.default_rng(int(token, 16))

    def allocate(length):
        data = torch.from_numpy(rng.integers(1, 256, length, dtype=np.uint8)).to(device)
        buffers.append((data, data.clone()))
        return data.data_ptr()

    keys = tuple(f"{token}-{i}" for i in range(args.pages))
    metadata, transfers = build_transfers(api, groups, page_size, keys, allocate)
    adapter = api.UcmDirectStoreAdapter(
        connector_name="UcmPipelineStore",
        module_path=None,
        store_config=config,
        identity={"model": f"asu-roundtrip-{args.model}", "device_id": args.device},
    )
    runs = []
    try:
        torch.cuda.synchronize(device)
        adapter.register_device_pools(metadata)
        if channel is None or args.device == args.gpus[0]:
            write_source(adapter, transfers)
            print(f"GPU {args.device}: PUT complete.", flush=True)
        for i in range(-args.warmup, args.repeat):
            for data, _ in buffers:
                data.zero_()
            torch.cuda.synchronize(device)
            if channel is not None:
                wait_for_start(channel)
            result = measure_get(adapter, transfers)
            for j, (data, original) in enumerate(buffers):
                if not torch.equal(data, original):
                    raise RuntimeError(
                        f"GET byte mismatch: GPU={args.device} iteration={i} buffer={j}"
                    )
            if i >= 0:
                runs.append(result)
                if channel is None:
                    print(
                        f"GET {i + 1}: min_compute_ms={result['min_compute_ms']:.4f} "
                        f"critical_layer={result['critical_layer']} verify=PASS",
                        flush=True,
                    )
    finally:
        adapter.close()
    return runs


def gpu_list(value):
    devices = [int(part) for part in value.split(",")]
    if min(devices) < 0 or len(set(devices)) != len(devices):
        raise argparse.ArgumentTypeError("Expected distinct nonnegative GPU indices")
    return devices


def worker(channel, args, config, groups, page_size, token):
    with channel:
        channel.send(run(args, config, groups, page_size, token, channel))


def collect(channels, timeout):
    """Read one message per device, noticing any crashed worker immediately."""
    deadline = time.monotonic() + timeout
    pending = {conn: gpu for gpu, conn in channels.items()}
    results = {}
    while pending:
        available = wait(list(pending), timeout=max(0, deadline - time.monotonic()))
        if not available:
            raise TimeoutError(f"Timed out waiting for GPUs {list(pending.values())}")
        for conn in available:
            gpu = pending.pop(conn)
            try:
                results[gpu] = conn.recv()
            except EOFError as exc:
                raise RuntimeError(f"GPU {gpu} worker exited early") from exc
    return results


def launch_workers(args, config, groups, page_size, token, target=worker):
    # CUDA contexts and ASU registrations must belong to the child processes.
    ctx = mp.get_context("spawn")
    workers, channels = {}, {}
    try:
        for gpu in args.gpus:
            parent, child = ctx.Pipe()
            options = argparse.Namespace(**{**vars(args), "device": gpu})
            process = ctx.Process(
                name=f"asu-gpu-{gpu}",
                target=target,
                args=(child, options, config, groups, page_size, token),
            )
            channels[gpu] = parent
            process.start()
            child.close()
            workers[gpu] = process
        for i in range(-args.warmup, args.repeat):
            # The first barrier covers writer PUT/Wait. Each subsequent one
            # covers validation and destination clearing from the previous GET.
            messages = collect(channels, args.timeout)
            if any(value != "ready" for value in messages.values()):
                raise RuntimeError("Unexpected GPU worker response")
            deadline = time.perf_counter_ns() + 50_000_000
            for channel in channels.values():
                channel.send(deadline)
            label = f"warmup {i + args.warmup + 1}" if i < 0 else f"GET {i + 1}"
            print(f"{label}: {len(channels)} GPUs ready", flush=True)
        runs = collect(channels, args.timeout)
        for gpu, process in workers.items():
            process.join(timeout=args.timeout)
            if process.exitcode != 0:
                raise RuntimeError(
                    f"GPU {gpu} did not exit cleanly: {process.exitcode}"
                )
        return {gpu: runs[gpu] for gpu in args.gpus}
    finally:
        for channel in channels.values():
            channel.close()
        for process in workers.values():
            if process.is_alive():
                process.terminate()
        for process in workers.values():
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join()


def all_ready_round(results):
    """Project one aligned round onto a consumer waiting for all GPUs per layer."""
    start = min(r["start_ns"] for r in results.values())
    submits = [r["first_submit_ns"] for r in results.values()]
    elapsed = {
        gpu: [(r["start_ns"] - start) / 1e6 + t for t in r["ready_ms"]]
        for gpu, r in results.items()
    }
    ready = [max(times) for times in zip(*elapsed.values(), strict=True)]
    return {
        **summarize(ready, prepare_ms=None),
        "start_skew_ms": (max(r["start_ns"] for r in results.values()) - start) / 1e6,
        "submit_skew_ms": (max(submits) - min(submits)) / 1e6,
        "last_gpu": [
            max(elapsed, key=lambda gpu: elapsed[gpu][i]) for i in range(len(ready))
        ],
    }


def multi_report(by_gpu, groups):
    devices = {}
    for gpu, runs in by_gpu.items():
        summary = aggregate(runs)
        devices[str(gpu)] = {"runs": runs, "summary": summary}
        print(f"\nGPU {gpu} — {len(runs)} verified GETs")
        report(summary, groups)
    rounds = []
    for i, values in enumerate(zip(*by_gpu.values(), strict=True)):
        row = all_ready_round(dict(zip(by_gpu, values)))
        rounds.append(row)
        print(
            f"GET {i + 1}: start_skew_ms={row['start_skew_ms']:.4f} "
            f"submit_skew_ms={row['submit_skew_ms']:.4f} "
            f"critical_layer={row['critical_layer']} "
            f"last_gpu={row['last_gpu'][row['critical_layer']]}"
        )
    print("\nGPU       L0_ms    total_ms   median_min_ms/layer   worst_min_ms/layer")
    combined = aggregate(rounds)
    for label, summary in [(k, v["summary"]) for k, v in devices.items()] + [
        ("ALL", combined)
    ]:
        print(
            f"{label:<4} {summary['ready_ms'][0]:10.4f} {summary['ready_ms'][-1]:11.4f}"
            f" {summary['median_min_compute_ms']:21.4f} {summary['worst_min_compute_ms']:20.4f}"
        )
    return {"devices": devices, "all_ready": {"runs": rounds, "summary": combined}}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", choices=NAMESPACES, required=True)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(os.environ.get("UCM_CONFIG_FILE", DEFAULT_CONFIG)),
    )
    parser.add_argument("--pages", type=int, default=16, help="Full prefix pages")
    gpu_args = parser.add_mutually_exclusive_group()
    gpu_args.add_argument("--device", type=int, default=0)
    gpu_args.add_argument(
        "--gpus", type=gpu_list, help="First GPU writes, all read, e.g. 0,1,2,3"
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=600,
        help="Multi-GPU worker synchronization timeout in seconds",
    )
    parser.add_argument("--draft", action="store_true", help="Pack NextN/MTP or DSpark")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument(
        "--json", type=Path, help="Write all measured rounds to this file"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print layout only, no ASU or GPU required",
    )
    args = parser.parse_args()
    if min(args.pages, args.repeat) < 1 or min(args.warmup, args.device) < 0:
        parser.error("pages/repeat must be positive; warmup/device must be nonnegative")
    if args.timeout < 1:
        parser.error("timeout must be positive")
    devices = args.gpus or [args.device]
    args.device = devices[0]
    page_size, groups = layout(args.model, args.pages, args.draft)
    config = read_config(args.config, args.model, groups)
    backend = config.get("asu_trans_provider_backend", "unspecified")
    print(
        f"PUT GPU={devices[0]}, GET GPUs={devices}, warmup={args.warmup}, repeat={args.repeat}"
    )
    print(
        f"model={args.model} draft={args.draft} page_size={page_size} "
        f"pages={args.pages} tokens={page_size * args.pages} backend={backend}"
    )
    payload = 0
    for g in groups:
        payload += sum(g.sizes) * len(g.layers) * g.pages
        print(f"{g.suffix:7} {g.name} pages={g.pages} tensor_bytes={g.sizes}")
    print(
        f"Per GPU: GET payload={payload:,} bytes, buffers={2 * payload:,} bytes",
        flush=True,
    )
    if args.dry_run:
        return
    token = uuid.uuid4().hex
    if len(devices) == 1:
        runs = run(args, config, groups, page_size, token)
        summary = aggregate(runs)
        report(summary, groups)
        results = {"summary": summary, "runs": runs}
    else:
        results = multi_report(
            launch_workers(args, config, groups, page_size, token), groups
        )
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(
                {
                    "model": args.model,
                    "draft": args.draft,
                    "pages": args.pages,
                    "page_size": page_size,
                    "backend": backend,
                    "payload_bytes": payload,
                    "writer": devices[0],
                    "gpus": devices,
                    "warmup": args.warmup,
                    "repeat": args.repeat,
                    **results,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
