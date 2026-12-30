#!/usr/bin/env bash
# DeepSeek-V4.1-Flash on 8 NVIDIA GPUs, SGLang 1.0.1 + UCM ASUStore/PyNDS.
set -euo pipefail

export HOST="${HOST:-141.111.65.134}"
export PORT="${PORT:-30002}"

export ENABLE_UCM_PATCH=1
export LD_LIBRARY_PATH=/workspace/pynds_kv/vllm/NDS_bin:${LD_LIBRARY_PATH:-}

# Reuse JIT caches and reduce DeepGEMM warmup on repeated launches.
export SGLANG_CACHE_DIR="${SGLANG_CACHE_DIR:-/home/cache}"
export SGLANG_JIT_DEEPGEMM_FAST_WARMUP="${SGLANG_JIT_DEEPGEMM_FAST_WARMUP:-1}"
export SGLANG_DG_USE_NVRTC="${SGLANG_DG_USE_NVRTC:-0}"

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
config="${UCM_CONFIG_FILE:-$script_dir/ucm_dsv41_pynds.yaml}"
[[ -r "$config" ]] || { echo "Cannot read $config" >&2; exit 1; }

extra_config="$(python3 -c '
import json, sys
print(json.dumps({
    "backend_name": "unifiedcache",
    "module_path": "ucm.integration.sglang.unifiedcache_store",
    "class_name": "UnifiedCacheStore",
    "interface_v1": 1,
    "kv_connector_extra_config": {"UCM_CONFIG_FILE": sys.argv[1]},
}))
' "$config")"

cmd=(
    sglang serve
    --model-path "${MODEL_PATH:-/home/models/DeepSeek-V4.1-Flash}"
    --served-model-name DeepSeek-V4.1-Flash
    --trust-remote-code
    --host "$HOST" --port "$PORT"
    --tp-size 8 --ep-size 8
    --attention-backend dsv4
    --moe-runner-backend flashinfer_mxfp4
    --mem-fraction-static 0.8
    --max-running-requests 256
    --cuda-graph-max-bs-decode 64
    --enable-hierarchical-cache
    --hicache-ratio "${DSV41_HICACHE_RATIO:-2}"
    --hicache-write-policy write_through
    --hicache-io-backend kernel
    --hicache-mem-layout page_first
    --hicache-storage-backend dynamic
    --hicache-storage-prefetch-policy wait_complete
    --hicache-storage-backend-extra-config "$extra_config"
)

if [[ "${DRY_RUN:-0}" == 1 ]]; then
    printf '%q ' "${cmd[@]}"
    printf '\n'
    exit 0
fi
exec "${cmd[@]}"
