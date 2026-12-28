#!/usr/bin/env bash
set -euo pipefail

# Qwen3.8-Flash-Next BF16 on H20. MTP follows H200 Low Latency. Set ENABLE_MTP=0 to disable.
# https://lmsysorg.mintlify.app/cookbook/autoregressive/Qwen/Qwen3.8-Flash-Next#hw=h200&variant=default&quant=bf16&strategy=low-latency&nodes=single&pleOffload=auto
# Default TP8 for H20. TP_SIZE=4 selects the H200 recipe's parallelism.
# PLE Auto can pin the N-gram embedding table in host RAM on CUDA.
# UCM defaults on. Select Qwen's kv_ns_ids in the shared YAML. ENABLE_UCM=0 for native SGLang.
script_dir=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python_bin=${PYTHON_BIN:-python}
model_path=${MODEL_PATH:-/home/models/Qwen3.8-Flash-Next}
host=${SGLANG_HOST_IP:-141.111.65.134}
port=${PORT:-30002}
enable_ucm=${ENABLE_UCM:-1}
enable_mtp=${ENABLE_MTP:-1}
ucm_config_file=${UCM_CONFIG_FILE:-"$script_dir/ucm_asu_sglang.yaml"}
log_dir=${LOG_DIR:-/home/z00591349/logs}
log_file=${LOG_FILE:-}  # Use '-' for stdout only.

# Persistent JIT caches and reduced DeepGEMM warmup for repeated launches.
export SGLANG_CACHE_DIR="${SGLANG_CACHE_DIR:-/home/cache}"
export SGLANG_JIT_DEEPGEMM_FAST_WARMUP="${SGLANG_JIT_DEEPGEMM_FAST_WARMUP:-1}"
export SGLANG_DG_USE_NVRTC="${SGLANG_DG_USE_NVRTC:-0}"
tp_size=${TP_SIZE:-8}
case "$tp_size" in
  8) export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7} ;;
  4) export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3} ;;
  *) printf 'TP_SIZE must be 4 or 8.\n' >&2; exit 2 ;;
esac
max_requests=${MAX_RUNNING_REQUESTS:-4}

# The checkpoint is BF16. FP8 applies only to the KV cache and QSA indexer here.
launch_cmd=(
  "$python_bin" -m sglang.launch_server
  --model-path "$model_path"
  --host "$host"
  --port "$port"
  --tp "$tp_size"
  --mem-fraction-static "${MEM_FRACTION_STATIC:-0.80}"
  --linear-attn-prefill-backend flashinfer
  --linear-attn-decode-backend flashinfer
  --mamba-ssm-dtype bfloat16
  --kv-cache-dtype fp8_e4m3
  --qsa-indexer-dtype fp8_e4m3
  --context-length "${CONTEXT_LENGTH:-8192}"
  --max-running-requests "$max_requests"
  --cuda-graph-max-bs-decode "${CUDA_GRAPH_MAX_BS_DECODE:-$max_requests}"
  --chunked-prefill-size "${CHUNKED_PREFILL_SIZE:-2048}"
  --reasoning-parser auto
  --disaggregation-mode null
  --enable-cache-report
)

case "$enable_mtp" in
  1)
    launch_cmd+=(
      --linear-attn-verify-backend triton
      --speculative-algorithm NEXTN
      --speculative-num-steps 3
      --speculative-eagle-topk 1
      --speculative-num-draft-tokens 4
    )
    ;;
  0) ;;
  *) printf 'ENABLE_MTP must be 0 or 1.\n' >&2; exit 2 ;;
esac

case "$enable_ucm" in
  1)
    if [[ ! -f "$ucm_config_file" || ! -r "$ucm_config_file" ]]; then
      printf 'Cannot read UCM config: %s\n' "$ucm_config_file" >&2
      exit 1
    fi
    export ENABLE_UCM_PATCH=1
    linker_config=$("$python_bin" -c '
import json
import os
import sys

print(json.dumps({
    "linker_module_path": "ucm.integration.sglang.ucm_direct_linker",
    "linker": "UcmDirectLinker",
    "linker_extra_config": {"UCM_CONFIG_FILE": os.path.abspath(sys.argv[1])},
}))
' "$ucm_config_file")
    launch_cmd+=(
      --enable-unified-cache-external-linker
      --unified-cache-external-linker-backend dynamic
      --unified-cache-external-linker-config "$linker_config"
    )
    ;;
  0) export ENABLE_UCM_PATCH=0 ;;
  *) printf 'ENABLE_UCM must be 0 or 1.\n' >&2; exit 2 ;;
esac

# Additional SGLang flags can be passed as script arguments.
launch_cmd+=("$@")

if [[ ${DRY_RUN:-0} == 1 ]]; then
  printf 'SGLANG_CACHE_DIR=%q SGLANG_JIT_DEEPGEMM_FAST_WARMUP=%q SGLANG_DG_USE_NVRTC=%q ' \
    "$SGLANG_CACHE_DIR" "$SGLANG_JIT_DEEPGEMM_FAST_WARMUP" "$SGLANG_DG_USE_NVRTC"
  printf 'CUDA_VISIBLE_DEVICES=%q ENABLE_UCM_PATCH=%q ' "$CUDA_VISIBLE_DEVICES" "$ENABLE_UCM_PATCH"
  printf '%q ' "${launch_cmd[@]}"
  printf '\n'
  exit 0
fi

mkdir -p -- "$SGLANG_CACHE_DIR"
if [[ $log_file == - ]]; then
  exec "${launch_cmd[@]}"
fi
if [[ -z $log_file ]]; then
  log_file="$log_dir/mix_qwen38_flash_next_ucm${enable_ucm}_$(date +%Y%m%d_%H%M%S).log"
fi
mkdir -p "$(dirname -- "$log_file")"
"${launch_cmd[@]}" 2>&1 | tee -i "$log_file"
