#!/usr/bin/env bash
set -euo pipefail

# TP8/EP8 with small batches for DSpark PUT/GET checks.
script_dir=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python_bin=${PYTHON_BIN:-python}
model_path=${MODEL_PATH:-/home/models/DeepSeek-V4.1-Flash}
host=${SGLANG_HOST_IP:-141.111.65.134}
port=${PORT:-30002}
enable_ucm=${ENABLE_UCM:-1}
enable_dspark=${ENABLE_DSPARK:-1}
# Select this model in the shared YAML before launching.
ucm_config_file=${UCM_CONFIG_FILE:-"$script_dir/ucm_asu_sglang.yaml"}
log_dir=${LOG_DIR:-/home/z00591349/logs}
log_file=${LOG_FILE:-}  # Use '-' for stdout only.

# Persistent JIT caches and reduced DeepGEMM warmup for repeated launches.
export SGLANG_CACHE_DIR="${SGLANG_CACHE_DIR:-/home/cache}"
export SGLANG_JIT_DEEPGEMM_FAST_WARMUP="${SGLANG_JIT_DEEPGEMM_FAST_WARMUP:-1}"
export SGLANG_DG_USE_NVRTC="${SGLANG_DG_USE_NVRTC:-0}"

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
# DSpark draft metadata calls seq_lens.tolist() during graph capture.
export SGLANG_ENABLE_METADATA_GLUE_GRAPH=0

# Let SGLang choose the attention, MoE and FP8 GEMM backends and the KV page size.
launch_cmd=(
  "$python_bin" -m sglang.launch_server
  --model-path "$model_path"
  --host "$host"
  --port "$port"
  --tp 8
  --ep-size 8
  --mem-fraction-static 0.8
  --context-length "${CONTEXT_LENGTH:-8192}"
  --max-running-requests "${MAX_RUNNING_REQUESTS:-4}"
  --cuda-graph-max-bs-decode "${CUDA_GRAPH_MAX_BS_DECODE:-4}"
  --chunked-prefill-size "${CHUNKED_PREFILL_SIZE:-2048}"
  --reasoning-parser auto
  --tool-call-parser auto
  --trust-remote-code
  --disaggregation-mode null
  --enable-cache-report
)

case "$enable_dspark" in
  1) launch_cmd+=(--speculative-algorithm DSPARK --speculative-dspark-block-size 5) ;;
  0) ;;
  *) printf 'ENABLE_DSPARK must be 0 or 1.\n' >&2; exit 2 ;;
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
  printf 'SGLANG_ENABLE_METADATA_GLUE_GRAPH=%q ' "$SGLANG_ENABLE_METADATA_GLUE_GRAPH"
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
  log_file="$log_dir/mix_deepseek_v41_asu_$(date +%Y%m%d_%H%M%S).log"
fi
mkdir -p "$(dirname -- "$log_file")"
"${launch_cmd[@]}" 2>&1 | tee -i "$log_file"
