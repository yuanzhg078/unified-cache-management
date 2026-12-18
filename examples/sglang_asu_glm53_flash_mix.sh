#!/usr/bin/env bash
set -euo pipefail

# H100 x8, unified prefill/decode, FP8 checkpoint. Use a Nightly with hybrid MTP.
# https://lmsysorg.mintlify.app/cookbook/autoregressive/GLM/GLM-5.3-Flash
# ENABLE_MTP=0 for the two-store baseline. ENABLE_UCM=0 for native SGLang.
# CONTEXT_LENGTH includes both the prompt and generated tokens.
script_dir=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python_bin=${PYTHON_BIN:-python}
model_path=${MODEL_PATH:-/home/models/GLM-5.3-Flash}
host=${SGLANG_HOST_IP:-141.111.65.134}
port=${PORT:-30002}
enable_ucm=${ENABLE_UCM:-1}
enable_mtp=${ENABLE_MTP:-1}
ucm_config_file=${UCM_CONFIG_FILE:-"$script_dir/ucm_asu_glm53_flash.yaml"}
log_dir=${LOG_DIR:-/home/z00591349/logs}
log_file=${LOG_FILE:-}  # Use '-' for stdout only.

# Persistent JIT caches and reduced DeepGEMM warmup for repeated launches.
export SGLANG_CACHE_DIR="${SGLANG_CACHE_DIR:-/home/cache}"
export SGLANG_JIT_DEEPGEMM_FAST_WARMUP="${SGLANG_JIT_DEEPGEMM_FAST_WARMUP:-1}"
export SGLANG_DG_USE_NVRTC="${SGLANG_DG_USE_NVRTC:-0}"

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
# Automatic page size for this checkpoint is 256. Leave HiCache and BCG off.
launch_cmd=(
  "$python_bin" -m sglang.launch_server
  --model-path "$model_path"
  --host "$host"
  --port "$port"
  --tp-size 8
  --ep-size 8
  --mem-fraction-static "${MEM_FRACTION_STATIC:-0.70}"
  --dsa-prefill-backend tilelang
  --dsa-decode-backend tilelang
  --kv-cache-dtype bfloat16
  --moe-runner-backend deep_gemm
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

case "$enable_mtp" in
  1)
    launch_cmd+=(
      --speculative-algorithm EAGLE
      --speculative-num-steps 5
      --speculative-eagle-topk 1
      --speculative-num-draft-tokens 6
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
    export UCM_LINKER_TRACE=${UCM_LINKER_TRACE:-1}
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
  printf 'UCM_LINKER_TRACE=%q ' "${UCM_LINKER_TRACE:-0}"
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
  log_file="$log_dir/mix_glm53_flash_asu_$(date +%Y%m%d_%H%M%S).log"
fi
mkdir -p "$(dirname -- "$log_file")"
"${launch_cmd[@]}" 2>&1 | tee -i "$log_file"
