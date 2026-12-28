#!/usr/bin/env bash
set -euo pipefail

# GLM-5.2 FP8 weights, DSA, TP8/CP8, unified prefill/decode.
# ENABLE_MTP=1 enables packed NextN. ENABLE_UCM=0 runs native SGLang.
# Set MODEL_PATH to the local checkpoint and UCM_CONFIG_FILE to override ASU.
script_dir=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python_bin=${PYTHON_BIN:-python}
model_path=${MODEL_PATH:-/home/models/GLM-5.2-FP8}
host=${SGLANG_HOST_IP:-141.111.65.134}
port=${PORT:-30002}
enable_ucm=${ENABLE_UCM:-1}
enable_mtp=${ENABLE_MTP:-0}
# Select this model in the shared YAML before launching.
ucm_config_file=${UCM_CONFIG_FILE:-"$script_dir/ucm_asu_sglang.yaml"}
log_dir=${LOG_DIR:-/home/z00591349/logs}
log_file=${LOG_FILE:-}  # Use '-' for stdout only.

# TP8 prefill CP settings from LLMScript c4947601, with UCM ASU storage.
export SGLANG_HOST_IP="$host"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD=0
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=600
export SGLANG_DISAGGREGATION_WAITING_TIMEOUT=600
export SGLANG_DISAGGREGATION_HEARTBEAT_MAX_FAILURE=6
export SGLANG_DISAGGREGATION_QUEUE_SIZE=1
export SGLANG_DISAGGREGATION_THREAD_POOL_SIZE=1
export SGLANG_HEALTH_CHECK_TIMEOUT=600
export SGLANG_TIMEOUT_KEEP_ALIVE=600

export SGLANG_CACHE_DIR="${SGLANG_CACHE_DIR:-/home/cache}"
export SGLANG_DG_CACHE_DIR="${SGLANG_DG_CACHE_DIR:-$SGLANG_CACHE_DIR/deep_gemm}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$SGLANG_CACHE_DIR/triton}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$SGLANG_CACHE_DIR/inductor}"
export SGLANG_JIT_DEEPGEMM_FAST_WARMUP="${SGLANG_JIT_DEEPGEMM_FAST_WARMUP:-1}"
export SGL_DG_USE_NVRTC="${SGL_DG_USE_NVRTC:-1}"
export SGLANG_ENABLE_JIT_DEEPGEMM=true
export SGLANG_USE_DEEPGEMM_BMM=true

launch_cmd=(
  "$python_bin" -m sglang.launch_server
  --model-path "$model_path"
  --host "$host"
  --port "$port"
  --tool-call-parser glm47
  --reasoning-parser glm45
  --tensor-parallel-size 8
  --moe-dense-tp-size 1
  --attn-cp-size 8
  --enable-prefill-cp
  --cp-strategy interleave
  --mem-fraction-static "${MEM_FRACTION_STATIC:-0.85}"
  --moe-a2a-backend none
  --deepep-mode normal
  --enable-metrics-for-all-schedulers
  --enable-metrics
  --enable-cache-report
  --trust-remote-code
  --log-level info
  --watchdog-timeout 3600
  --page-size 64
  --chunked-prefill-size "${CHUNKED_PREFILL_SIZE:-16384}"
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
  printf 'SGLANG_CACHE_DIR=%q SGLANG_JIT_DEEPGEMM_FAST_WARMUP=%q SGL_DG_USE_NVRTC=%q ' \
    "$SGLANG_CACHE_DIR" "$SGLANG_JIT_DEEPGEMM_FAST_WARMUP" "$SGL_DG_USE_NVRTC"
  printf 'CUDA_VISIBLE_DEVICES=%q ENABLE_UCM_PATCH=%q ' "$CUDA_VISIBLE_DEVICES" "$ENABLE_UCM_PATCH"
  printf '%q ' "${launch_cmd[@]}"
  printf '\n'
  exit 0
fi

mkdir -p -- "$SGLANG_CACHE_DIR" "$SGLANG_DG_CACHE_DIR" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
if [[ $log_file == - ]]; then
  exec "${launch_cmd[@]}"
fi
if [[ -z $log_file ]]; then
  log_file="$log_dir/mix_glm52_asu_$(date +%Y%m%d_%H%M%S).log"
fi
mkdir -p "$(dirname -- "$log_file")"
"${launch_cmd[@]}" 2>&1 | tee -i "$log_file"
