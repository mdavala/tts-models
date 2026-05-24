#!/bin/bash
# Wrapper that builds the vLLM command from env vars and conditionally
# appends --speculative-config only when VLLM_SPECULATIVE_CONFIG is set.
#
# Supervisord's command= line can't express "only include this flag if env
# var is non-empty", so we build the argv here.
#
# Default mode (no spec decoding) is what voice-agent latency wants.
# Set VLLM_SPECULATIVE_CONFIG in .env to opt in for higher-concurrency,
# looser-latency workloads.

set -euo pipefail

# Required env vars (set in .env / supervisord)
: "${VLLM_MODEL:?VLLM_MODEL must be set}"
: "${VLLM_HOST:?}"
: "${VLLM_PORT:?}"
: "${VLLM_GPU_MEMORY_UTILIZATION:=0.85}"
: "${VLLM_MAX_MODEL_LEN:=2048}"
: "${VLLM_TENSOR_PARALLEL_SIZE:=1}"
: "${VLLM_MAX_NUM_SEQS:=64}"
: "${VLLM_MAX_NUM_BATCHED_TOKENS:=8192}"
: "${VLLM_DTYPE:=bfloat16}"
: "${VLLM_QUANTIZATION:=fp8}"
: "${VLLM_KV_CACHE_DTYPE:=fp8}"
: "${HF_HOME:=/workspace/hf-cache}"

# DeepGEMM warmup is broken in vLLM 0.21 even when deep_gemm is bundled.
# These env vars are also exported by supervisord, but set defaults here so
# the script works when invoked manually.
export VLLM_DEEP_GEMM_WARMUP="${VLLM_DEEP_GEMM_WARMUP:-skip}"
export VLLM_USE_DEEP_GEMM="${VLLM_USE_DEEP_GEMM:-1}"

# cu13 NVRTC libs aren't on the default loader path — SNAC's snake activation
# triggers torch's JIT kernel fuser which needs libnvrtc-builtins.so.13.0.
export LD_LIBRARY_PATH="/usr/local/lib/python3.11/dist-packages/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}"

ARGS=(
  --model "$VLLM_MODEL"
  --host "$VLLM_HOST"
  --port "$VLLM_PORT"
  --gpu-memory-utilization "$VLLM_GPU_MEMORY_UTILIZATION"
  --max-model-len "$VLLM_MAX_MODEL_LEN"
  --tensor-parallel-size "$VLLM_TENSOR_PARALLEL_SIZE"
  --max-num-seqs "$VLLM_MAX_NUM_SEQS"
  --max-num-batched-tokens "$VLLM_MAX_NUM_BATCHED_TOKENS"
  --enable-chunked-prefill
  --dtype "$VLLM_DTYPE"
  --quantization "$VLLM_QUANTIZATION"
  --kv-cache-dtype "$VLLM_KV_CACHE_DTYPE"
  --download-dir "$HF_HOME"
  --trust-remote-code
  --hf-overrides "{\"model_max_length\": $VLLM_MAX_MODEL_LEN}"
)

# Only add --speculative-config when explicitly opted in
if [[ -n "${VLLM_SPECULATIVE_CONFIG:-}" ]]; then
  ARGS+=(--speculative-config "$VLLM_SPECULATIVE_CONFIG")
  echo "[launch-vllm] speculative decoding ENABLED: $VLLM_SPECULATIVE_CONFIG" >&2
else
  echo "[launch-vllm] speculative decoding OFF (default)" >&2
fi

exec python3 -m vllm.entrypoints.openai.api_server "${ARGS[@]}"
