#!/usr/bin/env bash
set -euo pipefail

# Ensure we pick up the Conda toolchain libs (libstdc++, ICU, etc.)
# instead of older system ones, to avoid CXXABI version mismatches.
if [[ -d /opt/conda/envs/vllm ]]; then
  VLLM_CONDA_PREFIX="/opt/conda/envs/vllm"
else
  VLLM_CONDA_PREFIX="${CONDA_PREFIX:-/opt/conda/envs/vllm}"
fi
export LD_LIBRARY_PATH="${VLLM_CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
VLLM_BIN="${VLLM_BIN:-${VLLM_CONDA_PREFIX}/bin/vllm}"

VLLM_PROFILER_DUMP_PREFIX="traces/input-unbalanced-64" \
exec "${VLLM_BIN}" serve /nfs/shared_LLM_model/Qwen/Qwen3-30B-A3B \
    --enforce-eager \
    --no-enable-prefix-caching \
    --data-parallel-size 4 \
    --tensor-parallel-size 2 \
    --enable-expert-parallel \
    --trust-remote-code