# set -euo pipefail

# Ensure we pick up the Conda toolchain libs (libstdc++, ICU, etc.)
# instead of older system ones, to avoid CXXABI version mismatches.
# if [[ -d /opt/conda/envs/vllm ]]; then
#   VLLM_CONDA_PREFIX="/opt/conda/envs/vllm"
# else
#   VLLM_CONDA_PREFIX="${CONDA_PREFIX:-/opt/conda/envs/vllm}"
# fi
# export LD_LIBRARY_PATH="${VLLM_CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
# VLLM_BIN="${VLLM_BIN:-${VLLM_CONDA_PREFIX}/bin/vllm}"
vllm bench serve \
    --model ../models/Qwen3/Qwen3-30B-A3B \
    --dataset-name custom \
    --dataset-path ./mixed_pool_bucketed.jsonl \
    --num-warmups 2 \
    --num-prompts 32
    # --random-input-len 1024 \
    # --random-output-len 128 \
    # --random-range-ratio 0.25 \
