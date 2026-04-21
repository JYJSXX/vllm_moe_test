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
exec "${VLLM_BIN}" bench serve \
    --profile \
    --dataset-name sharegpt \
    --dataset-path /nfs/shared_LLM_dataset/ShareGPT_Vicuna_unfiltered/ShareGPT_V3_unfiltered_cleaned_split.json \
    --num-prompts 16
    # --random-input-len 1024 \
    # --random-output-len 128 \
    # --random-range-ratio 0.25 \