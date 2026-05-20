#!/usr/bin/env bash
set -euo pipefail
rm -r ./traces
mkdir traces
MODEL_NAME="${MODEL_NAME:-../models/Qwen3/Qwen3-30B-A3B}"
VLLM_BIN="${VLLM_BIN:-$(command -v vllm)}"
PYTHON_BIN="${PYTHON_BIN:-$(dirname "${VLLM_BIN}")/python}"

HOST="${HOST:-0.0.0.0}"
BACKEND_HOST="${BACKEND_HOST:-127.0.0.1}"
VLLM_HOST_IP="${VLLM_HOST_IP:-127.0.0.1}"
export NO_PROXY="${NO_PROXY:-localhost,127.0.0.1,${BACKEND_HOST},${VLLM_HOST_IP}}"
export no_proxy="${no_proxy:-${NO_PROXY}}"

PROXY_PORT="${PROXY_PORT:-8000}"
P2P_PROXY_PORT="${P2P_PROXY_PORT:-30001}"

PREFILL_INSTANCE_GPUS="${PREFILL_INSTANCE_GPUS:-0,1,2,3}"
DECODE_INSTANCE_GPUS="${DECODE_INSTANCE_GPUS:-4,5,6,7}"
PREFILL_PORTS="${PREFILL_PORTS:-8100}"
DECODE_PORTS="${DECODE_PORTS:-8200}"
PREFILL_KV_PORTS="${PREFILL_KV_PORTS:-14579}"
DECODE_KV_PORTS="${DECODE_KV_PORTS:-14679}"
PREFILL_TP_SIZE="${PREFILL_TP_SIZE:-1}"
DECODE_TP_SIZE="${DECODE_TP_SIZE:-1}"
PREFILL_DP_SIZE="${PREFILL_DP_SIZE:-4}"
DECODE_DP_SIZE="${DECODE_DP_SIZE:-4}"
PREFILL_KV_PARALLEL_SIZE="${PREFILL_KV_PARALLEL_SIZE:-2}"
DECODE_KV_PARALLEL_SIZE="${DECODE_KV_PARALLEL_SIZE:-2}"

MAX_MODEL_LEN="${MAX_MODEL_LEN:-35000}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.9}"
PREFILL_GPU_MEMORY_UTILIZATION="${PREFILL_GPU_MEMORY_UTILIZATION:-${GPU_MEMORY_UTILIZATION}}"
DECODE_GPU_MEMORY_UTILIZATION="${DECODE_GPU_MEMORY_UTILIZATION:-0.85}"
KV_BUFFER_SIZE="${KV_BUFFER_SIZE:-536870912}"
P2P_SEND_TYPE="${P2P_SEND_TYPE:-PUT}"
PROFILER_MAX_ITERATIONS="${PROFILER_MAX_ITERATIONS:-100}"
PROFILER_WITH_STACK="${PROFILER_WITH_STACK:-false}"
PROFILER_USE_GZIP="${PROFILER_USE_GZIP:-false}"
PROFILER_DUMP_CUDA_TIME_TOTAL="${PROFILER_DUMP_CUDA_TIME_TOTAL:-false}"
AUTO_START_PROFILE="${AUTO_START_PROFILE:-1}"

TRACE_ROOT="${TRACE_ROOT:-traces/torch}"
LOG_ROOT="${LOG_ROOT:-logs/pd}"
mkdir -p "${TRACE_ROOT}/prefill" "${TRACE_ROOT}/decode" "${LOG_ROOT}"

PIDS=()

cleanup() {
    for pid in "${PIDS[@]:-}"; do
        if kill -0 "${pid}" 2>/dev/null; then
            kill "${pid}" 2>/dev/null || true
        fi
    done
}
trap cleanup EXIT INT TERM

wait_for_server() {
    local port="$1"
    timeout 1200 bash -c "
        until curl --noproxy '*' -fsS http://${BACKEND_HOST}:${port}/v1/models >/dev/null 2>&1; do
            sleep 1
        done"
}

check_port_free() {
    local port="$1"
    if lsof -nP -iTCP:"${port}" -sTCP:LISTEN >/dev/null 2>&1; then
        echo "Port ${port} is already in use:" >&2
        lsof -nP -iTCP:"${port}" -sTCP:LISTEN >&2
        exit 1
    fi
}

check_port_range_free() {
    local start_port="$1"
    local count="$2"
    local label="$3"
    local port
    for ((port = start_port; port < start_port + count; port++)); do
        echo "Checking ${label} port ${port}"
        check_port_free "${port}"
    done
}

split_csv() {
    local input="$1"
    local -n output="$2"
    IFS=',' read -r -a output <<<"${input}"
}

split_semicolon() {
    local input="$1"
    local -n output="$2"
    IFS=';' read -r -a output <<<"${input}"
}

validate_same_length() {
    local label="$1"
    local expected="$2"
    local actual="$3"
    if [[ "${expected}" != "${actual}" ]]; then
        echo "${label} count mismatch: expected ${expected}, got ${actual}" >&2
        exit 1
    fi
}

start_profile() {
    local name="$1"
    local port="$2"
    curl --noproxy "*" -fsS -X POST \
        "http://${BACKEND_HOST}:${port}/start_profile" >/dev/null
    echo "Started profiler on ${name} backend at ${BACKEND_HOST}:${port}"
}

COMMON_ARGS=(
    "${MODEL_NAME}"
    --host "${HOST}"
    --enforce-eager
    --no-enable-prefix-caching
    --max-model-len "${MAX_MODEL_LEN}"
    --trust-remote-code
    --profiler-config.profiler torch
    --profiler-config.max_iterations "${PROFILER_MAX_ITERATIONS}"
    --profiler-config.ignore_frontend true
    --profiler-config.torch_profiler_with_stack "${PROFILER_WITH_STACK}"
    --profiler-config.torch_profiler_use_gzip "${PROFILER_USE_GZIP}"
    --profiler-config.torch_profiler_dump_cuda_time_total "${PROFILER_DUMP_CUDA_TIME_TOTAL}"
)

make_kv_config() {
    local role="$1"
    local kv_rank="$2"
    local kv_parallel_size="$3"
    local kv_port="$4"
    local http_port="$5"
    printf '{"kv_connector":"P2pNcclConnector","kv_role":"%s","kv_rank":%s,"kv_parallel_size":%s,"kv_buffer_size":"%s","kv_port":"%s","kv_connector_extra_config":{"proxy_ip":"%s","proxy_port":"%s","http_ip":"%s","http_port":"%s","send_type":"%s"}}' \
        "${role}" \
        "${kv_rank}" \
        "${kv_parallel_size}" \
        "${KV_BUFFER_SIZE}" \
        "${kv_port}" \
        "${VLLM_HOST_IP}" \
        "${P2P_PROXY_PORT}" \
        "${VLLM_HOST_IP}" \
        "${http_port}" \
        "${P2P_SEND_TYPE}"
}

split_semicolon "${PREFILL_INSTANCE_GPUS}" PREFILL_GPU_ARRAY
split_semicolon "${DECODE_INSTANCE_GPUS}" DECODE_GPU_ARRAY
split_csv "${PREFILL_PORTS}" PREFILL_PORT_ARRAY
split_csv "${DECODE_PORTS}" DECODE_PORT_ARRAY
split_csv "${PREFILL_KV_PORTS}" PREFILL_KV_PORT_ARRAY
split_csv "${DECODE_KV_PORTS}" DECODE_KV_PORT_ARRAY

validate_same_length "PREFILL_PORTS" "${#PREFILL_GPU_ARRAY[@]}" "${#PREFILL_PORT_ARRAY[@]}"
validate_same_length "PREFILL_KV_PORTS" "${#PREFILL_GPU_ARRAY[@]}" "${#PREFILL_KV_PORT_ARRAY[@]}"
validate_same_length "DECODE_PORTS" "${#DECODE_GPU_ARRAY[@]}" "${#DECODE_PORT_ARRAY[@]}"
validate_same_length "DECODE_KV_PORTS" "${#DECODE_GPU_ARRAY[@]}" "${#DECODE_KV_PORT_ARRAY[@]}"

if [[ "${PREFILL_DP_SIZE}" != "${DECODE_DP_SIZE}" ]]; then
    echo "PREFILL_DP_SIZE and DECODE_DP_SIZE must match for P2P DP routing" >&2
    exit 1
fi

check_port_free "${PROXY_PORT}"
check_port_free "${P2P_PROXY_PORT}"
for port in "${PREFILL_PORT_ARRAY[@]}"; do
    check_port_free "${port}"
done
for port in "${DECODE_PORT_ARRAY[@]}"; do
    check_port_free "${port}"
done
for kv_port in "${PREFILL_KV_PORT_ARRAY[@]}"; do
    check_port_range_free \
        "${kv_port}" \
        "$((PREFILL_TP_SIZE * PREFILL_DP_SIZE))" \
        "prefill KV"
done
for kv_port in "${DECODE_KV_PORT_ARRAY[@]}"; do
    check_port_range_free \
        "${kv_port}" \
        "$((DECODE_TP_SIZE * DECODE_DP_SIZE))" \
        "decode KV"
done

echo "Starting PD proxy on port ${PROXY_PORT}, discovery port ${P2P_PROXY_PORT}"
"${PYTHON_BIN}" examples/online_serving/disaggregated_serving_p2p_nccl_xpyd/disagg_proxy_p2p_nccl_xpyd.py \
    --host "${HOST}" \
    --port "${PROXY_PORT}" \
    --discovery-host "${HOST}" \
    --discovery-port "${P2P_PROXY_PORT}" \
    --data-parallel-size "${PREFILL_DP_SIZE}" \
    >"${LOG_ROOT}/proxy.log" 2>&1 &
PIDS+=("$!")

for i in "${!PREFILL_GPU_ARRAY[@]}"; do
    port="${PREFILL_PORT_ARRAY[$i]}"
    kv_port="${PREFILL_KV_PORT_ARRAY[$i]}"
    kv_config="$(make_kv_config kv_producer 0 "${PREFILL_KV_PARALLEL_SIZE}" "${kv_port}" "${port}")"

    echo "Starting prefill $((i + 1)) on port ${port}, KV port ${kv_port}, GPUs ${PREFILL_GPU_ARRAY[$i]}, TP ${PREFILL_TP_SIZE}, DP ${PREFILL_DP_SIZE}"
    CUDA_VISIBLE_DEVICES="${PREFILL_GPU_ARRAY[$i]}" "${VLLM_BIN}" serve \
        "${COMMON_ARGS[@]}" \
        --port "${port}" \
        --no-enable-chunked-prefill \
        --data-parallel-size "${PREFILL_DP_SIZE}" \
        --tensor-parallel-size "${PREFILL_TP_SIZE}" \
        --gpu-memory-utilization "${PREFILL_GPU_MEMORY_UTILIZATION}" \
        --kv-transfer-config "${kv_config}" \
        --profiler-config.torch_profiler_dir "${TRACE_ROOT}/prefill_${i}" \
        >"${LOG_ROOT}/prefill_${i}.log" 2>&1 &
    PIDS+=("$!")
done

for i in "${!DECODE_GPU_ARRAY[@]}"; do
    port="${DECODE_PORT_ARRAY[$i]}"
    kv_port="${DECODE_KV_PORT_ARRAY[$i]}"
    kv_config="$(make_kv_config kv_consumer 1 "${DECODE_KV_PARALLEL_SIZE}" "${kv_port}" "${port}")"

    echo "Starting decode $((i + 1)) on port ${port}, KV port ${kv_port}, GPUs ${DECODE_GPU_ARRAY[$i]}, TP ${DECODE_TP_SIZE}, DP ${DECODE_DP_SIZE}"
    CUDA_VISIBLE_DEVICES="${DECODE_GPU_ARRAY[$i]}" "${VLLM_BIN}" serve \
        "${COMMON_ARGS[@]}" \
        --port "${port}" \
        --data-parallel-size "${DECODE_DP_SIZE}" \
        --tensor-parallel-size "${DECODE_TP_SIZE}" \
        --gpu-memory-utilization "${DECODE_GPU_MEMORY_UTILIZATION}" \
        --kv-transfer-config "${kv_config}" \
        --profiler-config.torch_profiler_dir "${TRACE_ROOT}/decode_${i}" \
        >"${LOG_ROOT}/decode_${i}.log" 2>&1 &
    PIDS+=("$!")
done

for port in "${PREFILL_PORT_ARRAY[@]}" "${DECODE_PORT_ARRAY[@]}"; do
    wait_for_server "${port}"
done

if [[ "${AUTO_START_PROFILE}" == "1" ]]; then
    for i in "${!PREFILL_PORT_ARRAY[@]}"; do
        start_profile "prefill_$i" "${PREFILL_PORT_ARRAY[$i]}"
    done
    for i in "${!DECODE_PORT_ARRAY[@]}"; do
        start_profile "decode_$i" "${DECODE_PORT_ARRAY[$i]}"
    done
fi

echo "PD proxy is ready at http://${BACKEND_HOST}:${PROXY_PORT}"
echo "Logs: ${LOG_ROOT}"
echo "Torch traces: ${TRACE_ROOT}/prefill_* and ${TRACE_ROOT}/decode_*"

wait
