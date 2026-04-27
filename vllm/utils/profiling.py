# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import json
import contextlib
import enum
import os
from dataclasses import dataclass
from collections.abc import Callable
from functools import wraps
from typing import Any, Protocol

import torch
import torch.distributed as dist

from vllm.distributed import get_ep_group, get_tp_group
from vllm.distributed.parallel_state import get_dp_group
from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata


@contextlib.contextmanager
def cprofile_context(save_file: str | None = None):
    """Run a cprofile

    Args:
        save_file: path to save the profile result. "1" or
            None will result in printing to stdout.
    """
    import cProfile

    prof = cProfile.Profile()
    prof.enable()

    try:
        yield
    finally:
        prof.disable()
        if save_file and save_file != "1":
            prof.dump_stats(save_file)
        else:
            prof.print_stats(sort="cumtime")


def cprofile(save_file: str | None = None, enabled: bool = True):
    """Decorator to profile a Python method using cProfile.

    Args:
        save_file: Path to save the profile result.
            If "1", None, or "", results will be printed to stdout.
        enabled: Set to false to turn this into a no-op
    """

    def decorator(func: Callable):
        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any):
            if not enabled:
                # If profiling is disabled, just call the function directly.
                return func(*args, **kwargs)

            with cprofile_context(save_file):
                return func(*args, **kwargs)

        return wrapper

    return decorator


ENABLE_PROFILE: bool = False
PROFILER_DUMP_PREFIX = os.environ.get("VLLM_PROFILER_DUMP_PREFIX", "profiler-dump")


def set_enable_profile(enabled: bool):
    global ENABLE_PROFILE
    ENABLE_PROFILE = enabled


class MoeLayerProfiledEvents(enum.StrEnum):
    INPUT_LN = "input_layernorm"
    ATTENTION = "attention"
    ATTN_TP_COMM = "attn_tp_comm"
    POST_LN = "post_layernorm"
    MOE_GATE = "moe_gate"
    MOE_TOPK = "moe_topk"
    MOE_DISPATCH = "moe_dispatch"
    MOE_COMPUTE = "moe_compute"
    MOE_COMBINE = "moe_combine"
    MOE_TP_ALLREDUCE = "moe_tp_allreduce"
    MOE_TP_ALLGATHER = "moe_tp_allgather"
    SHARED_EXPERT_TP_COMM = "shared_expert_tp_comm"


class LayerProfiler(Protocol):
    def __init__(self, layer_idx: int, attn_metadata: FlashAttentionMetadata): ...
    def time(
        self, event: MoeLayerProfiledEvents
    ) -> contextlib.AbstractContextManager: ...
    def register_topk_ids(
        self, topk_ids: torch.Tensor, num_global_experts: int
    ) -> None: ...
    def dump(self) -> None: ...


class ProfilePhase(enum.StrEnum):
    PREFILL = "prefill"
    DECODE = "decode"


@dataclass(frozen=True)
class _StepProfileIds:
    global_iter: int
    iter: int


_COUNTERS: dict[str, int] = {}
_STEP_PROFILE_IDS: _StepProfileIds | None = None
_TORCH_PROFILE_EVENT_NAMES: dict[MoeLayerProfiledEvents, str] = {
    MoeLayerProfiledEvents.INPUT_LN: "vllm.layer.input_ln",
    MoeLayerProfiledEvents.ATTENTION: "vllm.attention.total",
    MoeLayerProfiledEvents.ATTN_TP_COMM: "vllm.attention.tp_comm",
    MoeLayerProfiledEvents.POST_LN: "vllm.layer.post_ln",
    MoeLayerProfiledEvents.MOE_GATE: "vllm.moe.gate",
    MoeLayerProfiledEvents.MOE_TOPK: "vllm.moe.topk",
    MoeLayerProfiledEvents.MOE_DISPATCH: "vllm.moe.dispatch",
    MoeLayerProfiledEvents.MOE_COMPUTE: "vllm.moe.compute",
    MoeLayerProfiledEvents.MOE_COMBINE: "vllm.moe.combine",
    MoeLayerProfiledEvents.MOE_TP_ALLREDUCE: "vllm.moe.tp_allreduce",
    MoeLayerProfiledEvents.MOE_TP_ALLGATHER: "vllm.moe.tp_allgather",
    MoeLayerProfiledEvents.SHARED_EXPERT_TP_COMM: "vllm.moe.shared_expert_tp_comm",
}


def _infer_phase(attn_metadata: FlashAttentionMetadata) -> ProfilePhase:
    # Heuristic:
    # - decode: per-seq query is typically 1 token (max_query_len == 1)
    # - prefill: query spans multiple tokens (max_query_len > 1)
    #
    # This keeps the trace format stable without requiring upstream plumbing.
    return (ProfilePhase.DECODE if attn_metadata.max_query_len == 1 else
            ProfilePhase.PREFILL)


def _infer_phase_counter_name(attn_metadata: Any) -> str:
    if attn_metadata is None:
        return "phase:null"

    if isinstance(attn_metadata, dict):
        first_metadata = next(iter(attn_metadata.values()), None)
        return _infer_phase_counter_name(first_metadata)

    if isinstance(attn_metadata, list):
        for item in attn_metadata:
            counter_name = _infer_phase_counter_name(item)
            if counter_name != "phase:null":
                return counter_name
        return "phase:null"

    if hasattr(attn_metadata, "max_query_len"):
        phase = _infer_phase(attn_metadata)
        return f"phase:{phase.value}"

    return "phase:null"


def consensus_iter(counter_name: str) -> int:
    global _COUNTERS
    _is_rank_0 = dist.get_rank() == 0
    _iter_v = _COUNTERS.get(counter_name, 0) if _is_rank_0 else 0
    if _is_rank_0:
        _COUNTERS[counter_name] = _iter_v + 1
    _iter_t = torch.tensor(_iter_v, device="cuda")
    dist.broadcast(_iter_t, src=0)
    return _iter_t.item()


def annotate_torch_profile(name: str):
    return torch.profiler.record_function(name)


class _MoeLayerProfiler:
    def __init__(
        self,
        layer_idx: int,
        attn_metadata: FlashAttentionMetadata,
        step_ids: _StepProfileIds,
    ):
        self.parallel_state = {
            "dp": get_dp_group().rank_in_group,
            "tp": get_tp_group().rank_in_group,
            "ep": get_ep_group().rank_in_group,
        }

        self.layer_idx = layer_idx

        ps_desc = "-".join(f"{k}{v}" for k, v in self.parallel_state.items())
        self.dump_path = f"{PROFILER_DUMP_PREFIX}.{ps_desc}.jsonl"

        self.events = {
            e: (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            for e in MoeLayerProfiledEvents
        }
        self._recorded_events = {e: False for e in MoeLayerProfiledEvents}

        self.attn_metadata = attn_metadata
        self.expert_counts: list[int]

        self._topk_ids: torch.Tensor
        self._num_global_experts: int

        self.phase = _infer_phase(attn_metadata)
        # Keep both a global ordering (for correlation across phases) and a
        # per-phase step counter (so prefill/decode don't share the same step).
        self.global_iter = step_ids.global_iter
        self.iter = step_ids.iter

    @contextlib.contextmanager
    def time(self, event: MoeLayerProfiledEvents):
        start, end = self.events[event]
        with annotate_torch_profile(_TORCH_PROFILE_EVENT_NAMES[event]):
            start.record()
            try:
                yield
            finally:
                end.record()
                self._recorded_events[event] = True

    def register_topk_ids(self, topk_ids: torch.Tensor, num_global_experts: int):
        self._topk_ids = topk_ids
        self._num_global_experts = num_global_experts

    def _make_moe_dist(self):
        counts = torch.bincount(
            self._topk_ids.flatten(), minlength=self._num_global_experts
        )
        del self._topk_ids
        return counts.cpu().tolist()

    def dump(self):
        dp_batch: dict[str, Any] = {}
        try:
            from vllm.forward_context import get_forward_context

            dp_metadata = get_forward_context().dp_metadata
            if dp_metadata is not None:
                dp_rank = self.parallel_state["dp"]
                num_tokens_across_dp = [
                    int(v) for v in dp_metadata.num_tokens_across_dp_cpu.tolist()
                ]
                dp_batch = {
                    "dp_rank": dp_rank,
                    "local_num_tokens": num_tokens_across_dp[dp_rank],
                    "num_tokens_across_dp": num_tokens_across_dp,
                    "max_tokens_across_dp": int(dp_metadata.max_tokens_across_dp_cpu),
                }
        except Exception:
            dp_batch = {}

        query_lens = (
            self.attn_metadata.query_start_loc[1:]
            - self.attn_metadata.query_start_loc[:-1]
        )
        context_lens = self.attn_metadata.seq_lens - query_lens
        with open(self.dump_path, "a") as f:
            result = {
                "parallel_state": self.parallel_state,
                "layer_idx": self.layer_idx,
                "phase": self.phase.value,
                "global_iter": self.global_iter,
                "iter": self.iter,
                "attn": {
                    "num_tokens": self.attn_metadata.num_actual_tokens,
                    "max_query_len": self.attn_metadata.max_query_len,
                    "max_kv_len": self.attn_metadata.max_seq_len,
                    "query_lens": query_lens.cpu().tolist(),
                    "seq_lens": self.attn_metadata.seq_lens.cpu().tolist(),
                    "context_lens": context_lens.cpu().tolist(),
                },
                "dp_batch": dp_batch,
                "moe": {
                    "distribution": self._make_moe_dist(),
                },
                "timings": {},
            }
            for event, (start, end) in self.events.items():
                if not self._recorded_events[event]:
                    result["timings"][event.value] = None
                    continue
                start.synchronize()
                end.synchronize()
                try:
                    elapsed_time = start.elapsed_time(end)
                except ValueError:
                    elapsed_time = None
                result["timings"][event.value] = elapsed_time
            f.write(json.dumps(result) + "\n")


class NullProfiler:
    def __init__(self, *args: Any, **kwargs: Any):
        self.global_iter = -1
        self.iter = -1

    @contextlib.contextmanager
    def time(self, *args: Any, **kwargs: Any):
        yield

    def register_topk_ids(self, *args: Any, **kwargs: Any):
        pass

    def dump(self, *args: Any, **kwargs: Any):
        pass


_NULL_PROFILER = NullProfiler()
_LAYER_PROFILER: LayerProfiler = _NULL_PROFILER


def _get_step_profile_ids(
    attn_metadata: Any,
) -> _StepProfileIds:
    global _STEP_PROFILE_IDS

    if _STEP_PROFILE_IDS is None:
        _STEP_PROFILE_IDS = _StepProfileIds(
            global_iter=consensus_iter("global"),
            iter=consensus_iter(_infer_phase_counter_name(attn_metadata)),
        )
    return _STEP_PROFILE_IDS


def begin_step_profilers(attn_metadata: Any):
    global _STEP_PROFILE_IDS
    if ENABLE_PROFILE:
        _STEP_PROFILE_IDS = _get_step_profile_ids(attn_metadata)


def reset_step_profilers():
    global _LAYER_PROFILER, _STEP_PROFILE_IDS
    _LAYER_PROFILER = _NULL_PROFILER
    _STEP_PROFILE_IDS = None


def get_layer_profiler():
    return _LAYER_PROFILER


def update_layer_profiler(layer_idx: int, attn_metadata: FlashAttentionMetadata):
    global _LAYER_PROFILER
    if ENABLE_PROFILE:
        _LAYER_PROFILER = _MoeLayerProfiler(
            layer_idx,
            attn_metadata,
            _get_step_profile_ids(attn_metadata),
        )
    else:
        _LAYER_PROFILER = _NULL_PROFILER
    return _LAYER_PROFILER


def clear_layer_profiler():
    global _LAYER_PROFILER
    _LAYER_PROFILER = _NULL_PROFILER
    return _LAYER_PROFILER
