# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import json
import contextlib
import enum
import os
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
    POST_LN = "post_layernorm"
    MOE_GATE = "moe_gate"
    MOE_TOPK = "moe_topk"
    MOE_DISPATCH = "moe_dispatch"
    MOE_COMPUTE = "moe_compute"
    MOE_COMBINE = "moe_combine"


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


_COUNTERS: dict[str, int] = {}


def _infer_phase(attn_metadata: FlashAttentionMetadata) -> ProfilePhase:
    # Heuristic:
    # - decode: per-seq query is typically 1 token (max_query_len == 1)
    # - prefill: query spans multiple tokens (max_query_len > 1)
    #
    # This keeps the trace format stable without requiring upstream plumbing.
    return (ProfilePhase.DECODE if attn_metadata.max_query_len == 1 else
            ProfilePhase.PREFILL)


def consensus_iter(counter_name: str) -> int:
    global _COUNTERS
    _is_rank_0 = dist.get_rank() == 0
    _iter_v = _COUNTERS.get(counter_name, 0) if _is_rank_0 else 0
    if _is_rank_0:
        _COUNTERS[counter_name] = _iter_v + 1
    _iter_t = torch.tensor(_iter_v, device="cuda")
    dist.broadcast(_iter_t, src=0)
    return _iter_t.item()


class _MoeLayerProfiler:
    def __init__(
        self,
        layer_idx: int,
        attn_metadata: FlashAttentionMetadata,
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

        self.attn_metadata = attn_metadata
        self.expert_counts: list[int]

        self._topk_ids: torch.Tensor
        self._num_global_experts: int

        self.phase: ProfilePhase = _infer_phase(attn_metadata)
        # Keep both a global ordering (for correlation across phases) and a
        # per-phase step counter (so prefill/decode don't share the same step).
        self.global_iter = consensus_iter("global")
        self.iter = consensus_iter(f"phase:{self.phase.value}")

    @contextlib.contextmanager
    def time(self, event: MoeLayerProfiledEvents):
        start, end = self.events[event]
        start.record()
        try:
            yield
        finally:
            end.record()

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
                "moe": {
                    "distribution": self._make_moe_dist(),
                },
                "timings": {},
            }
            for event, (start, end) in self.events.items():
                start.synchronize()
                end.synchronize()
                elapsed_time = start.elapsed_time(end)
                result["timings"][event.value] = elapsed_time
            f.write(json.dumps(result) + "\n")


class NullProfiler:
    def __init__(self, *args: Any, **kwargs: Any):
        self.global_iter = consensus_iter("global")
        self.iter = consensus_iter("phase:null")
        pass

    @contextlib.contextmanager
    def time(self, *args: Any, **kwargs: Any):
        yield

    def register_topk_ids(self, *args: Any, **kwargs: Any):
        pass

    def dump(self, *args: Any, **kwargs: Any):
        pass


_LAYER_PROFILER: LayerProfiler = None


def get_layer_profiler():
    return _LAYER_PROFILER


def update_layer_profiler(layer_idx: int, attn_metadata: FlashAttentionMetadata):
    global _LAYER_PROFILER
    if ENABLE_PROFILE:
        _LAYER_PROFILER = _MoeLayerProfiler(layer_idx, attn_metadata)
    return _LAYER_PROFILER


def clear_layer_profiler():
    global _LAYER_PROFILER
    _LAYER_PROFILER = NullProfiler()
    return _LAYER_PROFILER
