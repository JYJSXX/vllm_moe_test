# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import contextlib
import enum
from collections.abc import Callable
from functools import wraps
from typing import Any, Protocol

import torch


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


def set_enable_profile(enabled: bool):
    global ENABLE_PROFILE, _ACTIVE_PROFILE_LAYER_IDX, _NEXT_PROFILE_LAYER_OFFSET
    ENABLE_PROFILE = enabled
    if not enabled:
        reset_step_profilers()
        _KNOWN_PROFILE_LAYER_INDICES.clear()
        _ACTIVE_PROFILE_LAYER_IDX = None
        _NEXT_PROFILE_LAYER_OFFSET = 0


class MoeLayerProfiledEvents(enum.StrEnum):
    ATTENTION = "attn_compute"
    TP_COMM = "tp_comm"
    MOE_DISPATCH = "moe_dispatch"


class LayerProfiler(Protocol):
    def time(
        self, event: MoeLayerProfiledEvents
    ) -> contextlib.AbstractContextManager: ...


_TORCH_PROFILE_EVENT_NAMES: dict[MoeLayerProfiledEvents, str] = {
    MoeLayerProfiledEvents.ATTENTION: "vllm.attn_compute",
    MoeLayerProfiledEvents.TP_COMM: "vllm.tp_comm",
    MoeLayerProfiledEvents.MOE_DISPATCH: "vllm.moe.dispatch",
}


def annotate_torch_profile(name: str):
    return torch.profiler.record_function(name)


class TorchLayerProfiler:
    @contextlib.contextmanager
    def time(self, event: MoeLayerProfiledEvents):
        with annotate_torch_profile(_TORCH_PROFILE_EVENT_NAMES[event]):
            yield


class NullProfiler:
    def __init__(self, *args: Any, **kwargs: Any):
        pass

    @contextlib.contextmanager
    def time(self, *args: Any, **kwargs: Any):
        yield


_NULL_PROFILER = NullProfiler()
_TORCH_LAYER_PROFILER = TorchLayerProfiler()
_LAYER_PROFILER: LayerProfiler = _NULL_PROFILER
_KNOWN_PROFILE_LAYER_INDICES: set[int] = set()
_ACTIVE_PROFILE_LAYER_IDX: int | None = None
_NEXT_PROFILE_LAYER_OFFSET: int = 0


def begin_step_profilers(attn_metadata: Any):
    global _ACTIVE_PROFILE_LAYER_IDX, _NEXT_PROFILE_LAYER_OFFSET
    if not ENABLE_PROFILE or not _KNOWN_PROFILE_LAYER_INDICES:
        _ACTIVE_PROFILE_LAYER_IDX = None
        return

    layer_indices = sorted(_KNOWN_PROFILE_LAYER_INDICES)
    _ACTIVE_PROFILE_LAYER_IDX = layer_indices[
        _NEXT_PROFILE_LAYER_OFFSET % len(layer_indices)
    ]
    _NEXT_PROFILE_LAYER_OFFSET += 1


def reset_step_profilers():
    global _LAYER_PROFILER, _ACTIVE_PROFILE_LAYER_IDX
    _LAYER_PROFILER = _NULL_PROFILER
    _ACTIVE_PROFILE_LAYER_IDX = None


def get_layer_profiler():
    return _LAYER_PROFILER


def update_layer_profiler(layer_idx: int, attn_metadata: Any):
    global _LAYER_PROFILER, _ACTIVE_PROFILE_LAYER_IDX, _NEXT_PROFILE_LAYER_OFFSET
    _KNOWN_PROFILE_LAYER_INDICES.add(layer_idx)
    if not ENABLE_PROFILE:
        _LAYER_PROFILER = _NULL_PROFILER
        return _LAYER_PROFILER

    if _ACTIVE_PROFILE_LAYER_IDX is None:
        _ACTIVE_PROFILE_LAYER_IDX = layer_idx
        _NEXT_PROFILE_LAYER_OFFSET += 1

    _LAYER_PROFILER = (
        _TORCH_LAYER_PROFILER
        if layer_idx == _ACTIVE_PROFILE_LAYER_IDX
        else _NULL_PROFILER
    )
    return _LAYER_PROFILER


def clear_layer_profiler():
    global _LAYER_PROFILER
    _LAYER_PROFILER = _NULL_PROFILER
    return _LAYER_PROFILER
