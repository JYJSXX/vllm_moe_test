# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import contextlib
from types import SimpleNamespace

from vllm.forward_context import set_forward_context
from vllm.utils import profiling


@contextlib.contextmanager
def _fake_record_function(name: str, calls: list[str]):
    calls.append(f"enter:{name}")
    try:
        yield
    finally:
        calls.append(f"exit:{name}")


def test_enabled_layer_profiler_records_torch_ranges(monkeypatch):
    calls: list[str] = []

    monkeypatch.setattr(
        profiling,
        "annotate_torch_profile",
        lambda name: _fake_record_function(name, calls),
    )

    profiling.set_enable_profile(True)
    try:
        profiler_obj = profiling.update_layer_profiler(0, object())
        with profiler_obj.time(profiling.MoeLayerProfiledEvents.ATTENTION):
            calls.append("body")
    finally:
        profiling.set_enable_profile(False)
        profiling.reset_step_profilers()

    assert calls == ["enter:vllm.attn_compute", "body", "exit:vllm.attn_compute"]


def test_disabled_layer_profiler_is_noop(monkeypatch):
    calls: list[str] = []

    monkeypatch.setattr(
        profiling,
        "annotate_torch_profile",
        lambda name: _fake_record_function(name, calls),
    )

    profiling.set_enable_profile(False)
    profiler_obj = profiling.update_layer_profiler(0, object())
    with profiler_obj.time(profiling.MoeLayerProfiledEvents.MOE_DISPATCH):
        calls.append("body")

    assert calls == ["body"]


def test_layer_profiler_selects_one_layer_per_step():
    profiling.set_enable_profile(False)
    profiling.set_enable_profile(True)
    try:
        profiling.reset_step_profilers()
        profiling.begin_step_profilers({})
        assert (
            profiling.update_layer_profiler(0, object())
            is profiling._TORCH_LAYER_PROFILER
        )
        assert profiling.update_layer_profiler(1, object()) is profiling._NULL_PROFILER
        assert profiling.update_layer_profiler(2, object()) is profiling._NULL_PROFILER

        profiling.reset_step_profilers()
        profiling.begin_step_profilers({})
        assert profiling.update_layer_profiler(0, object()) is profiling._NULL_PROFILER
        assert (
            profiling.update_layer_profiler(1, object())
            is profiling._TORCH_LAYER_PROFILER
        )
        assert profiling.update_layer_profiler(2, object()) is profiling._NULL_PROFILER

        profiling.reset_step_profilers()
        profiling.begin_step_profilers({})
        assert profiling.update_layer_profiler(0, object()) is profiling._NULL_PROFILER
        assert profiling.update_layer_profiler(1, object()) is profiling._NULL_PROFILER
        assert (
            profiling.update_layer_profiler(2, object())
            is profiling._TORCH_LAYER_PROFILER
        )
    finally:
        profiling.set_enable_profile(False)


def test_profiled_events_are_limited_to_requested_torch_ranges():
    assert set(profiling.MoeLayerProfiledEvents) == {
        profiling.MoeLayerProfiledEvents.ATTENTION,
        profiling.MoeLayerProfiledEvents.TP_COMM,
        profiling.MoeLayerProfiledEvents.MOE_DISPATCH,
    }
    assert profiling._TORCH_PROFILE_EVENT_NAMES == {
        profiling.MoeLayerProfiledEvents.ATTENTION: "vllm.attn_compute",
        profiling.MoeLayerProfiledEvents.TP_COMM: "vllm.tp_comm",
        profiling.MoeLayerProfiledEvents.MOE_DISPATCH: "vllm.moe.dispatch",
    }


def test_set_forward_context_resets_step_profiler_state(monkeypatch):
    resets: list[str] = []
    begins: list[object] = []

    monkeypatch.setattr(
        profiling, "reset_step_profilers", lambda: resets.append("reset")
    )
    monkeypatch.setattr(
        profiling,
        "begin_step_profilers",
        lambda attn_metadata: begins.append(attn_metadata),
    )

    vllm_config = SimpleNamespace(
        compilation_config=SimpleNamespace(
            fast_moe_cold_start=False,
            static_all_moe_layers=None,
            static_forward_context={},
        ),
        parallel_config=SimpleNamespace(data_parallel_size=1, is_moe_model=False),
    )

    with set_forward_context(attn_metadata=None, vllm_config=vllm_config):
        pass

    assert resets == ["reset"]
    assert begins == [None]
