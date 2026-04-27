# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from types import SimpleNamespace

from vllm.forward_context import set_forward_context
from vllm.utils import profiling


class _FakeCudaEvent:
    def __init__(self, enable_timing: bool = True):
        self.enable_timing = enable_timing
        self.recorded = False

    def record(self):
        self.recorded = True

    def synchronize(self):
        pass

    def elapsed_time(self, other):
        if not self.recorded or not other.recorded:
            raise ValueError(
                "Both events must be recorded before calculating elapsed time."
            )
        return 0.0


def _patch_profiler_runtime(monkeypatch):
    monkeypatch.setattr(
        profiling, "get_dp_group", lambda: SimpleNamespace(rank_in_group=0)
    )
    monkeypatch.setattr(
        profiling, "get_tp_group", lambda: SimpleNamespace(rank_in_group=0)
    )
    monkeypatch.setattr(
        profiling, "get_ep_group", lambda: SimpleNamespace(rank_in_group=0)
    )
    monkeypatch.setattr(profiling.torch.cuda, "Event", _FakeCudaEvent)


def test_update_layer_profiler_shares_step_ids_within_forward(monkeypatch):
    _patch_profiler_runtime(monkeypatch)

    calls: list[str] = []
    counter = {"value": 100}

    def fake_consensus_iter(counter_name: str) -> int:
        calls.append(counter_name)
        value = counter["value"]
        counter["value"] += 1
        return value

    monkeypatch.setattr(profiling, "consensus_iter", fake_consensus_iter)

    meta = SimpleNamespace(max_query_len=8)

    profiling.reset_step_profilers()
    profiling.set_enable_profile(True)
    try:
        first = profiling.update_layer_profiler(0, meta)
        profiling.clear_layer_profiler()
        second = profiling.update_layer_profiler(1, meta)
    finally:
        profiling.set_enable_profile(False)
        profiling.reset_step_profilers()

    assert calls == ["global", "phase:prefill"]
    assert first.global_iter == second.global_iter == 100
    assert first.iter == second.iter == 101


def test_reset_step_profilers_allocates_new_ids_for_next_forward(monkeypatch):
    _patch_profiler_runtime(monkeypatch)

    calls: list[str] = []
    counter = {"value": 200}

    def fake_consensus_iter(counter_name: str) -> int:
        calls.append(counter_name)
        value = counter["value"]
        counter["value"] += 1
        return value

    monkeypatch.setattr(profiling, "consensus_iter", fake_consensus_iter)

    meta = SimpleNamespace(max_query_len=1)

    profiling.reset_step_profilers()
    profiling.set_enable_profile(True)
    try:
        first = profiling.update_layer_profiler(0, meta)
        profiling.reset_step_profilers()
        second = profiling.update_layer_profiler(1, meta)
    finally:
        profiling.set_enable_profile(False)
        profiling.reset_step_profilers()

    assert calls == ["global", "phase:decode", "global", "phase:decode"]
    assert first.global_iter == 200
    assert first.iter == 201
    assert second.global_iter == 202
    assert second.iter == 203


def test_set_forward_context_resets_step_profiler_state(monkeypatch):
    resets: list[str] = []
    begins: list[object] = []

    monkeypatch.setattr(
        profiling, "reset_step_profilers", lambda: resets.append("reset")
    )
    monkeypatch.setattr(
        profiling, "begin_step_profilers", lambda attn_metadata: begins.append(attn_metadata)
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


def test_profiler_dump_includes_dp_batch_metadata(monkeypatch, tmp_path):
    _patch_profiler_runtime(monkeypatch)

    monkeypatch.setattr(profiling, "PROFILER_DUMP_PREFIX", str(tmp_path / "trace"))

    monkeypatch.setattr(
        "vllm.forward_context.get_forward_context",
        lambda: SimpleNamespace(
            dp_metadata=SimpleNamespace(
                num_tokens_across_dp_cpu=profiling.torch.tensor([11, 29]),
                max_tokens_across_dp_cpu=profiling.torch.tensor(29),
            )
        ),
    )

    attn_metadata = SimpleNamespace(
        max_query_len=4,
        num_actual_tokens=11,
        max_seq_len=16,
        query_start_loc=profiling.torch.tensor([0, 4, 11]),
        seq_lens=profiling.torch.tensor([9, 16]),
    )
    profiler_obj = profiling._MoeLayerProfiler(
        layer_idx=3,
        attn_metadata=attn_metadata,
        step_ids=profiling._StepProfileIds(global_iter=7, iter=9),
    )
    profiler_obj.register_topk_ids(profiling.torch.tensor([[0, 1], [1, 0]]), 2)
    with profiler_obj.time(profiling.MoeLayerProfiledEvents.INPUT_LN):
        pass
    profiler_obj.dump()

    trace_path = tmp_path / "trace.dp0-tp0-ep0.jsonl"
    record = json.loads(trace_path.read_text().strip())
    assert record["dp_batch"] == {
        "dp_rank": 0,
        "local_num_tokens": 11,
        "num_tokens_across_dp": [11, 29],
        "max_tokens_across_dp": 29,
    }
    assert record["timings"]["input_layernorm"] == 0.0
    assert record["timings"]["attn_tp_comm"] is None
