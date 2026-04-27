#!/usr/bin/env python3
"""
Analyze per-DP context-length imbalance from vLLM MoE JSONL traces.

The script groups records from traces such as:
  traces/dp_ctx.dp0-tp0-ep0.jsonl

It reports three cost buckets:
  - compute: attention, MoE compute/gate/topk, layernorm
  - tp_comm: attention TP communication and MoE/shared-expert TP communication
  - dispatch: MoE dispatch and combine

It also writes a focused table for the three raw timing fields that are most
useful for DP context-length imbalance:
  - attention
  - attn_tp_comm
  - moe_dispatch

Outputs:
  <prefix>_focused_summary.csv
  <prefix>_step_layer_rank.csv
  <prefix>_step_layer_imbalance.csv
  <prefix>_rank_summary.csv
  <prefix>_iter_summary.csv
  <prefix>_layer_summary.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
from collections import defaultdict
from glob import glob
from typing import Any, Dict, Iterable, List, Optional, Tuple


COMPUTE_OPS = (
    "attention",
    "moe_compute",
    "moe_gate",
    "moe_topk",
    "input_layernorm",
    "post_layernorm",
)
TP_COMM_OPS = (
    "attn_tp_comm",
    "moe_tp_allgather",
    "moe_tp_allreduce",
    "shared_expert_tp_comm",
)
DISPATCH_OPS = ("moe_dispatch", "moe_combine")
FOCUS_OPS = ("attention", "attn_tp_comm", "moe_dispatch")
DEFAULT_DEDUPE_KEY = ("phase", "global_iter", "layer_idx", "iter", "dp", "tp")


def _safe_int(x: Any) -> Optional[int]:
    try:
        if x is None:
            return None
        return int(x)
    except Exception:
        return None


def _safe_float(x: Any) -> Optional[float]:
    try:
        if x is None:
            return None
        v = float(x)
        if not math.isfinite(v) or v < 0:
            return None
        return v
    except Exception:
        return None


def _pct(x: float, denom: float) -> float:
    if denom <= 0:
        return 0.0
    return 100.0 * x / denom


def _ratio(num: float, denom: float) -> float:
    if denom <= 0:
        return 0.0
    return num / denom


def _mean(total: float, count: int) -> float:
    if count <= 0:
        return 0.0
    return total / float(count)


def _pearson(xs: List[float], ys: List[float]) -> float:
    if len(xs) != len(ys) or len(xs) < 2:
        return 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    dx = [x - mx for x in xs]
    dy = [y - my for y in ys]
    denom_x = math.sqrt(sum(x * x for x in dx))
    denom_y = math.sqrt(sum(y * y for y in dy))
    denom = denom_x * denom_y
    if denom <= 0:
        return 0.0
    return sum(x * y for x, y in zip(dx, dy)) / denom


def _parse_ranks_from_path(path: str) -> Dict[str, Optional[int]]:
    base = os.path.basename(path)
    m = re.search(r"\.dp(\d+)-tp(\d+)-ep(\d+)\.jsonl$", base)
    if not m:
        return {"dp": None, "tp": None, "ep": None}
    return {
        "dp": int(m.group(1)),
        "tp": int(m.group(2)),
        "ep": int(m.group(3)),
    }


def _rank_value(rec: Dict[str, Any], path_ranks: Dict[str, Optional[int]], key: str) -> int:
    ps = rec.get("parallel_state") or {}
    value = _safe_int(ps.get(key))
    if value is not None:
        return value
    value = path_ranks.get(key)
    if value is not None:
        return value
    return -1


def _field_value(rec: Dict[str, Any], path_ranks: Dict[str, Optional[int]], field: str) -> Any:
    if field in ("dp", "tp", "ep"):
        return _rank_value(rec, path_ranks, field)
    if field == "phase":
        return rec.get("phase", "")
    if field in ("global_iter", "layer_idx", "iter"):
        return _safe_int(rec.get(field))
    return rec.get(field)


def _dedupe_tuple(
    rec: Dict[str, Any],
    path_ranks: Dict[str, Optional[int]],
    fields: Tuple[str, ...],
) -> Tuple[Any, ...]:
    return tuple(_field_value(rec, path_ranks, field) for field in fields)


def _numeric_timing(rec: Dict[str, Any], name: str) -> float:
    return _safe_float((rec.get("timings") or {}).get(name)) or 0.0


def _float_list(values: Iterable[Any]) -> List[float]:
    out: List[float] = []
    for value in values:
        fv = _safe_float(value)
        if fv is not None:
            out.append(fv)
    return out


def _attention_work(attn: Dict[str, Any], phase: str) -> float:
    query_lens = _float_list(attn.get("query_lens") or [])
    seq_lens = _float_list(attn.get("seq_lens") or [])

    # Chunk-aware attention work. For chunked prefill, seq_lens is the current
    # visible KV length for that chunk, not necessarily the whole prompt length.
    # For decode, query_lens is normally 1 and this reduces to sum(seq_lens).
    if query_lens and seq_lens and len(query_lens) == len(seq_lens):
        return sum(q * s for q, s in zip(query_lens, seq_lens))

    num_tokens = _safe_float(attn.get("num_tokens")) or 0.0
    max_kv_len = _safe_float(attn.get("max_kv_len")) or 0.0
    return num_tokens * max_kv_len


def _record_step_layer_row(
    rec: Dict[str, Any],
    *,
    dp: int,
    tp: int,
    ep: int,
    phase: str,
    giter: int,
    layer_idx: int,
) -> Dict[str, Any]:
    attn = rec.get("attn") or {}
    dp_batch = rec.get("dp_batch") or {}
    iter_idx = _safe_int(rec.get("iter"))
    query_lens = _float_list(attn.get("query_lens") or [])
    seq_lens = _float_list(attn.get("seq_lens") or [])
    context_lens = _float_list(attn.get("context_lens") or [])
    attention_s = _numeric_timing(rec, "attention")
    work = _attention_work(attn, phase)
    return {
        "phase": phase,
        "global_iter": giter,
        "iter": iter_idx if iter_idx is not None else -1,
        "layer_idx": layer_idx,
        "dp": dp,
        "tp": tp,
        "ep": ep,
        "attention_work": work,
        "attention_s": attention_s,
        "attn_tp_comm_s": _numeric_timing(rec, "attn_tp_comm"),
        "moe_dispatch_s": _numeric_timing(rec, "moe_dispatch"),
        "attention_s_per_work": _ratio(attention_s, work),
        "local_num_tokens": _safe_float(dp_batch.get("local_num_tokens")) or 0.0,
        "max_tokens_across_dp": _safe_float(dp_batch.get("max_tokens_across_dp"))
        or 0.0,
        "num_tokens": _safe_float(attn.get("num_tokens")) or 0.0,
        "max_query_len": _safe_float(attn.get("max_query_len")) or 0.0,
        "max_kv_len": _safe_float(attn.get("max_kv_len")) or 0.0,
        "query_len_sum": sum(query_lens),
        "query_len_max": max(query_lens) if query_lens else 0.0,
        "seq_len_sum": sum(seq_lens),
        "seq_len_max": max(seq_lens) if seq_lens else 0.0,
        "context_len_sum": sum(context_lens),
        "context_len_max": max(context_lens) if context_lens else 0.0,
    }


class Agg:
    def __init__(self) -> None:
        self.records = 0
        self.total_s = 0.0
        self.compute_s = 0.0
        self.tp_comm_s = 0.0
        self.dispatch_s = 0.0
        self.other_s = 0.0
        self.op_sums: Dict[str, float] = defaultdict(float)

        self.local_tokens_sum = 0.0
        self.local_tokens_count = 0
        self.local_tokens_max = 0.0
        self.max_tokens_across_dp_max = 0.0

        self.context_sum = 0.0
        self.context_count = 0
        self.context_max = 0.0
        self.seq_sum = 0.0
        self.seq_count = 0
        self.seq_max = 0.0
        self.query_sum = 0.0
        self.query_count = 0
        self.query_max = 0.0
        self.max_query_len = 0.0
        self.max_kv_len = 0.0

        self.moe_routed_tokens_sum = 0.0
        self.moe_routed_tokens_max = 0.0
        self.moe_active_experts_sum = 0.0
        self.moe_active_experts_count = 0
        self.moe_hot_expert_tokens_max = 0.0

    def add(self, rec: Dict[str, Any]) -> None:
        self.records += 1
        timings = rec.get("timings") or {}
        numeric_timings: Dict[str, float] = {}
        for op, val in timings.items():
            fv = _safe_float(val)
            if fv is None:
                continue
            numeric_timings[op] = fv
            self.op_sums[op] += fv

        total = sum(numeric_timings.values())
        compute = sum(numeric_timings.get(op, 0.0) for op in COMPUTE_OPS)
        tp_comm = sum(numeric_timings.get(op, 0.0) for op in TP_COMM_OPS)
        dispatch = sum(numeric_timings.get(op, 0.0) for op in DISPATCH_OPS)
        other = max(total - compute - tp_comm - dispatch, 0.0)

        self.total_s += total
        self.compute_s += compute
        self.tp_comm_s += tp_comm
        self.dispatch_s += dispatch
        self.other_s += other

        attn = rec.get("attn") or {}
        dp_batch = rec.get("dp_batch") or {}
        self._add_scalar(dp_batch.get("local_num_tokens"), "local_tokens")
        max_tokens = _safe_float(dp_batch.get("max_tokens_across_dp"))
        if max_tokens is not None:
            self.max_tokens_across_dp_max = max(self.max_tokens_across_dp_max, max_tokens)
        self._add_list(attn.get("context_lens") or [], "context")
        self._add_list(attn.get("seq_lens") or [], "seq")
        self._add_list(attn.get("query_lens") or [], "query")

        for field, attr in (
            ("max_query_len", "max_query_len"),
            ("max_kv_len", "max_kv_len"),
        ):
            fv = _safe_float(attn.get(field))
            if fv is not None:
                setattr(self, attr, max(getattr(self, attr), fv))

        moe = rec.get("moe") or {}
        dist = moe.get("distribution")
        if isinstance(dist, list):
            vals = [_safe_float(v) or 0.0 for v in dist]
            routed = sum(vals)
            active = sum(1 for v in vals if v > 0)
            hot = max(vals) if vals else 0.0
            self.moe_routed_tokens_sum += routed
            self.moe_routed_tokens_max = max(self.moe_routed_tokens_max, routed)
            self.moe_active_experts_sum += float(active)
            self.moe_active_experts_count += 1
            self.moe_hot_expert_tokens_max = max(self.moe_hot_expert_tokens_max, hot)

    def _add_scalar(self, value: Any, kind: str) -> None:
        fv = _safe_float(value)
        if fv is None:
            return
        if kind == "local_tokens":
            self.local_tokens_sum += fv
            self.local_tokens_count += 1
            self.local_tokens_max = max(self.local_tokens_max, fv)

    def _add_list(self, values: Iterable[Any], kind: str) -> None:
        for value in values:
            fv = _safe_float(value)
            if fv is None:
                continue
            if kind == "context":
                self.context_sum += fv
                self.context_count += 1
                self.context_max = max(self.context_max, fv)
            elif kind == "seq":
                self.seq_sum += fv
                self.seq_count += 1
                self.seq_max = max(self.seq_max, fv)
            elif kind == "query":
                self.query_sum += fv
                self.query_count += 1
                self.query_max = max(self.query_max, fv)

    def row(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "records": self.records,
            "total_s": self.total_s,
            "compute_s": self.compute_s,
            "tp_comm_s": self.tp_comm_s,
            "dispatch_s": self.dispatch_s,
            "other_s": self.other_s,
            "compute_pct": _pct(self.compute_s, self.total_s),
            "tp_comm_pct": _pct(self.tp_comm_s, self.total_s),
            "dispatch_pct": _pct(self.dispatch_s, self.total_s),
            "other_pct": _pct(self.other_s, self.total_s),
            "avg_local_num_tokens": _mean(
                self.local_tokens_sum, self.local_tokens_count
            ),
            "max_local_num_tokens": self.local_tokens_max,
            "max_tokens_across_dp": self.max_tokens_across_dp_max,
            "avg_context_len": _mean(self.context_sum, self.context_count),
            "max_context_len": self.context_max,
            "avg_seq_len": _mean(self.seq_sum, self.seq_count),
            "max_seq_len": self.seq_max,
            "avg_query_len": _mean(self.query_sum, self.query_count),
            "max_query_len": max(self.max_query_len, self.query_max),
            "max_kv_len": self.max_kv_len,
            "moe_routed_tokens_sum": self.moe_routed_tokens_sum,
            "max_moe_routed_tokens_per_record": self.moe_routed_tokens_max,
            "avg_moe_active_experts": _mean(
                self.moe_active_experts_sum, self.moe_active_experts_count
            ),
            "max_hot_expert_tokens": self.moe_hot_expert_tokens_max,
        }
        for op in COMPUTE_OPS + TP_COMM_OPS + DISPATCH_OPS:
            seconds = self.op_sums.get(op, 0.0)
            out[f"{op}_s"] = seconds
            out[f"{op}_pct"] = _pct(seconds, self.total_s)
        return out


def _read_records(
    paths: List[str],
    phases: Iterable[str],
    dedupe_fields: Tuple[str, ...],
) -> Tuple[
    Dict[Tuple[int, int, int, str], Agg],
    Dict[Tuple[int, int, int, str], Agg],
    Dict[Tuple[int, int, int, int, str], Agg],
    List[Dict[str, Any]],
    int,
    int,
]:
    phases_set = set(phases)
    rank_aggs: Dict[Tuple[int, int, int, str], Agg] = defaultdict(Agg)
    iter_aggs: Dict[Tuple[int, int, int, str], Agg] = defaultdict(Agg)
    layer_aggs: Dict[Tuple[int, int, int, int, str], Agg] = defaultdict(Agg)
    step_layer_rank_rows: List[Dict[str, Any]] = []
    seen: set[Tuple[Any, ...]] = set()
    raw_records = 0
    used_records = 0

    for path in paths:
        path_ranks = _parse_ranks_from_path(path)
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                raw_records += 1
                try:
                    rec = json.loads(line)
                except Exception:
                    continue

                phase = rec.get("phase")
                if phase not in phases_set:
                    continue

                if dedupe_fields:
                    key = _dedupe_tuple(rec, path_ranks, dedupe_fields)
                    if key in seen:
                        continue
                    seen.add(key)

                dp = _rank_value(rec, path_ranks, "dp")
                tp = _rank_value(rec, path_ranks, "tp")
                ep = _rank_value(rec, path_ranks, "ep")
                giter = _safe_int(rec.get("global_iter"))
                layer_idx = _safe_int(rec.get("layer_idx"))
                if giter is None or layer_idx is None:
                    continue

                rank_aggs[(dp, tp, ep, phase)].add(rec)
                iter_aggs[(giter, dp, tp, phase)].add(rec)
                layer_aggs[(layer_idx, dp, tp, ep, phase)].add(rec)
                step_layer_rank_rows.append(
                    _record_step_layer_row(
                        rec,
                        dp=dp,
                        tp=tp,
                        ep=ep,
                        phase=phase,
                        giter=giter,
                        layer_idx=layer_idx,
                    )
                )
                used_records += 1

    return (
        rank_aggs,
        iter_aggs,
        layer_aggs,
        step_layer_rank_rows,
        raw_records,
        used_records,
    )


def _add_identity(row: Dict[str, Any], names: Tuple[str, ...], values: Tuple[Any, ...]) -> None:
    for name, value in zip(names, values):
        row[name] = value


def _rows_from_aggs(
    aggs: Dict[Tuple[Any, ...], Agg],
    names: Tuple[str, ...],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for key, agg in sorted(aggs.items()):
        row = agg.row()
        _add_identity(row, names, key)
        rows.append(row)
    return rows


def _annotate_slowdown(
    rows: List[Dict[str, Any]],
    base_fields: Tuple[str, ...],
    compare_field: str,
) -> None:
    groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in base_fields)].append(row)

    metrics = (
        "total_s",
        "compute_s",
        "tp_comm_s",
        "dispatch_s",
        "attention_s",
        "attn_tp_comm_s",
        "moe_dispatch_s",
    )
    for items in groups.values():
        for metric in metrics:
            vals = [float(item.get(metric, 0.0)) for item in items]
            positive = [v for v in vals if v > 0]
            min_v = min(positive) if positive else 0.0
            mean_v = sum(vals) / len(vals) if vals else 0.0
            max_v = max(vals) if vals else 0.0
            for item in items:
                item[f"{metric}_slowdown_vs_min_{compare_field}"] = _ratio(
                    float(item.get(metric, 0.0)), min_v
                )
                item[f"{metric}_imbalance_max_over_mean_{compare_field}"] = _ratio(
                    max_v, mean_v
                )


def _focused_rows(rank_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    fields = (
        "phase",
        "dp",
        "tp",
        "ep",
        "records",
        "avg_local_num_tokens",
        "max_context_len",
        "max_kv_len",
        "attention_s",
        "attention_pct",
        "attention_s_slowdown_vs_min_dp",
        "attn_tp_comm_s",
        "attn_tp_comm_pct",
        "attn_tp_comm_s_slowdown_vs_min_dp",
        "moe_dispatch_s",
        "moe_dispatch_pct",
        "moe_dispatch_s_slowdown_vs_min_dp",
        "total_s",
    )
    return [{field: row.get(field, 0.0) for field in fields} for row in rank_rows]


def _with_group_ratios(
    rows: List[Dict[str, Any]],
    *,
    group_fields: Tuple[str, ...],
    metrics: Tuple[str, ...],
) -> None:
    groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in group_fields)].append(row)

    for items in groups.values():
        for metric in metrics:
            vals = [float(item.get(metric, 0.0)) for item in items]
            positive = [v for v in vals if v > 0]
            min_v = min(positive) if positive else 0.0
            max_v = max(vals) if vals else 0.0
            mean_v = sum(vals) / len(vals) if vals else 0.0
            for item in items:
                value = float(item.get(metric, 0.0))
                item[f"{metric}_vs_min_dp"] = _ratio(value, min_v)
                item[f"{metric}_group_max_over_mean"] = _ratio(max_v, mean_v)


def _step_layer_imbalance_rows(
    step_layer_rank_rows: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = defaultdict(list)
    group_fields = ("phase", "global_iter", "iter", "layer_idx", "tp")
    for row in step_layer_rank_rows:
        groups[tuple(row[field] for field in group_fields)].append(row)

    out: List[Dict[str, Any]] = []
    for key, items in sorted(groups.items()):
        if len(items) < 2:
            continue
        base = {field: value for field, value in zip(group_fields, key)}
        work_vals = [float(item.get("attention_work", 0.0)) for item in items]
        attention_vals = [float(item.get("attention_s", 0.0)) for item in items]
        attn_comm_vals = [float(item.get("attn_tp_comm_s", 0.0)) for item in items]
        dispatch_vals = [float(item.get("moe_dispatch_s", 0.0)) for item in items]
        ctx_vals = [float(item.get("context_len_max", 0.0)) for item in items]

        work_min = min(v for v in work_vals if v > 0) if any(v > 0 for v in work_vals) else 0.0
        work_max = max(work_vals) if work_vals else 0.0
        attention_min = (
            min(v for v in attention_vals if v > 0)
            if any(v > 0 for v in attention_vals)
            else 0.0
        )
        attention_max = max(attention_vals) if attention_vals else 0.0
        attn_comm_min = (
            min(v for v in attn_comm_vals if v > 0)
            if any(v > 0 for v in attn_comm_vals)
            else 0.0
        )
        attn_comm_max = max(attn_comm_vals) if attn_comm_vals else 0.0
        dispatch_min = (
            min(v for v in dispatch_vals if v > 0)
            if any(v > 0 for v in dispatch_vals)
            else 0.0
        )
        dispatch_max = max(dispatch_vals) if dispatch_vals else 0.0

        work_ratio = _ratio(work_max, work_min)
        attention_ratio = _ratio(attention_max, attention_min)
        attn_comm_ratio = _ratio(attn_comm_max, attn_comm_min)
        dispatch_ratio = _ratio(dispatch_max, dispatch_min)
        row: Dict[str, Any] = {
            **base,
            "num_dp_ranks": len({item["dp"] for item in items}),
            "attention_work_min": work_min,
            "attention_work_max": work_max,
            "attention_work_max_over_min": work_ratio,
            "attention_s_min": attention_min,
            "attention_s_max": attention_max,
            "attention_s_max_over_min": attention_ratio,
            "attention_latency_over_work_ratio": _ratio(attention_ratio, work_ratio),
            "attn_tp_comm_s_min": attn_comm_min,
            "attn_tp_comm_s_max": attn_comm_max,
            "attn_tp_comm_s_max_over_min": attn_comm_ratio,
            "moe_dispatch_s_min": dispatch_min,
            "moe_dispatch_s_max": dispatch_max,
            "moe_dispatch_s_max_over_min": dispatch_ratio,
            "context_len_max_min": min(ctx_vals) if ctx_vals else 0.0,
            "context_len_max_max": max(ctx_vals) if ctx_vals else 0.0,
            "corr_work_attention_s": _pearson(work_vals, attention_vals),
            "corr_work_attn_tp_comm_s": _pearson(work_vals, attn_comm_vals),
            "corr_work_moe_dispatch_s": _pearson(work_vals, dispatch_vals),
        }

        for metric, vals in (
            ("attention_work", work_vals),
            ("attention_s", attention_vals),
            ("attn_tp_comm_s", attn_comm_vals),
            ("moe_dispatch_s", dispatch_vals),
        ):
            max_idx = max(range(len(items)), key=lambda i: vals[i]) if vals else 0
            min_idx = min(range(len(items)), key=lambda i: vals[i]) if vals else 0
            row[f"{metric}_max_dp"] = items[max_idx]["dp"]
            row[f"{metric}_min_dp"] = items[min_idx]["dp"]
        out.append(row)
    return out


def _write_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _print_rank_report(rows: List[Dict[str, Any]]) -> None:
    print("== Rank summary ==")
    keys = sorted(rows, key=lambda r: (r["phase"], r["dp"], r["tp"], r["ep"]))
    print(
        "phase dp tp ep records attention_s attn_tp_comm_s moe_dispatch_s "
        "avg_tok max_ctx attn_slow attn_comm_slow dispatch_slow"
    )
    for row in keys:
        print(
            f"{row['phase']:7s} {row['dp']:2d} {row['tp']:2d} {row['ep']:2d} "
            f"{row['records']:7d} {row['attention_s']:11.3f} "
            f"{row['attn_tp_comm_s']:14.3f} {row['moe_dispatch_s']:14.3f} "
            f"{row['avg_local_num_tokens']:8.2f} "
            f"{row['max_context_len']:8.0f} "
            f"{row.get('attention_s_slowdown_vs_min_dp', 0.0):9.3f} "
            f"{row.get('attn_tp_comm_s_slowdown_vs_min_dp', 0.0):14.3f} "
            f"{row.get('moe_dispatch_s_slowdown_vs_min_dp', 0.0):13.3f}"
        )


def _print_correlations(rows: List[Dict[str, Any]]) -> None:
    print()
    print("== Rank-level correlations ==")
    for phase in sorted({str(row["phase"]) for row in rows}):
        phase_rows = [row for row in rows if row["phase"] == phase]
        xs_ctx = [float(row.get("max_context_len", 0.0)) for row in phase_rows]
        xs_tok = [float(row.get("avg_local_num_tokens", 0.0)) for row in phase_rows]
        for metric in ("attention_s", "attn_tp_comm_s", "moe_dispatch_s", "total_s"):
            ys = [float(row.get(metric, 0.0)) for row in phase_rows]
            print(
                f"{phase:7s} {metric:10s} "
                f"corr(max_context)={_pearson(xs_ctx, ys):7.3f} "
                f"corr(avg_tokens)={_pearson(xs_tok, ys):7.3f}"
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--trace_glob",
        default="traces/dp_ctx*.jsonl",
        help="trace jsonl file glob, relative to the current working directory",
    )
    ap.add_argument(
        "--phases",
        default="prefill,decode",
        help="comma-separated phases to include",
    )
    ap.add_argument(
        "--group_by",
        default="dp,tp,phase",
        help=(
            "compatibility option for the rank table; only dp,tp,ep,phase are "
            "accepted, and the script always keeps ep in the output"
        ),
    )
    ap.add_argument(
        "--dedupe_key",
        default=",".join(DEFAULT_DEDUPE_KEY),
        help=(
            "comma-separated dedupe fields. Use an empty string to disable. "
            "Default: phase,global_iter,layer_idx,iter,dp,tp"
        ),
    )
    ap.add_argument(
        "--out_csv_prefix",
        default="plots/dp_ctx",
        help=(
            "output prefix; writes focused/rank/iter/layer summaries plus "
            "step-layer aligned work-vs-latency CSVs"
        ),
    )
    args = ap.parse_args()

    group_by = tuple(x.strip() for x in args.group_by.split(",") if x.strip())
    allowed_group_fields = {"dp", "tp", "ep", "phase"}
    bad_group_fields = [field for field in group_by if field not in allowed_group_fields]
    if bad_group_fields:
        raise SystemExit(
            f"Unsupported --group_by fields: {bad_group_fields}. "
            "Use only dp,tp,ep,phase."
        )

    paths = sorted(glob(args.trace_glob))
    if not paths:
        raise SystemExit(f"No files matched: {args.trace_glob}")
    phases = [p.strip() for p in args.phases.split(",") if p.strip()]
    dedupe_fields = tuple(x.strip() for x in args.dedupe_key.split(",") if x.strip())

    (
        rank_aggs,
        iter_aggs,
        layer_aggs,
        step_layer_rank_rows,
        raw_records,
        used_records,
    ) = _read_records(
        paths=paths,
        phases=phases,
        dedupe_fields=dedupe_fields,
    )
    if not rank_aggs:
        raise SystemExit("No usable records found.")

    rank_rows = _rows_from_aggs(rank_aggs, ("dp", "tp", "ep", "phase"))
    iter_rows = _rows_from_aggs(iter_aggs, ("global_iter", "dp", "tp", "phase"))
    layer_rows = _rows_from_aggs(layer_aggs, ("layer_idx", "dp", "tp", "ep", "phase"))

    _annotate_slowdown(rank_rows, ("phase", "tp"), "dp")
    _annotate_slowdown(iter_rows, ("phase", "global_iter", "tp"), "dp")
    _annotate_slowdown(layer_rows, ("phase", "layer_idx", "tp"), "dp")
    _with_group_ratios(
        step_layer_rank_rows,
        group_fields=("phase", "global_iter", "iter", "layer_idx", "tp"),
        metrics=("attention_work", "attention_s", "attn_tp_comm_s", "moe_dispatch_s"),
    )
    step_layer_imbalance_rows = _step_layer_imbalance_rows(step_layer_rank_rows)

    prefix = args.out_csv_prefix
    focused_rows = _focused_rows(rank_rows)
    _write_csv(f"{prefix}_focused_summary.csv", focused_rows)
    _write_csv(f"{prefix}_step_layer_rank.csv", step_layer_rank_rows)
    _write_csv(f"{prefix}_step_layer_imbalance.csv", step_layer_imbalance_rows)
    _write_csv(f"{prefix}_rank_summary.csv", rank_rows)
    _write_csv(f"{prefix}_iter_summary.csv", iter_rows)
    _write_csv(f"{prefix}_layer_summary.csv", layer_rows)

    print(f"matched_files={len(paths)} raw_records={raw_records} used_records={used_records}")
    print(f"dedupe_key={','.join(dedupe_fields) if dedupe_fields else '(disabled)'}")
    print(f"wrote {prefix}_focused_summary.csv")
    print(f"wrote {prefix}_step_layer_rank.csv")
    print(f"wrote {prefix}_step_layer_imbalance.csv")
    print(f"wrote {prefix}_rank_summary.csv")
    print(f"wrote {prefix}_iter_summary.csv")
    print(f"wrote {prefix}_layer_summary.csv")
    print()
    _print_rank_report(rank_rows)
    _print_correlations(rank_rows)


if __name__ == "__main__":
    main()
