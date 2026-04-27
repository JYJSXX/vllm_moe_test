#!/usr/bin/env python3
"""
按 step × dp × layer 聚合 vLLM MoE trace，分析上下文长度不均衡导致的
计算/dispatch/TP 通信差异。
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from glob import glob
from statistics import mean
from typing import Any, Iterable


def _safe_int(x: Any) -> int | None:
    try:
        return int(x)
    except Exception:
        return None


def _safe_float(x: Any) -> float | None:
    try:
        return float(x)
    except Exception:
        return None


def _float_mean(values: list[float]) -> float:
    return mean(values) if values else 0.0


def _float_max(values: list[float]) -> float:
    return max(values) if values else 0.0


def _context_summary(context_lens: list[int | float]) -> dict[str, float]:
    vals = [float(v) for v in context_lens]
    if not vals:
        return {"sum": 0.0, "mean": 0.0, "max": 0.0}
    return {
        "sum": float(sum(vals)),
        "mean": float(sum(vals) / len(vals)),
        "max": float(max(vals)),
    }


def _write_csv(path: str, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def load_grouped_rows(
    paths: list[str],
    phases: Iterable[str],
) -> list[dict[str, Any]]:
    phases = set(phases)
    grouped: dict[tuple[str, int, int, int], list[dict[str, Any]]] = defaultdict(list)

    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue

                phase = rec.get("phase")
                if phase not in phases:
                    continue

                giter = _safe_int(rec.get("global_iter"))
                layer_idx = _safe_int(rec.get("layer_idx"))
                dp_rank = _safe_int((rec.get("parallel_state") or {}).get("dp"))
                if None in (giter, layer_idx, dp_rank):
                    continue

                grouped[(phase, giter, layer_idx, dp_rank)].append(rec)

    rows: list[dict[str, Any]] = []
    for (phase, giter, layer_idx, dp_rank), recs in sorted(grouped.items()):
        first = recs[0]
        attn = first.get("attn") or {}
        timings_per_metric: dict[str, list[float]] = defaultdict(list)
        for rec in recs:
            for metric, value in (rec.get("timings") or {}).items():
                fv = _safe_float(value)
                if fv is not None:
                    timings_per_metric[metric].append(fv)

        dp_batch = first.get("dp_batch") or {}
        ctx = _context_summary(attn.get("context_lens") or [])
        query = _context_summary(attn.get("query_lens") or [])
        tp_mean = {f"{k}_mean_ms": _float_mean(v) for k, v in timings_per_metric.items()}
        tp_max = {f"{k}_max_ms": _float_max(v) for k, v in timings_per_metric.items()}

        attention_mean = tp_mean.get("attention_mean_ms", 0.0)
        attn_tp_mean = tp_mean.get("attn_tp_comm_mean_ms", 0.0)
        tp_comm_mean = (
            attn_tp_mean
            + tp_mean.get("moe_tp_allreduce_mean_ms", 0.0)
            + tp_mean.get("moe_tp_allgather_mean_ms", 0.0)
            + tp_mean.get("shared_expert_tp_comm_mean_ms", 0.0)
        )

        row = {
            "phase": phase,
            "global_iter": giter,
            "iter": _safe_int(first.get("iter")) or -1,
            "layer_idx": layer_idx,
            "dp_rank": dp_rank,
            "tp_replicas": len(recs),
            "local_num_tokens": _safe_int(dp_batch.get("local_num_tokens")) or 0,
            "max_tokens_across_dp": _safe_int(dp_batch.get("max_tokens_across_dp"))
            or 0,
            "num_tokens_across_dp": json.dumps(
                dp_batch.get("num_tokens_across_dp") or [],
                ensure_ascii=False,
            ),
            "num_tokens": _safe_int(attn.get("num_tokens")) or 0,
            "max_query_len": _safe_int(attn.get("max_query_len")) or 0,
            "max_kv_len": _safe_int(attn.get("max_kv_len")) or 0,
            "context_sum": ctx["sum"],
            "context_mean": ctx["mean"],
            "context_max": ctx["max"],
            "query_sum": query["sum"],
            "query_mean": query["mean"],
            "query_max": query["max"],
            "attention_compute_est_mean_ms": max(attention_mean - attn_tp_mean, 0.0),
            "tp_comm_total_mean_ms": tp_comm_mean,
        }
        row.update(tp_mean)
        row.update(tp_max)
        rows.append(row)

    return rows


def build_phase_dp_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["phase"], row["dp_rank"])].append(row)

    summary: list[dict[str, Any]] = []
    for (phase, dp_rank), items in sorted(grouped.items()):
        summary.append(
            {
                "phase": phase,
                "dp_rank": dp_rank,
                "num_records": len(items),
                "local_num_tokens_mean": _float_mean(
                    [float(i["local_num_tokens"]) for i in items]
                ),
                "context_max_mean": _float_mean([float(i["context_max"]) for i in items]),
                "attention_mean_ms": _float_mean(
                    [float(i.get("attention_mean_ms", 0.0)) for i in items]
                ),
                "attention_compute_est_mean_ms": _float_mean(
                    [float(i["attention_compute_est_mean_ms"]) for i in items]
                ),
                "moe_dispatch_mean_ms": _float_mean(
                    [float(i.get("moe_dispatch_mean_ms", 0.0)) for i in items]
                ),
                "moe_compute_mean_ms": _float_mean(
                    [float(i.get("moe_compute_mean_ms", 0.0)) for i in items]
                ),
                "tp_comm_total_mean_ms": _float_mean(
                    [float(i["tp_comm_total_mean_ms"]) for i in items]
                ),
            }
        )
    return summary


def build_step_gap_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int, int], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["phase"], row["global_iter"], row["layer_idx"])].append(row)

    out: list[dict[str, Any]] = []
    metrics = [
        "attention_mean_ms",
        "attention_compute_est_mean_ms",
        "moe_dispatch_mean_ms",
        "moe_compute_mean_ms",
        "tp_comm_total_mean_ms",
        "context_max",
        "local_num_tokens",
    ]
    for (phase, giter, layer_idx), items in sorted(grouped.items()):
        if len(items) < 2:
            continue
        row: dict[str, Any] = {
            "phase": phase,
            "global_iter": giter,
            "layer_idx": layer_idx,
            "num_dp_ranks": len(items),
        }
        for metric in metrics:
            vals = [float(item.get(metric, 0.0)) for item in items]
            row[f"{metric}_min"] = min(vals)
            row[f"{metric}_max"] = max(vals)
            row[f"{metric}_gap"] = max(vals) - min(vals)
        out.append(row)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--trace_glob",
        default="traces/*.jsonl",
        help="trace jsonl 文件 glob（相对 repo 根目录）",
    )
    ap.add_argument(
        "--phases",
        default="prefill,decode",
        help="要统计的 phase，用逗号分隔（默认 prefill,decode）",
    )
    ap.add_argument(
        "--out_csv_prefix",
        default="outputs/dp_time_imbalance",
        help=(
            "输出前缀，会生成 "
            "<prefix>_detail.csv / <prefix>_phase_dp.csv / <prefix>_step_gap.csv"
        ),
    )
    ap.add_argument(
        "--out_json",
        default="",
        help="可选：把所有聚合结果写入一个 JSON 文件",
    )
    args = ap.parse_args()

    paths = sorted(glob(args.trace_glob))
    if not paths:
        raise SystemExit(f"No files matched: {args.trace_glob}")

    phases = [p.strip() for p in args.phases.split(",") if p.strip()]
    detail_rows = load_grouped_rows(paths, phases)
    if not detail_rows:
        raise SystemExit("No usable records found.")

    phase_dp_rows = build_phase_dp_summary(detail_rows)
    step_gap_rows = build_step_gap_summary(detail_rows)

    detail_fields = sorted({k for row in detail_rows for k in row.keys()})
    phase_dp_fields = sorted({k for row in phase_dp_rows for k in row.keys()})
    step_gap_fields = sorted({k for row in step_gap_rows for k in row.keys()})

    prefix = args.out_csv_prefix
    _write_csv(f"{prefix}_detail.csv", detail_rows, detail_fields)
    _write_csv(f"{prefix}_phase_dp.csv", phase_dp_rows, phase_dp_fields)
    _write_csv(f"{prefix}_step_gap.csv", step_gap_rows, step_gap_fields)

    if args.out_json:
        payload = {
            "trace_glob": args.trace_glob,
            "phases": phases,
            "detail": detail_rows,
            "phase_dp": phase_dp_rows,
            "step_gap": step_gap_rows,
        }
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
