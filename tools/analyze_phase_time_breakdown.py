#!/usr/bin/env python3
"""
分析 trace(jsonl) 中各阶段(Prefill/Decode)的时间占比。

trace 每行大致形如：
  {
    "phase": "prefill" | "decode",
    "layer_idx": 0,
    "global_iter": ...,
    "iter": ...,
    "timings": {
      "input_layernorm": ...,
      "attention": ...,
      "post_layernorm": ...,
      "moe_gate": ...,
      "moe_topk": ...,
      "moe_dispatch": ...,
      "moe_compute": ...,
      "moe_combine": ...
    }
  }

默认会对 (phase, global_iter, layer_idx, iter) 去重，避免 dp/tp/ep 多份 trace 重复计时叠加。
"""

from __future__ import annotations

import argparse
import csv
import json
from glob import glob
from typing import Dict, Iterable, List, Optional, Tuple


def _safe_int(x) -> Optional[int]:
    try:
        return int(x)
    except Exception:
        return None


def _safe_float(x) -> Optional[float]:
    try:
        v = float(x)
        if v < 0:
            return None
        return v
    except Exception:
        return None


def _sorted_keys(d: Dict[str, float]) -> List[str]:
    # 降序；相同按 key 名字
    return [k for k, _ in sorted(d.items(), key=lambda kv: (-kv[1], kv[0]))]


def _group_key(op: str) -> str:
    if op.startswith("moe_"):
        return "moe_total"
    if op in ("attention",):
        return "attention"
    if op.endswith("layernorm") or op in ("input_layernorm", "post_layernorm"):
        return "layernorm"
    return "other"


def load_time_sums(
    paths: List[str],
    phases: Iterable[str],
    dedupe: bool,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]]:
    """
    返回：
      phase_op_sums[phase][op] = sum_seconds
      phase_group_sums[phase][group] = sum_seconds
    """
    phases = set(phases)
    phase_op_sums: Dict[str, Dict[str, float]] = {p: {} for p in phases}
    phase_group_sums: Dict[str, Dict[str, float]] = {p: {} for p in phases}
    seen: set[Tuple[str, int, int, int]] = set()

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

                if dedupe:
                    giter = _safe_int(rec.get("global_iter")) or -1
                    layer_idx = _safe_int(rec.get("layer_idx")) or -1
                    it = _safe_int(rec.get("iter")) or -1
                    key = (phase, giter, layer_idx, it)
                    if key in seen:
                        continue
                    seen.add(key)

                timings = rec.get("timings") or {}
                if not isinstance(timings, dict) or not timings:
                    continue

                for op, val in timings.items():
                    v = _safe_float(val)
                    if v is None:
                        continue
                    phase_op_sums[phase][op] = phase_op_sums[phase].get(op, 0.0) + v

                    grp = _group_key(op)
                    phase_group_sums[phase][grp] = phase_group_sums[phase].get(grp, 0.0) + v

    return phase_op_sums, phase_group_sums


def _pct(x: float, denom: float) -> float:
    if denom <= 0:
        return 0.0
    return 100.0 * x / denom


def print_report(
    phase_op_sums: Dict[str, Dict[str, float]],
    phase_group_sums: Dict[str, Dict[str, float]],
) -> None:
    phases = sorted(phase_op_sums.keys())
    phase_totals = {p: sum(phase_op_sums[p].values()) for p in phases}
    total_all = sum(phase_totals.values())

    print("== Phase totals ==")
    for p in phases:
        print(
            f"- {p:7s}: {phase_totals[p]:10.3f} s  "
            f"({ _pct(phase_totals[p], total_all):6.2f}% of all)"
        )
    print(f"- {'ALL':7s}: {total_all:10.3f} s")
    print()

    print("== Group breakdown (per phase) ==")
    for p in phases:
        pt = phase_totals[p]
        print(f"[{p}] total={pt:.3f}s")
        for k in _sorted_keys(phase_group_sums[p]):
            v = phase_group_sums[p][k]
            print(f"  - {k:10s}: {v:10.3f} s  ({_pct(v, pt):6.2f}%)")
        print()

    print("== Op breakdown (per phase, top 20) ==")
    for p in phases:
        pt = phase_totals[p]
        print(f"[{p}] total={pt:.3f}s")
        keys = _sorted_keys(phase_op_sums[p])[:20]
        for k in keys:
            v = phase_op_sums[p][k]
            print(f"  - {k:16s}: {v:10.3f} s  ({_pct(v, pt):6.2f}%)")
        rest = sum(v for k, v in phase_op_sums[p].items() if k not in set(keys))
        if rest > 0:
            print(f"  - {'(rest)':16s}: {rest:10.3f} s  ({_pct(rest, pt):6.2f}%)")
        print()


def write_csv(path: str, rows: List[Dict[str, object]], fieldnames: List[str]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--trace_glob",
        default="traces/input-unbalanced-64*.jsonl",
        help="trace jsonl 文件 glob（相对 repo 根目录）",
    )
    ap.add_argument(
        "--phases",
        default="prefill,decode",
        help="要统计的 phase，用逗号分隔（默认 prefill,decode）",
    )
    ap.add_argument(
        "--no_dedupe",
        action="store_true",
        help="禁用去重（一般不建议，会把 dp/tp/ep 多份 trace 叠加）",
    )
    ap.add_argument(
        "--out_json",
        default="",
        help="可选：把汇总写到 json 文件（例如 outputs/time_breakdown.json）",
    )
    ap.add_argument(
        "--out_csv_prefix",
        default="",
        help="可选：写两份 CSV（<prefix>_phase_ops.csv, <prefix>_phase_groups.csv）",
    )
    args = ap.parse_args()

    paths = sorted(glob(args.trace_glob))
    if not paths:
        raise SystemExit(f"No files matched: {args.trace_glob}")

    phases = [p.strip() for p in args.phases.split(",") if p.strip()]
    phase_op_sums, phase_group_sums = load_time_sums(
        paths=paths, phases=phases, dedupe=(not args.no_dedupe)
    )

    print_report(phase_op_sums, phase_group_sums)

    if args.out_json:
        payload = {
            "trace_glob": args.trace_glob,
            "dedupe": (not args.no_dedupe),
            "phase_op_sums_s": phase_op_sums,
            "phase_group_sums_s": phase_group_sums,
            "phase_totals_s": {p: sum(phase_op_sums[p].values()) for p in phase_op_sums},
        }
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True)

    if args.out_csv_prefix:
        # ops
        ops_rows: List[Dict[str, object]] = []
        for phase, d in phase_op_sums.items():
            total = sum(d.values())
            for op, v in d.items():
                ops_rows.append(
                    {
                        "phase": phase,
                        "op": op,
                        "seconds": v,
                        "pct_of_phase": _pct(v, total),
                    }
                )
        write_csv(
            f"{args.out_csv_prefix}_phase_ops.csv",
            rows=ops_rows,
            fieldnames=["phase", "op", "seconds", "pct_of_phase"],
        )

        # groups
        grp_rows: List[Dict[str, object]] = []
        for phase, d in phase_group_sums.items():
            total = sum(phase_op_sums[phase].values())
            for grp, v in d.items():
                grp_rows.append(
                    {
                        "phase": phase,
                        "group": grp,
                        "seconds": v,
                        "pct_of_phase": _pct(v, total),
                    }
                )
        write_csv(
            f"{args.out_csv_prefix}_phase_groups.csv",
            rows=grp_rows,
            fieldnames=["phase", "group", "seconds", "pct_of_phase"],
        )


if __name__ == "__main__":
    main()

