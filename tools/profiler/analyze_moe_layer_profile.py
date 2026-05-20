#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Analyze vLLM per-layer MoE profiling ranges in merged torch traces.

This script consumes Chrome-trace JSON files produced by PyTorch/vLLM and merged
by tools/profiler/merge_gpu_traces.py (for example ``merge_res_prefill.json`` or
``merge_res_decode.json``).  It looks for the record_function ranges defined in
``vllm/utils/profiling.py``:

* ``vllm.attn_compute``  -> attention compute
* ``vllm.tp_comm``       -> tensor-parallel communication
* ``vllm.moe.dispatch``  -> MoE dispatch

Important: profiling.py records every profiled layer in every forward
iteration/step.  The trace ranges do not store the layer index explicitly, so
this script reconstructs the layer from the order of CPU ``vllm.attn_compute``
anchors:

    iter_idx  = iter_offset + (profiled_ordinal // num_layers)
    layer_idx = first_layer + (profiled_ordinal % num_layers)

For example, with 20 layers, ordinals 0..19 are iter 0 / layers 0..19, ordinals
20..39 are iter 1 / layers 0..19, and so on.

If the trace contains exactly one full forward iteration, ``--num-layers`` can
be omitted and is inferred from the number of CPU ``vllm.attn_compute`` anchors
per rank/source.  If it contains multiple iterations, pass ``--num-layers``
explicitly.
"""

from __future__ import annotations

import argparse
import ast
import csv
import glob
import json
import math
import os
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

# Fallback values matching vllm/utils/profiling.py.  The script will try to read
# the local profiling.py first so new events are picked up automatically.
DEFAULT_PROFILE_EVENTS: dict[str, str] = {
    "vllm.attn_compute": "attn_compute",
    "vllm.tp_comm": "tp_comm",
    "vllm.moe.dispatch": "moe_dispatch",
}
ATTN_EVENT_NAME = "vllm.attn_compute"


@dataclass
class Interval:
    start_us: float
    end_us: float

    @property
    def dur_us(self) -> float:
        return max(0.0, self.end_us - self.start_us)


@dataclass
class LogicalEvent:
    source_key: tuple[Any, ...]
    source_label: str
    source_file: str
    role: Any
    dp: Any
    pp: Any
    tp: Any
    dcp: Any
    ep: Any
    rank: Any
    name: str
    op: str
    external_id: Any
    cpu_intervals: list[Interval] = field(default_factory=list)
    gpu_intervals: list[Interval] = field(default_factory=list)
    raw_count: int = 0

    def assignment_ts(self) -> float:
        intervals = self.cpu_intervals or self.gpu_intervals
        if not intervals:
            return math.inf
        return min(i.start_us for i in intervals)

    def intervals_for(self, timeline: str) -> list[Interval]:
        if timeline == "cpu":
            return self.cpu_intervals
        if timeline == "gpu":
            return self.gpu_intervals or self.cpu_intervals
        if timeline == "both":
            return self.cpu_intervals + self.gpu_intervals
        raise ValueError(f"unknown timeline: {timeline}")


@dataclass
class GroupResult:
    trace_file: str
    source_label: str
    source_file: str
    role: Any
    dp: Any
    pp: Any
    tp: Any
    dcp: Any
    ep: Any
    rank: Any
    profiled_ordinal: int
    iter_idx: int
    cycle_idx: int
    layer_idx: int
    raw_events: int
    logical_events: int
    wall_us: float
    op_us: dict[str, float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Analyze vLLM profiling.py ranges in merge_res_*.json and report "
            "per iteration / layer operator cost percentages."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "traces",
        nargs="*",
        default=["merge_res_*.json"],
        help="Trace JSON files or glob patterns.",
    )
    parser.add_argument(
        "--profiling-py",
        default="vllm/utils/profiling.py",
        help="Path to profiling.py used to discover vLLM record_function names.",
    )
    parser.add_argument(
        "--num-layers",
        type=int,
        default=None,
        help=(
            "Number of profiled layers per forward step for each source. If "
            "omitted, infer from the number of CPU attn_compute anchors per "
            "source; pass explicitly when traces span multiple steps."
        ),
    )
    parser.add_argument(
        "--first-layer",
        type=int,
        default=0,
        help="Layer index assigned to profiled ordinal 0.",
    )
    parser.add_argument(
        "--iter-offset",
        type=int,
        default=0,
        help="Iteration index assigned to profiled ordinal 0.",
    )
    parser.add_argument(
        "--step-offset",
        dest="iter_offset",
        type=int,
        help="Deprecated alias for --iter-offset.",
    )
    parser.add_argument(
        "--timeline",
        choices=("gpu", "cpu", "both"),
        default="gpu",
        help=(
            "Which intervals to charge. gpu uses GPU/NVTX ranges when present "
            "and falls back to CPU ranges (useful for moe.dispatch, which is "
            "CPU-only in current traces)."
        ),
    )
    parser.add_argument(
        "--percent-base",
        choices=("profiled", "wall"),
        default="profiled",
        help=(
            "Denominator for pct columns: sum of profiled operator durations, "
            "or wall time from first selected interval start to last end in the "
            "profiled iteration group."
        ),
    )
    parser.add_argument(
        "--aggregate",
        choices=("none", "mean-by-layer", "sum-by-layer"),
        default="none",
        help="Optionally aggregate repeated cycles for each source/layer.",
    )
    parser.add_argument(
        "--output",
        "-o",
        default="layer_step_profile.csv",
        help=(
            "CSV output path. Use '-' to write CSV to stdout. "
            "Default writes layer_step_profile.csv in the current directory."
        ),
    )
    parser.add_argument(
        "--summary-output",
        default=None,
        help="Optional JSON summary output path.",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=0,
        help="When printing to stdout, limit rows per trace/source (0 means all).",
    )
    parser.add_argument(
        "--source-regex",
        default=None,
        help="Only analyze source_file paths matching this regex.",
    )
    parser.add_argument(
        "--strict-num-layers",
        action="store_true",
        help="Fail if a source has an incomplete final step modulo num_layers.",
    )
    return parser.parse_args()


def expand_trace_paths(patterns: Iterable[str]) -> list[Path]:
    paths: list[Path] = []
    for pattern in patterns:
        matches = sorted(glob.glob(pattern))
        if matches:
            paths.extend(Path(m) for m in matches)
        else:
            paths.append(Path(pattern))
    # Keep order but remove duplicates.
    seen: set[Path] = set()
    unique: list[Path] = []
    for p in paths:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            unique.append(p)
    return unique


def load_profile_events(profiling_py: str | os.PathLike[str]) -> dict[str, str]:
    """Read profiling.py and return trace event name -> short op name.

    We avoid importing vLLM because importing the full package can require CUDA
    libraries or optional dependencies.  Instead, parse the enum values and the
    _TORCH_PROFILE_EVENT_NAMES literal from the AST.
    """
    path = Path(profiling_py)
    if not path.exists():
        print(
            f"[warn] {path} not found; using fallback profiling event names",
            file=sys.stderr,
        )
        return dict(DEFAULT_PROFILE_EVENTS)

    try:
        tree = ast.parse(path.read_text())
    except Exception as exc:  # pragma: no cover - defensive fallback
        print(f"[warn] failed to parse {path}: {exc}; using fallback", file=sys.stderr)
        return dict(DEFAULT_PROFILE_EVENTS)

    enum_values: dict[str, str] = {}
    trace_names: dict[str, str] = {}

    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "MoeLayerProfiledEvents":
            for stmt in node.body:
                if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                    target = stmt.targets[0]
                    if isinstance(target, ast.Name) and isinstance(stmt.value, ast.Constant):
                        enum_values[target.id] = str(stmt.value.value)

    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if not any(isinstance(t, ast.Name) and t.id == "_TORCH_PROFILE_EVENT_NAMES" for t in node.targets):
            continue
        if not isinstance(node.value, ast.Dict):
            continue
        for key, val in zip(node.value.keys, node.value.values):
            if not isinstance(val, ast.Constant):
                continue
            event_name = str(val.value)
            short_name = None
            # MoeLayerProfiledEvents.ATTENTION -> enum value "attn_compute".
            if isinstance(key, ast.Attribute):
                short_name = enum_values.get(key.attr)
            if short_name is None:
                short_name = event_name.removeprefix("vllm.").replace(".", "_")
            trace_names[event_name] = short_name

    if ATTN_EVENT_NAME not in trace_names:
        # The grouping logic needs attention as the per-layer anchor.
        trace_names.update(DEFAULT_PROFILE_EVENTS)
    return trace_names or dict(DEFAULT_PROFILE_EVENTS)


def get_arg(event: dict[str, Any], key: str) -> Any:
    args = event.get("args")
    return args.get(key) if isinstance(args, dict) else None


SOURCE_KEY_FIELDS = ("source_file", "role", "dp", "pp", "tp", "dcp", "ep", "rank")


def source_key_from_args(args: dict[str, Any]) -> tuple[Any, ...]:
    return (
        args.get("source_file"),
        args.get("role"),
        args.get("dp"),
        args.get("pp"),
        args.get("tp"),
        args.get("dcp"),
        args.get("ep"),
        args.get("rank"),
    )


def source_key_from_event(
    event: dict[str, Any],
    pid_source_keys: dict[Any, tuple[Any, ...]] | None = None,
) -> tuple[Any, ...]:
    args = event.get("args") if isinstance(event.get("args"), dict) else {}
    if args.get("source_file") is not None:
        return source_key_from_args(args)
    if pid_source_keys is not None:
        source_key = pid_source_keys.get(event.get("pid"))
        if source_key is not None:
            return source_key
    return source_key_from_args(args)


def source_label_from_key(key: tuple[Any, ...]) -> str:
    source_file, role, dp, pp, tp, dcp, ep, rank = key
    base = os.path.basename(str(source_file)) if source_file else "<unknown>"
    dims = []
    for name, value in (
        ("role", role),
        ("dp", dp),
        ("pp", pp),
        ("tp", tp),
        ("dcp", dcp),
        ("ep", ep),
        ("rank", rank),
    ):
        if value is not None:
            dims.append(f"{name}={value}")
    return f"{base} ({', '.join(dims)})" if dims else base


def build_gpu_pid_set(events: list[dict[str, Any]]) -> set[Any]:
    """Infer which Chrome-trace pids correspond to GPU streams."""
    gpu_pids: set[Any] = set()
    for e in events:
        if e.get("ph") != "M":
            continue
        pid = e.get("pid")
        args = e.get("args") if isinstance(e.get("args"), dict) else {}
        name = e.get("name")
        label = str(args.get("labels") or args.get("name") or "")
        if name == "process_labels" and re.search(r"\bGPU\s+\d+\b", label):
            gpu_pids.add(pid)
        elif name == "thread_name" and label.lower().startswith("stream"):
            gpu_pids.add(pid)
    return gpu_pids


def build_pid_source_key_map(events: list[dict[str, Any]]) -> dict[Any, tuple[Any, ...]]:
    """Map synthetic pids to source metadata from merged trace process events."""
    pid_source_keys: dict[Any, tuple[Any, ...]] = {}
    for event in events:
        if event.get("ph") != "M" or event.get("name") != "process_name":
            continue
        pid = event.get("pid")
        args = event.get("args") if isinstance(event.get("args"), dict) else {}
        if args.get("source_file") is None:
            continue
        pid_source_keys[pid] = source_key_from_args(args)
    return pid_source_keys


def event_interval(event: dict[str, Any]) -> Interval | None:
    try:
        start = float(event["ts"])
        dur = float(event.get("dur", 0.0))
    except (KeyError, TypeError, ValueError):
        return None
    if dur < 0:
        return None
    # PyTorch Chrome traces use microseconds for ts/dur, even when displayTimeUnit
    # is milliseconds.  Keep internal units as microseconds.
    return Interval(start, start + dur)


def merge_intervals(intervals: Iterable[Interval]) -> list[Interval]:
    sorted_intervals = sorted(
        (i for i in intervals if i.end_us >= i.start_us), key=lambda i: i.start_us
    )
    merged: list[Interval] = []
    for interval in sorted_intervals:
        if not merged or interval.start_us > merged[-1].end_us:
            merged.append(Interval(interval.start_us, interval.end_us))
        else:
            merged[-1].end_us = max(merged[-1].end_us, interval.end_us)
    return merged


def interval_union_us(intervals: Iterable[Interval]) -> float:
    return sum(i.dur_us for i in merge_intervals(intervals))


def read_logical_events(
    trace_path: Path,
    profile_events: dict[str, str],
    source_regex: re.Pattern[str] | None,
) -> dict[tuple[Any, ...], list[LogicalEvent]]:
    with trace_path.open() as f:
        trace = json.load(f)
    events = trace.get("traceEvents", [])
    if not isinstance(events, list):
        raise ValueError(f"{trace_path}: traceEvents is not a list")

    gpu_pids = build_gpu_pid_set(events)
    pid_source_keys = build_pid_source_key_map(events)
    logical: dict[tuple[Any, ...], LogicalEvent] = {}
    fallback_counter = 0

    for event in events:
        if event.get("ph") != "X":
            continue
        name = event.get("name")
        if name not in profile_events:
            continue
        skey = source_key_from_event(event, pid_source_keys)
        source_file = str(skey[0] or "")
        if source_regex is not None and not source_regex.search(source_file):
            continue
        interval = event_interval(event)
        if interval is None:
            continue

        external_id = get_arg(event, "External id")
        if external_id is None:
            # record_function normally has External id.  Keep no-id events rather
            # than dropping them, but do not accidentally merge unrelated ranges.
            fallback_counter += 1
            external_id = f"no_external_id_{fallback_counter}"
        lkey = skey + (name, external_id)
        if lkey not in logical:
            logical[lkey] = LogicalEvent(
                source_key=skey,
                source_label=source_label_from_key(skey),
                source_file=str(skey[0] or ""),
                role=skey[1],
                dp=skey[2],
                pp=skey[3],
                tp=skey[4],
                dcp=skey[5],
                ep=skey[6],
                rank=skey[7],
                name=str(name),
                op=profile_events[str(name)],
                external_id=external_id,
            )
        le = logical[lkey]
        le.raw_count += 1
        if event.get("pid") in gpu_pids:
            le.gpu_intervals.append(interval)
        else:
            le.cpu_intervals.append(interval)

    by_source: dict[tuple[Any, ...], list[LogicalEvent]] = defaultdict(list)
    for le in logical.values():
        by_source[le.source_key].append(le)
    for source_events in by_source.values():
        source_events.sort(key=lambda le: (le.assignment_ts(), le.name, str(le.external_id)))
    return by_source


def infer_num_layers(
    by_source: dict[tuple[Any, ...], list[LogicalEvent]],
    explicit_num_layers: int | None,
) -> int:
    if explicit_num_layers is not None:
        if explicit_num_layers <= 0:
            raise ValueError("--num-layers must be > 0")
        return explicit_num_layers

    counts = []
    for events in by_source.values():
        anchors = [le for le in events if le.name == ATTN_EVENT_NAME and le.cpu_intervals]
        if anchors:
            counts.append(len(anchors))
    if not counts:
        raise ValueError(
            f"cannot infer --num-layers: no CPU {ATTN_EVENT_NAME!r} anchors found"
        )
    inferred = max(set(counts), key=lambda c: (counts.count(c), c))
    print(
        f"[warn] --num-layers omitted; inferred num_layers={inferred} from "
        f"per-source CPU {ATTN_EVENT_NAME} counts {sorted(set(counts))}. "
        "If your trace spans multiple forward steps, pass --num-layers explicitly.",
        file=sys.stderr,
    )
    return inferred


def analyze_trace(
    trace_path: Path,
    profile_events: dict[str, str],
    args: argparse.Namespace,
) -> list[GroupResult]:
    source_regex = re.compile(args.source_regex) if args.source_regex else None
    by_source = read_logical_events(trace_path, profile_events, source_regex)
    num_layers = infer_num_layers(by_source, args.num_layers)

    results: list[GroupResult] = []
    for skey, events in sorted(by_source.items(), key=lambda item: source_label_from_key(item[0])):
        anchors = [le for le in events if le.name == ATTN_EVENT_NAME and le.cpu_intervals]
        anchors.sort(key=lambda le: le.assignment_ts())
        if not anchors:
            print(
                f"[warn] {trace_path}: source {source_label_from_key(skey)} has no "
                f"CPU {ATTN_EVENT_NAME} anchors; skipped",
                file=sys.stderr,
            )
            continue
        if args.strict_num_layers and len(anchors) % num_layers != 0:
            raise ValueError(
                f"{trace_path}: source {source_label_from_key(skey)} has "
                f"{len(anchors)} anchors, not divisible by num_layers={num_layers}"
            )
        elif len(anchors) % num_layers != 0:
            print(
                f"[warn] {trace_path}: source {source_label_from_key(skey)} has "
                f"{len(anchors)} anchors, not divisible by num_layers={num_layers}; "
                "the final step has partial layer ids",
                file=sys.stderr,
            )

        anchor_starts = [a.assignment_ts() for a in anchors]
        next_starts = anchor_starts[1:] + [math.inf]

        grouped: list[list[LogicalEvent]] = [[] for _ in anchors]
        anchor_idx = 0
        for le in events:
            ts = le.assignment_ts()
            if ts is math.inf:
                continue
            while anchor_idx + 1 < len(anchors) and ts >= next_starts[anchor_idx]:
                anchor_idx += 1
            if ts >= anchor_starts[anchor_idx]:
                grouped[anchor_idx].append(le)

        for ordinal, group_events in enumerate(grouped):
            op_intervals: dict[str, list[Interval]] = {op: [] for op in profile_events.values()}
            raw_count = 0
            selected_intervals: list[Interval] = []
            for le in group_events:
                intervals = le.intervals_for(args.timeline)
                if not intervals:
                    continue
                raw_count += le.raw_count
                op_intervals[le.op].extend(intervals)
                selected_intervals.extend(intervals)

            op_us = {
                op: interval_union_us(intervals)
                for op, intervals in op_intervals.items()
            }
            wall_us = 0.0
            if selected_intervals:
                wall_us = max(i.end_us for i in selected_intervals) - min(
                    i.start_us for i in selected_intervals
                )

            source_file, role, dp, pp, tp, dcp, ep, rank = skey
            results.append(
                GroupResult(
                    trace_file=str(trace_path),
                    source_label=source_label_from_key(skey),
                    source_file=str(source_file or ""),
                    role=role,
                    dp=dp,
                    pp=pp,
                    tp=tp,
                    dcp=dcp,
                    ep=ep,
                    rank=rank,
                    profiled_ordinal=ordinal,
                    iter_idx=args.iter_offset + ordinal // num_layers,
                    cycle_idx=ordinal // num_layers,
                    layer_idx=args.first_layer + ordinal % num_layers,
                    raw_events=raw_count,
                    logical_events=len(group_events),
                    wall_us=wall_us,
                    op_us=op_us,
                )
            )
    if args.aggregate != "none":
        return aggregate_results(results, args.aggregate, list(profile_events.values()))
    return results


def aggregate_results(
    results: list[GroupResult], aggregate: str, ops: list[str]
) -> list[GroupResult]:
    buckets: dict[tuple[Any, ...], list[GroupResult]] = defaultdict(list)
    for r in results:
        key = (
            r.trace_file,
            r.source_label,
            r.source_file,
            r.role,
            r.dp,
            r.pp,
            r.tp,
            r.dcp,
            r.ep,
            r.rank,
            r.layer_idx,
        )
        buckets[key].append(r)

    out: list[GroupResult] = []
    for key, rows in sorted(buckets.items(), key=lambda kv: (kv[0][1], kv[0][-1])):
        n = len(rows)
        divisor = n if aggregate == "mean-by-layer" else 1
        trace_file, source_label, source_file, role, dp, pp, tp, dcp, ep, rank, layer_idx = key
        out.append(
            GroupResult(
                trace_file=trace_file,
                source_label=source_label,
                source_file=source_file,
                role=role,
                dp=dp,
                pp=pp,
                tp=tp,
                dcp=dcp,
                ep=ep,
                rank=rank,
                profiled_ordinal=-1,
                iter_idx=-1,
                cycle_idx=-1,
                layer_idx=int(layer_idx),
                raw_events=sum(r.raw_events for r in rows),
                logical_events=sum(r.logical_events for r in rows),
                wall_us=sum(r.wall_us for r in rows) / divisor,
                op_us={op: sum(r.op_us.get(op, 0.0) for r in rows) / divisor for op in ops},
            )
        )
    return out


def row_dict(r: GroupResult, ops: list[str], percent_base: str) -> dict[str, Any]:
    profiled_total_us = sum(r.op_us.get(op, 0.0) for op in ops)
    denom = profiled_total_us if percent_base == "profiled" else r.wall_us
    base = {
        "trace": os.path.basename(r.trace_file),
        "source": r.source_label,
        "role": r.role,
        "dp": r.dp,
        "pp": r.pp,
        "tp": r.tp,
        "dcp": r.dcp,
        "ep": r.ep,
        "rank": r.rank,
        "iter": r.iter_idx,
        "layer": r.layer_idx,
        "cycle": r.cycle_idx,
        "profiled_ordinal": r.profiled_ordinal,
        "wall_ms": r.wall_us / 1000.0,
        "profiled_total_ms": profiled_total_us / 1000.0,
        "raw_events": r.raw_events,
        "logical_events": r.logical_events,
    }
    for op in ops:
        us = r.op_us.get(op, 0.0)
        base[f"{op}_ms"] = us / 1000.0
        base[f"{op}_pct"] = (us / denom * 100.0) if denom > 0 else 0.0
    return base


def write_csv(path: str | os.PathLike[str], rows: list[dict[str, Any]]) -> None:
    if not rows:
        print("[warn] no rows to write", file=sys.stderr)
        return
    fieldnames = list(rows[0].keys())
    if str(path) == "-":
        writer = csv.DictWriter(sys.stdout, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
        return
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_summary(path: str | os.PathLike[str], rows: list[dict[str, Any]], ops: list[str]) -> None:
    summary: dict[str, Any] = {"ops": ops, "rows": rows}
    with Path(path).open("w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)


def fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def print_markdown(rows: list[dict[str, Any]], ops: list[str], top: int) -> None:
    if not rows:
        print("No profiling rows found.")
        return
    columns = [
        "trace",
        "source",
        "iter",
        "layer",
        "cycle",
        "wall_ms",
        "profiled_total_ms",
    ]
    for op in ops:
        columns += [f"{op}_ms", f"{op}_pct"]

    # Keep stdout readable.  --output CSV is the recommended full-detail format.
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["trace"]), str(row["source"]))].append(row)

    for (trace, source), group_rows in grouped.items():
        shown = group_rows[:top] if top and top > 0 else group_rows
        print(f"\n### {trace} / {source}")
        if top and len(group_rows) > top:
            print(f"showing first {top} of {len(group_rows)} rows")
        print("| " + " | ".join(columns) + " |")
        print("| " + " | ".join("---" for _ in columns) + " |")
        for row in shown:
            print("| " + " | ".join(fmt(row.get(c, "")) for c in columns) + " |")


def main() -> int:
    args = parse_args()
    trace_paths = expand_trace_paths(args.traces)
    missing = [p for p in trace_paths if not p.exists()]
    if missing:
        for p in missing:
            print(f"[error] trace not found: {p}", file=sys.stderr)
        return 2

    profile_events = load_profile_events(args.profiling_py)
    ops = list(dict.fromkeys(profile_events.values()))
    print(
        "[info] profiling events: "
        + ", ".join(f"{name}->{op}" for name, op in profile_events.items()),
        file=sys.stderr,
    )

    all_results: list[GroupResult] = []
    for path in trace_paths:
        print(f"[info] analyzing {path}", file=sys.stderr)
        all_results.extend(analyze_trace(path, profile_events, args))

    rows = [row_dict(r, ops, args.percent_base) for r in all_results]
    write_csv(args.output, rows)
    if args.output != "-":
        print(f"[info] wrote CSV: {args.output}", file=sys.stderr)
    if args.summary_output:
        write_summary(args.summary_output, rows, ops)
        print(f"[info] wrote JSON: {args.summary_output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
