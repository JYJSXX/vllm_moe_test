#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import argparse
from collections.abc import Iterator
import gzip
import json
import re
import sys
from pathlib import Path
from typing import Any


TRACE_SUFFIXES = (".pt.trace.json", ".pt.trace.json.gz")
JSON_DUMP_KWARGS = {
    "separators": (",", ":"),
    "ensure_ascii": False,
    "check_circular": False,
}
RANK_RE = re.compile(
    r"dp(?P<dp>\d+)_pp(?P<pp>\d+)_tp(?P<tp>\d+)"
    r"_dcp(?P<dcp>\d+)_ep(?P<ep>\d+)_rank(?P<rank>\d+)"
)


def is_trace_file(path: Path) -> bool:
    return path.is_file() and any(str(path).endswith(s) for s in TRACE_SUFFIXES)


def open_text(path: Path, mode: str):
    if str(path).endswith(".gz"):
        return gzip.open(path, mode, encoding="utf-8")
    return path.open(mode, encoding="utf-8", buffering=1024 * 1024)


def open_json_reader(path: Path):
    if str(path).endswith(".gz"):
        return gzip.open(path, "rb")
    return path.open("rb", buffering=1024 * 1024)


def collect_trace_files(inputs: list[Path], output: Path) -> list[Path]:
    output_abs = output.resolve()
    files: list[Path] = []

    for input_path in inputs:
        path = input_path.resolve()
        if path.is_dir():
            files.extend(p for p in path.rglob("*") if is_trace_file(p))
        elif is_trace_file(path):
            files.append(path)
        else:
            raise ValueError(f"not a trace file or directory: {input_path}")

    resolved_files = {p.resolve() for p in files}
    deduped = sorted(p for p in resolved_files if p != output_abs)
    if not deduped:
        raise ValueError("no .pt.trace.json or .pt.trace.json.gz files found")
    return deduped


def infer_role(path: Path) -> str:
    parts = [p.lower() for p in path.parts]
    if any("prefill" in p for p in parts):
        return "prefill"
    if any("decode" in p for p in parts):
        return "decode"
    return "unknown"


def parse_rank_info(path: Path) -> dict[str, int | None]:
    match = RANK_RE.search(path.name)
    fields = ("dp", "pp", "tp", "dcp", "ep", "rank")
    if match is None:
        return {field: None for field in fields}
    return {field: int(match.group(field)) for field in fields}


def make_source_label(
    index: int,
    path: Path,
    role: str,
    rank_info: dict[str, int | None],
) -> str:
    rank_bits = [
        f"{name}{value}"
        for name, value in rank_info.items()
        if value is not None and name in ("dp", "tp", "rank")
    ]
    suffix = "_".join(rank_bits) if rank_bits else path.stem
    return f"{index:03d}:{role}:{suffix}"


def load_trace(path: Path) -> dict[str, Any]:
    with open_json_reader(path) as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"trace is not a JSON object: {path}")
    events = data.get("traceEvents")
    if not isinstance(events, list):
        raise ValueError(f"traceEvents is missing or not a list: {path}")
    return data


def iter_trace_events(events: list[Any]) -> Iterator[dict[str, Any]]:
    for event in events:
        if isinstance(event, dict):
            yield event


def dump_json(f: Any, data: Any) -> None:
    json.dump(data, f, **JSON_DUMP_KWARGS)


def add_source_args(
    event: dict[str, Any],
    *,
    source_args: dict[str, Any],
    original_pid: Any,
) -> None:
    args = event.get("args")
    if isinstance(args, dict):
        args["original_pid"] = original_pid
        args.update(source_args)
    else:
        event["args"] = {"original_pid": original_pid, **source_args}


def write_merged_trace(
    paths: list[Path],
    output: Path,
    *,
    add_event_source_args: bool,
) -> dict[str, Any]:
    source_summaries: list[dict[str, Any]] = []
    next_pid = 1
    merged_event_count = 0
    wrote_first_event = False

    output.parent.mkdir(parents=True, exist_ok=True)
    with open_text(output, "wt") as f:
        f.write("{")

        for source_index, path in enumerate(paths):
            trace = load_trace(path)
            if source_index == 0:
                wrote_field = False
                for key, value in trace.items():
                    if key in ("traceEvents", "traceName", "mergedTraceInfo"):
                        continue
                    if wrote_field:
                        f.write(",")
                    dump_json(f, key)
                    f.write(":")
                    dump_json(f, value)
                    wrote_field = True

                if wrote_field:
                    f.write(",")
                dump_json(f, "traceEvents")
                f.write(":[")

            role = infer_role(path)
            rank_info = parse_rank_info(path)
            rank_args = {k: v for k, v in rank_info.items() if v is not None}
            source_args = {
                "source_file": str(path),
                "role": role,
                **rank_args,
            }
            source_label = make_source_label(source_index, path, role, rank_info)
            pid_map: dict[Any, int] = {}
            source_event_count = 0

            for event in iter_trace_events(trace["traceEvents"]):
                original_pid = event.get("pid", source_label)
                if original_pid not in pid_map:
                    pid_map[original_pid] = next_pid
                    next_pid += 1

                event["pid"] = pid_map[original_pid]
                if add_event_source_args:
                    add_source_args(
                        event,
                        source_args=source_args,
                        original_pid=original_pid,
                    )
                if wrote_first_event:
                    f.write(",")
                dump_json(f, event)
                wrote_first_event = True
                source_event_count += 1
                merged_event_count += 1

            for original_pid, synthetic_pid in pid_map.items():
                process_event = {
                    "ph": "M",
                    "name": "process_name",
                    "pid": synthetic_pid,
                    "tid": 0,
                    "args": {
                        "name": f"{source_label} pid={original_pid}",
                        "original_pid": original_pid,
                        **source_args,
                    },
                }
                if wrote_first_event:
                    f.write(",")
                dump_json(f, process_event)
                wrote_first_event = True
                merged_event_count += 1

            source_summaries.append(
                {
                    "path": str(path),
                    "role": role,
                    "events": source_event_count,
                    "processes": len(pid_map),
                    **rank_args,
                }
            )

        f.write("]")
        f.write(",")
        dump_json(f, "traceName")
        f.write(":")
        dump_json(f, "merged_gpu_trace")
        f.write(",")
        dump_json(f, "mergedTraceInfo")
        f.write(":")
        merged_info = {
            "alignment": "raw_timestamps",
            "event_source_args": add_event_source_args,
            "source_count": len(paths),
            "event_count": merged_event_count,
            "sources": source_summaries,
        }
        dump_json(f, merged_info)
        f.write("}")

    return merged_info


def merge_traces(
    paths: list[Path],
    *,
    add_event_source_args: bool,
) -> dict[str, Any]:
    merged_events: list[dict[str, Any]] = []
    source_summaries: list[dict[str, Any]] = []
    next_pid = 1
    output_metadata: dict[str, Any] | None = None

    for source_index, path in enumerate(paths):
        trace = load_trace(path)
        if source_index == 0:
            output_metadata = {
                k: v
                for k, v in trace.items()
                if k not in ("traceEvents", "traceName", "mergedTraceInfo")
            }
        role = infer_role(path)
        rank_info = parse_rank_info(path)
        rank_args = {k: v for k, v in rank_info.items() if v is not None}
        source_args = {
            "source_file": str(path),
            "role": role,
            **rank_args,
        }
        source_label = make_source_label(source_index, path, role, rank_info)
        pid_map: dict[Any, int] = {}
        source_event_count = 0

        for event in iter_trace_events(trace["traceEvents"]):
            original_pid = event.get("pid", source_label)
            if original_pid not in pid_map:
                pid_map[original_pid] = next_pid
                next_pid += 1

            event["pid"] = pid_map[original_pid]
            if add_event_source_args:
                add_source_args(
                    event,
                    source_args=source_args,
                    original_pid=original_pid,
                )
            merged_events.append(event)
            source_event_count += 1

        for original_pid, synthetic_pid in pid_map.items():
            merged_events.append(
                {
                    "ph": "M",
                    "name": "process_name",
                    "pid": synthetic_pid,
                    "tid": 0,
                    "args": {
                        "name": f"{source_label} pid={original_pid}",
                        "original_pid": original_pid,
                        **source_args,
                    },
                }
            )

        source_summaries.append(
            {
                "path": str(path),
                "role": role,
                "events": source_event_count,
                "processes": len(pid_map),
                **rank_args,
            }
        )

    assert output_metadata is not None
    output = output_metadata
    output["traceEvents"] = merged_events
    output["traceName"] = "merged_gpu_trace"
    output["mergedTraceInfo"] = {
        "alignment": "raw_timestamps",
        "event_source_args": add_event_source_args,
        "source_count": len(paths),
        "event_count": len(merged_events),
        "sources": source_summaries,
    }
    return output


def write_trace(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open_text(path, "wt") as f:
        dump_json(f, data)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Merge PyTorch GPU Chrome traces from multiple vLLM ranks while "
            "preserving original timestamps."
        )
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="Trace files or directories containing .pt.trace.json(.gz) files.",
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        type=Path,
        help="Output merged trace path. Use .gz suffix for gzip output.",
    )
    parser.add_argument(
        "--no-event-source-args",
        action="store_true",
        help=(
            "Do not add source_file/role/rank fields to every event. Process "
            "metadata and mergedTraceInfo are still written. This is faster "
            "and produces much smaller files."
        ),
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help=(
            "Write events incrementally instead of building the merged trace in "
            "memory. This uses less memory, but can be slower with the stdlib "
            "JSON writer."
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        files = collect_trace_files(args.inputs, args.output)
        if args.stream:
            info = write_merged_trace(
                files,
                args.output,
                add_event_source_args=not args.no_event_source_args,
            )
        else:
            merged = merge_traces(
                files,
                add_event_source_args=not args.no_event_source_args,
            )
            write_trace(args.output, merged)
            info = merged["mergedTraceInfo"]
    except Exception as exc:
        print(f"merge_gpu_traces.py: error: {exc}", file=sys.stderr)
        return 1

    print(
        "Merged "
        f"{info['source_count']} traces, {info['event_count']} events -> "
        f"{args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
