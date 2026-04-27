#!/usr/bin/env python3
"""
Generate histograms for DP context imbalance metrics.

When matplotlib is available, this script writes separate PNG/SVG plots for
prefill and decode with log-scaled count axes. If matplotlib is unavailable,
it falls back to standard-library SVG generation.
"""

from __future__ import annotations

import argparse
import csv
import html
import math
import os
import re
from typing import Any, Dict, Iterable, List


DEFAULT_COLUMNS = (
    "attention_s_max_over_min",
    "attention_work_max_over_min",
    "attention_latency_over_work_ratio",
    "attn_tp_comm_s_max_over_min",
    "moe_dispatch_s_max_over_min",
)
COLORS = {
    "decode": "#d55e00",
    "prefill": "#0072b2",
}


def _safe_float(x: Any) -> float | None:
    try:
        v = float(x)
        if not math.isfinite(v):
            return None
        return v
    except Exception:
        return None


def _percentile(sorted_values: List[float], p: float) -> float:
    if not sorted_values:
        return 0.0
    idx = int(round((len(sorted_values) - 1) * p))
    idx = max(0, min(idx, len(sorted_values) - 1))
    return sorted_values[idx]


def _slug(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", name).strip("_")


def _read_values(path: str, columns: Iterable[str]) -> Dict[str, Dict[str, List[float]]]:
    wanted = set(columns)
    out: Dict[str, Dict[str, List[float]]] = {col: {} for col in wanted}
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        missing = sorted(wanted - set(reader.fieldnames or []))
        if missing:
            raise SystemExit(f"Missing columns in {path}: {missing}")
        if "phase" not in (reader.fieldnames or []):
            raise SystemExit(f"Missing required phase column in {path}")
        for row in reader:
            phase = row.get("phase") or "unknown"
            for col in wanted:
                value = _safe_float(row.get(col))
                if value is None:
                    continue
                out[col].setdefault(phase, []).append(value)
    return out


def _bin_counts(
    values: List[float],
    *,
    lo: float,
    hi: float,
    bins: int,
) -> List[int]:
    counts = [0 for _ in range(bins)]
    if not values or bins <= 0:
        return counts
    width = (hi - lo) / bins
    if width <= 0:
        counts[0] = len(values)
        return counts
    for value in values:
        idx = int((value - lo) / width)
        idx = max(0, min(idx, bins - 1))
        counts[idx] += 1
    return counts


def _nice_tick_values(lo: float, hi: float, count: int) -> List[float]:
    if count <= 1 or hi <= lo:
        return [lo, hi]
    return [lo + (hi - lo) * i / (count - 1) for i in range(count)]


def _svg_histogram(
    *,
    title: str,
    phase_values: Dict[str, List[float]],
    bins: int,
    width: int,
    height: int,
    xmax_percentile: float,
) -> str:
    all_values = sorted(v for values in phase_values.values() for v in values)
    if not all_values:
        raise ValueError(f"No values for {title}")

    lo = min(all_values)
    hi_full = max(all_values)
    hi = _percentile(all_values, xmax_percentile)
    clipped = sum(1 for v in all_values if v > hi)
    if hi <= lo:
        hi = hi_full
    if hi <= lo:
        hi = lo + 1.0

    phases = sorted(phase_values.keys())
    phase_counts = {
        phase: _bin_counts(
            [v for v in phase_values[phase] if v <= hi],
            lo=lo,
            hi=hi,
            bins=bins,
        )
        for phase in phases
    }
    max_count = max(max(counts) if counts else 0 for counts in phase_counts.values())
    max_count = max(max_count, 1)

    margin_l = 72
    margin_r = 28
    margin_t = 96
    margin_b = 70
    plot_w = width - margin_l - margin_r
    plot_h = height - margin_t - margin_b
    bin_w = plot_w / bins
    phase_w = max(bin_w / max(len(phases), 1), 1.0)

    def x_for(value: float) -> float:
        return margin_l + (value - lo) / (hi - lo) * plot_w

    def y_for_count(count: int) -> float:
        return margin_t + plot_h - math.log10(count + 1) / math.log10(max_count + 1) * plot_h

    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>'
        'text{font-family:Arial,Helvetica,sans-serif;fill:#222}'
        '.axis{stroke:#333;stroke-width:1}'
        '.grid{stroke:#ddd;stroke-width:1}'
        '.bar{shape-rendering:crispEdges;opacity:.84}'
        '</style>',
        f'<text x="{margin_l}" y="30" font-size="19" font-weight="700">'
        f"{html.escape(title)}</text>",
    ]

    stats = (
        f"n={len(all_values)}  min={lo:.3g}  p50={_percentile(all_values, 0.50):.3g}  "
        f"p95={_percentile(all_values, 0.95):.3g}  "
        f"p99={_percentile(all_values, 0.99):.3g}  max={hi_full:.3g}  "
        f"x<=p{xmax_percentile * 100:.1f}, clipped={clipped}"
    )
    parts.append(
        f'<text x="{margin_l}" y="58" font-size="12">{html.escape(stats)}</text>'
    )

    tick_candidates = [0, 1, 2, 5]
    base = 10
    while base <= max_count:
        tick_candidates.extend([base, base * 2, base * 5])
        base *= 10
    for tick in sorted({t for t in tick_candidates if t <= max_count}):
        y = y_for_count(tick)
        parts.append(
            f'<line class="grid" x1="{margin_l}" y1="{y:.2f}" '
            f'x2="{margin_l + plot_w}" y2="{y:.2f}"/>'
        )
        parts.append(
            f'<text x="{margin_l - 10}" y="{y + 4:.2f}" font-size="12" '
            f'text-anchor="end">{tick}</text>'
        )

    for phase_idx, phase in enumerate(phases):
        color = COLORS.get(phase, "#555555")
        counts = phase_counts[phase]
        for bin_idx, count in enumerate(counts):
            if count <= 0:
                continue
            x = margin_l + bin_idx * bin_w + phase_idx * phase_w
            y = y_for_count(count)
            h = margin_t + plot_h - y
            # Slightly overlap bars and use a same-color stroke to avoid
            # sub-pixel seams that show up as white vertical lines in viewers.
            bar_w = max(phase_w + 0.8, 1.0)
            parts.append(
                f'<rect class="bar" x="{x:.2f}" y="{y:.2f}" '
                f'width="{bar_w:.2f}" height="{h:.2f}" '
                f'fill="{color}" stroke="{color}" stroke-width="0.4">'
                f"<title>{html.escape(phase)}: {count}</title></rect>"
            )

    parts.append(
        f'<line class="axis" x1="{margin_l}" y1="{margin_t + plot_h}" '
        f'x2="{margin_l + plot_w}" y2="{margin_t + plot_h}"/>'
    )
    parts.append(
        f'<line class="axis" x1="{margin_l}" y1="{margin_t}" '
        f'x2="{margin_l}" y2="{margin_t + plot_h}"/>'
    )

    for tick in _nice_tick_values(lo, hi, 7):
        x = x_for(tick)
        parts.append(
            f'<line class="axis" x1="{x:.2f}" y1="{margin_t + plot_h}" '
            f'x2="{x:.2f}" y2="{margin_t + plot_h + 5}"/>'
        )
        parts.append(
            f'<text x="{x:.2f}" y="{margin_t + plot_h + 22}" font-size="12" '
            f'text-anchor="middle">{tick:.3g}</text>'
        )

    parts.append(
        f'<text x="{margin_l + plot_w / 2:.2f}" y="{height - 22}" '
        f'font-size="13" text-anchor="middle">{html.escape(title)}</text>'
    )
    parts.append(
        f'<text x="20" y="{margin_t + plot_h / 2:.2f}" font-size="13" '
        'text-anchor="middle" transform="rotate(-90 20 '
        f'{margin_t + plot_h / 2:.2f})">count (log scale)</text>'
    )

    legend_x = width - margin_r - 150
    legend_y = 24
    for idx, phase in enumerate(phases):
        y = legend_y + idx * 20
        color = COLORS.get(phase, "#555555")
        parts.append(
            f'<rect x="{legend_x}" y="{y}" width="12" height="12" fill="{color}" '
            'opacity=".78"/>'
        )
        parts.append(
            f'<text x="{legend_x + 18}" y="{y + 11}" font-size="13">'
            f"{html.escape(phase)} n={len(phase_values[phase])}</text>"
        )

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def _plot_with_matplotlib(
    *,
    column: str,
    phase: str,
    values: List[float],
    out_dir: str,
    prefix: str,
    bins: int,
    xmax_percentile: float,
    formats: List[str],
) -> List[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    values = sorted(values)
    if not values:
        return []
    lo = min(values)
    hi_full = max(values)
    hi = _percentile(values, xmax_percentile)
    clipped = sum(1 for v in values if v > hi)
    if hi <= lo:
        hi = hi_full
    if hi <= lo:
        hi = lo + 1.0
    plot_values = [v for v in values if v <= hi]

    fig, ax = plt.subplots(figsize=(9.5, 5.6), dpi=140)
    color = COLORS.get(phase, "#555555")
    ax.set_axisbelow(True)
    ax.hist(
        plot_values,
        bins=bins,
        range=(lo, hi),
        color=color,
        alpha=0.82,
        edgecolor="none",
        linewidth=0,
        log=True,
        zorder=3,
    )
    for p, label, linestyle in (
        (0.50, "p50", "--"),
        (0.95, "p95", "-."),
        (0.99, "p99", ":"),
    ):
        x = _percentile(values, p)
        if lo <= x <= hi:
            ax.axvline(x, color="#222222", linestyle=linestyle, linewidth=1.0)
            ax.text(
                x,
                0.98,
                f"{label}={x:.3g}",
                transform=ax.get_xaxis_transform(),
                rotation=90,
                va="top",
                ha="right",
                fontsize=8,
            )

    stats = (
        f"n={len(values)}  min={lo:.3g}  p50={_percentile(values, 0.50):.3g}  "
        f"p95={_percentile(values, 0.95):.3g}  "
        f"p99={_percentile(values, 0.99):.3g}  max={hi_full:.3g}  "
        f"x<=p{xmax_percentile * 100:.1f}, clipped={clipped}"
    )
    ax.set_title(f"{phase}: {column}", loc="left", fontsize=12, fontweight="bold", pad=18)
    ax.text(0.0, 1.01, stats, transform=ax.transAxes, fontsize=8.2)
    ax.set_xlabel(column)
    ax.set_ylabel("count (log scale)")
    ax.set_xlim(lo, hi)
    ax.grid(axis="y", which="both", color="#dddddd", linewidth=0.7)
    ax.grid(axis="x", which="major", color="#eeeeee", linewidth=0.5)
    fig.tight_layout()

    paths: List[str] = []
    for fmt in formats:
        out_path = os.path.join(
            out_dir, f"{prefix}_{phase}_{_slug(column)}_hist.{fmt}"
        )
        fig.savefig(out_path, bbox_inches="tight")
        paths.append(out_path)
    plt.close(fig)
    return paths


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--csv",
        default="plots/dp_ctx_step_layer_imbalance.csv",
        help="input step/layer imbalance CSV",
    )
    ap.add_argument(
        "--columns",
        default=",".join(DEFAULT_COLUMNS),
        help="comma-separated metric columns to plot",
    )
    ap.add_argument("--bins", type=int, default=50)
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument(
        "--backend",
        default="auto",
        choices=("auto", "matplotlib", "svg"),
        help="plot backend; auto uses matplotlib when available",
    )
    ap.add_argument(
        "--formats",
        default="png,svg",
        help="matplotlib output formats, comma-separated",
    )
    ap.add_argument(
        "--xmax_percentile",
        type=float,
        default=0.995,
        help="right x-axis percentile cutoff per phase; clipped values are counted in the subtitle",
    )
    ap.add_argument(
        "--out_dir",
        default="plots",
        help="directory for generated histograms",
    )
    ap.add_argument(
        "--prefix",
        default="dp_ctx",
        help="output filename prefix",
    )
    args = ap.parse_args()

    columns = [col.strip() for col in args.columns.split(",") if col.strip()]
    phase_values = _read_values(args.csv, columns)
    os.makedirs(args.out_dir, exist_ok=True)
    formats = [fmt.strip().lstrip(".") for fmt in args.formats.split(",") if fmt.strip()]

    use_matplotlib = args.backend == "matplotlib"
    if args.backend == "auto":
        try:
            import matplotlib  # noqa: F401

            use_matplotlib = True
        except Exception:
            use_matplotlib = False

    for col in columns:
        for phase in sorted(phase_values[col].keys()):
            values = phase_values[col][phase]
            if use_matplotlib:
                for out_path in _plot_with_matplotlib(
                    column=col,
                    phase=phase,
                    values=values,
                    out_dir=args.out_dir,
                    prefix=args.prefix,
                    bins=args.bins,
                    xmax_percentile=args.xmax_percentile,
                    formats=formats,
                ):
                    print(out_path)
            else:
                if args.backend == "matplotlib":
                    raise SystemExit("matplotlib backend requested but matplotlib is unavailable")
                svg = _svg_histogram(
                    title=f"{phase}: {col}",
                    phase_values={phase: values},
                    bins=args.bins,
                    width=args.width,
                    height=args.height,
                    xmax_percentile=args.xmax_percentile,
                )
                out_path = os.path.join(
                    args.out_dir, f"{args.prefix}_{phase}_{_slug(col)}_hist.svg"
                )
                with open(out_path, "w", encoding="utf-8") as f:
                    f.write(svg)
                print(out_path)


if __name__ == "__main__":
    main()
