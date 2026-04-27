#!/usr/bin/env python3
"""
从 vLLM MoE trace(jsonl) 里画「冷热专家」热力图。

输入每行 JSON 形如：
  {
    "parallel_state": {"dp":0,"tp":0,"ep":0},
    "layer_idx": 7,
    "phase": "prefill" | "decode",
    "global_iter": ...,
    "iter": ...,
    "moe": {"distribution": [ ... per-expert counts ... ]},
    "timings": {...}
  }

本脚本主要聚合 `moe.distribution`（每个 expert 的 token/route 计数）来体现冷热专家。
为了避免 dp/tp/ep 多份 trace 重复记录导致的重复计数，默认会按
  (phase, global_iter, layer_idx, iter)
 做去重：同一个 key 只保留第一条记录。

扩展：
- 可以结合 expert placement（expert -> EP rank）把 `moe.distribution` 按 EP 聚合，
  输出 phase 的 layer×EP 热力图、EP 总量条形图，以及一些不均衡指标。
"""

from __future__ import annotations

import argparse
import json
import math
import os
from glob import glob
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np


def _safe_int(x) -> Optional[int]:
    try:
        return int(x)
    except Exception:
        return None


def load_distributions(
    paths: List[str],
    phases: Iterable[str],
    dedupe: bool = True,
) -> Dict[str, List[Tuple[int, List[float]]]]:
    """
    返回：
      phase -> list of (layer_idx, distribution_vector)
    """
    phases = set(phases)
    out: Dict[str, List[Tuple[int, List[float]]]] = {p: [] for p in phases}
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

                layer_idx = _safe_int(rec.get("layer_idx"))
                if layer_idx is None:
                    continue

                moe = rec.get("moe") or {}
                dist = moe.get("distribution")
                if not isinstance(dist, list) or len(dist) == 0:
                    continue

                if dedupe:
                    giter = _safe_int(rec.get("global_iter")) or -1
                    it = _safe_int(rec.get("iter")) or -1
                    key = (phase, giter, layer_idx, it)
                    if key in seen:
                        continue
                    seen.add(key)

                # 分布应该是非负数；遇到 None/负数直接按 0 处理
                vec = [float(v) if isinstance(v, (int, float)) and v > 0 else 0.0 for v in dist]
                out[phase].append((layer_idx, vec))

    return out


def aggregate_layer_expert_matrix(
    layer_dists: List[Tuple[int, List[float]]],
    agg: str,
) -> Tuple[np.ndarray, List[int]]:
    """
    生成 shape=(num_layers, num_experts) 的矩阵。
    layers 会按 layer_idx 排序返回。
    """
    if not layer_dists:
        return np.zeros((0, 0), dtype=np.float64), []

    max_experts = max(len(v) for _, v in layer_dists)
    layers = sorted({li for li, _ in layer_dists})
    layer_to_rows: Dict[int, List[np.ndarray]] = {li: [] for li in layers}

    for li, v in layer_dists:
        row = np.zeros((max_experts,), dtype=np.float64)
        row[: len(v)] = np.asarray(v, dtype=np.float64)
        layer_to_rows[li].append(row)

    mat = np.zeros((len(layers), max_experts), dtype=np.float64)
    for r, li in enumerate(layers):
        rows = layer_to_rows[li]
        stack = np.stack(rows, axis=0)
        if agg == "sum":
            mat[r] = stack.sum(axis=0)
        elif agg == "mean":
            mat[r] = stack.mean(axis=0)
        elif agg == "median":
            mat[r] = np.median(stack, axis=0)
        else:
            raise ValueError(f"Unknown agg: {agg}")

    return mat, layers


def infer_ep_size_from_paths(paths: List[str]) -> Optional[int]:
    # 文件名形如 input-unbalanced-64.dp0-tp0-ep0.jsonl
    ep_ranks: set[int] = set()
    for p in paths:
        base = os.path.basename(p)
        # 粗暴解析，失败就跳过
        if "-ep" not in base:
            continue
        try:
            s = base.split("-ep", 1)[1]
            # s: "0.jsonl" 或 "7.jsonl"
            ep = int(s.split(".", 1)[0])
            ep_ranks.add(ep)
        except Exception:
            continue
    if not ep_ranks:
        return None
    # 假设 EP rank 是从 0 连续编号
    return max(ep_ranks) + 1


def expert_to_ep_rank_map(
    num_experts: int,
    ep_size: int,
    placement: str,
) -> np.ndarray:
    """
    返回 shape=(num_experts,) 的 int32 数组：expert_id -> ep_rank
    与 vLLM `determine_expert_map` 的分配逻辑保持一致（仅线性/轮转）。
    """
    if ep_size <= 0:
        raise ValueError(f"Invalid ep_size: {ep_size}")
    if ep_size == 1:
        return np.zeros((num_experts,), dtype=np.int32)

    placement = placement.lower().strip()
    if placement == "round_robin":
        return (np.arange(num_experts, dtype=np.int32) % np.int32(ep_size)).astype(np.int32)

    if placement != "linear":
        raise ValueError(f"Unsupported placement: {placement} (expected linear|round_robin)")

    base = num_experts // ep_size
    rem = num_experts % ep_size
    m = np.empty((num_experts,), dtype=np.int32)
    cur = 0
    for r in range(ep_size):
        local = base + (1 if r < rem else 0)
        if local > 0:
            m[cur : cur + local] = r
        cur += local
    assert cur == num_experts
    return m


def aggregate_layer_ep_matrix(
    layer_expert_mat: np.ndarray,
    expert_to_ep: np.ndarray,
    ep_size: int,
) -> np.ndarray:
    """
    输入 shape=(L, E) 的 layer×expert，输出 shape=(L, EP) 的 layer×EP。
    """
    if layer_expert_mat.size == 0:
        return np.zeros((0, 0), dtype=np.float64)
    if layer_expert_mat.shape[1] != expert_to_ep.shape[0]:
        raise ValueError(
            f"expert dim mismatch: mat E={layer_expert_mat.shape[1]} vs map E={expert_to_ep.shape[0]}"
        )

    out = np.zeros((layer_expert_mat.shape[0], ep_size), dtype=np.float64)
    for r in range(ep_size):
        idx = np.where(expert_to_ep == r)[0]
        if idx.size == 0:
            continue
        out[:, r] = layer_expert_mat[:, idx].sum(axis=1)
    return out


def summarize_ep_imbalance(mat_layer_ep: np.ndarray) -> Dict[str, float]:
    """
    给一个 layer×EP 矩阵，输出一些整体指标（跨 layer 聚合）。
    """
    if mat_layer_ep.size == 0:
        return {}
    per_layer = mat_layer_ep.sum(axis=1)  # 每 layer 总量
    # 避免除 0：只看总量>0 的 layer
    valid = per_layer > 0
    if not np.any(valid):
        return {}
    x = mat_layer_ep[valid]
    mean = x.mean(axis=1)
    std = x.std(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        cv = np.where(mean > 0, std / mean, 0.0)
        max_over_mean = np.where(mean > 0, x.max(axis=1) / mean, 0.0)
    return {
        "layers": float(x.shape[0]),
        "cv_mean": float(np.mean(cv)),
        "cv_p95": float(np.percentile(cv, 95)),
        "max_over_mean_mean": float(np.mean(max_over_mean)),
        "max_over_mean_p95": float(np.percentile(max_over_mean, 95)),
    }


def save_heatmap_png(
    out_path: str,
    mat: np.ndarray,
    title: str,
    x_label: str,
    y_label: str,
    log1p: bool,
    vmax_percentile: float,
) -> None:
    # 为了减少依赖，不用 seaborn；直接 matplotlib imshow
    import matplotlib.pyplot as plt

    if mat.size == 0:
        raise RuntimeError("Empty matrix; nothing to plot.")

    plot_mat = np.log1p(mat) if log1p else mat

    vmax = None
    if vmax_percentile is not None and 0 < vmax_percentile < 100:
        vmax = float(np.percentile(plot_mat, vmax_percentile))
        if not math.isfinite(vmax) or vmax <= 0:
            vmax = None

    fig_w = max(10.0, plot_mat.shape[1] * 0.08)
    fig_h = max(6.0, plot_mat.shape[0] * 0.12)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=140)
    im = ax.imshow(plot_mat, aspect="auto", interpolation="nearest", vmin=0.0, vmax=vmax, cmap="magma")
    ax.set_title(title)
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("log1p(count)" if log1p else "count")

    # 只给少量刻度，避免太挤
    if plot_mat.shape[1] > 0:
        xticks = np.linspace(0, plot_mat.shape[1] - 1, num=min(9, plot_mat.shape[1]), dtype=int)
        ax.set_xticks(xticks)
        ax.set_xticklabels([str(i) for i in xticks])
    if plot_mat.shape[0] > 0:
        yticks = np.linspace(0, plot_mat.shape[0] - 1, num=min(12, plot_mat.shape[0]), dtype=int)
        ax.set_yticks(yticks)
        ax.set_yticklabels([str(i) for i in yticks])

    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def save_expert_totals(
    out_path: str,
    totals: np.ndarray,
    title: str,
    log1p: bool,
    topk: int,
) -> None:
    import matplotlib.pyplot as plt

    if totals.size == 0:
        raise RuntimeError("Empty totals; nothing to plot.")

    vals = np.log1p(totals) if log1p else totals
    order = np.argsort(-totals)  # 按原始总量排序，突出热 expert

    if topk > 0:
        order = order[:topk]

    fig_w = max(10.0, len(order) * 0.18)
    fig_h = 5.5
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=140)
    ax.bar(np.arange(len(order)), vals[order], color="#4C78A8")
    ax.set_title(title)
    ax.set_xlabel("expert (sorted by total)")
    ax.set_ylabel("log1p(total)" if log1p else "total")
    ax.set_xticks(np.arange(len(order)))
    ax.set_xticklabels([str(int(i)) for i in order], rotation=90)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--trace_glob",
        default="traces/input-unbalanced-64*.jsonl",
        help="trace jsonl 文件 glob（相对 repo 根目录）",
    )
    ap.add_argument("--out_dir", default="plots/expert_imbalance", help="输出目录")
    ap.add_argument(
        "--agg",
        choices=["sum", "mean", "median"],
        default="sum",
        help="对同一 layer 的多条记录如何聚合",
    )
    ap.add_argument(
        "--no_dedupe",
        action="store_true",
        help="禁用去重（一般不建议，会把 dp/tp/ep 多份 trace 叠加）",
    )
    ap.add_argument(
        "--no_log1p",
        action="store_true",
        help="禁用 log1p（默认开，冷热差异更明显）",
    )
    ap.add_argument(
        "--vmax_percentile",
        type=float,
        default=99.0,
        help="热力图颜色上限分位数（0-100，默认 99），用来避免极端热 expert 把其余都压扁",
    )
    ap.add_argument(
        "--topk",
        type=int,
        default=64,
        help="总负载条形图只画 topk 个热 expert（<=0 表示全画）",
    )
    ap.add_argument(
        "--ep_size",
        type=int,
        default=None,
        help="EP world size。默认尝试从 trace 文件名推断（...-ep{rank}.jsonl）",
    )
    ap.add_argument(
        "--expert_placement",
        choices=["linear", "round_robin"],
        default="linear",
        help="expert 放置策略（用于把 expert 聚合到 EP）",
    )
    ap.add_argument(
        "--no_ep_plots",
        action="store_true",
        help="不输出 placement 聚合后的 layer×EP / EP totals 图",
    )
    args = ap.parse_args()

    paths = sorted(glob(args.trace_glob))
    if not paths:
        raise SystemExit(f"No files matched: {args.trace_glob}")

    phase_to_layer_dists = load_distributions(
        paths=paths,
        phases=["prefill", "decode"],
        dedupe=(not args.no_dedupe),
    )

    log1p = not args.no_log1p

    inferred_ep = infer_ep_size_from_paths(paths)
    ep_size = args.ep_size or inferred_ep or 1
    if ep_size <= 0:
        ep_size = 1

    for phase in ["prefill", "decode"]:
        layer_dists = phase_to_layer_dists.get(phase, [])
        mat, layers = aggregate_layer_expert_matrix(layer_dists, agg=args.agg)

        if mat.size == 0:
            continue

        # 保存矩阵（便于后续自己用 pandas/Excel 画）
        os.makedirs(args.out_dir, exist_ok=True)
        np.save(os.path.join(args.out_dir, f"{phase}_layer_expert_{args.agg}.npy"), mat)

        save_heatmap_png(
            out_path=os.path.join(args.out_dir, f"{phase}_layer_expert_{args.agg}.png"),
            mat=mat,
            title=f"{phase} layer×expert load ({args.agg})",
            x_label="expert id",
            y_label="layer index (sorted)",
            log1p=log1p,
            vmax_percentile=args.vmax_percentile,
        )

        totals = mat.sum(axis=0)
        save_expert_totals(
            out_path=os.path.join(args.out_dir, f"{phase}_expert_totals.png"),
            totals=totals,
            title=f"{phase} expert total load (top{args.topk if args.topk>0 else 'all'})",
            log1p=log1p,
            topk=args.topk,
        )

        # placement 聚合：expert -> EP
        if not args.no_ep_plots and ep_size > 0:
            expert_to_ep = expert_to_ep_rank_map(
                num_experts=int(mat.shape[1]),
                ep_size=int(ep_size),
                placement=str(args.expert_placement),
            )
            mat_layer_ep = aggregate_layer_ep_matrix(mat, expert_to_ep, int(ep_size))
            np.save(os.path.join(args.out_dir, f"{phase}_layer_ep_{args.expert_placement}.npy"), mat_layer_ep)

            save_heatmap_png(
                out_path=os.path.join(args.out_dir, f"{phase}_layer_ep_{args.expert_placement}.png"),
                mat=mat_layer_ep,
                title=f"{phase} layer×EP load ({args.expert_placement})",
                x_label="EP rank",
                y_label="layer index (sorted)",
                log1p=log1p,
                vmax_percentile=args.vmax_percentile,
            )

            ep_totals = mat_layer_ep.sum(axis=0)
            save_expert_totals(
                out_path=os.path.join(args.out_dir, f"{phase}_ep_totals_{args.expert_placement}.png"),
                totals=ep_totals,
                title=f"{phase} EP total load ({args.expert_placement})",
                log1p=log1p,
                topk=0,  # 全部 EP
            )

            summary = summarize_ep_imbalance(mat_layer_ep)
            if summary:
                # 写一个简单的 json，便于对比不同 placement
                with open(
                    os.path.join(args.out_dir, f"{phase}_ep_imbalance_{args.expert_placement}.json"),
                    "w",
                    encoding="utf-8",
                ) as f:
                    json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Done. Outputs are in: {args.out_dir}")


if __name__ == "__main__":
    main()

