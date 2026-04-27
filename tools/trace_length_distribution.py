#!/usr/bin/env python3
"""
根据 vLLM MoE layerwise trace(jsonl) 统计「实际推理中输入/输出长度」分布。

Trace 每行典型字段：
  - phase: "prefill" | "decode"
  - layer_idx: int
  - attn.query_lens / attn.seq_lens / attn.context_lens

本脚本的统计口径（务必读一下，避免误解）：
  - 默认（time-weighted）：
    - 输入长度（prompt_len）：取 prefill 阶段每个 step 的 layer0 记录中的 attn.query_lens
    - 输出长度（decode_total_len）：取 decode 阶段每个 step 的 layer0 记录中的 attn.seq_lens
    - 输出已生成长度（decode_generated_len）：decode_total_len - context_len
  - 仅统计“每个请求一次”（--unique_requests，适用于你这种固定 64 个请求的场景）：
    - prompt_len：用 prefill 的 attn.seq_lens 作为候选（更稳，能覆盖 chunked prefill），
      按出现频次选出 num_requests 个长度作为“请求级 prompt 长度多重集合”。
    - output_total_len：如果 decode 的单步增量恒为 1（常见），则近似为 prompt_len + 1。
      若不是恒为 1，会退化为 time-weighted 的输出统计，并在 JSON 里标记 warning。

注意：
  - trace 是“按层”记录的。我们用“layer_idx 回到 0”作为一个新的 step 边界，并且只取 layer0，
    避免同一 step 在 48 层上重复采样导致分布被放大 48 倍。
  - trace 里通常没有 request_id；因此本脚本输出的是“在线时刻的长度分布”（时间加权），
    不是“每个请求最终输出长度分布”。如果你需要最终输出长度，需要额外记录 request_id / finished 事件。
  - 多 rank（dp/tp/ep）会重复记录同一批请求。默认只选择一个 rank 文件来统计（避免重复计数）。
"""

from __future__ import annotations

import argparse
import json
import math
import os
from glob import glob
from typing import Any, Dict, Iterable, List, Optional, Tuple


def _safe_int(x: Any) -> Optional[int]:
    try:
        if x is None:
            return None
        return int(x)
    except Exception:
        return None


def _percentile(sorted_xs: List[int], p: float) -> Optional[float]:
    if not sorted_xs:
        return None
    if p <= 0:
        return float(sorted_xs[0])
    if p >= 1:
        return float(sorted_xs[-1])
    i = int(round((len(sorted_xs) - 1) * p))
    i = max(0, min(i, len(sorted_xs) - 1))
    return float(sorted_xs[i])


def summarize(xs: List[int], name: str) -> Dict[str, Any]:
    if not xs:
        return {"name": name, "n": 0}
    xs_sorted = sorted(xs)
    n = len(xs_sorted)
    mean = float(sum(xs_sorted)) / float(n)
    # 方差用两遍法，避免溢出；对长度数据足够稳定
    var = float(sum((x - mean) ** 2 for x in xs_sorted)) / float(n)
    std = math.sqrt(var)
    out: Dict[str, Any] = {
        "name": name,
        "n": n,
        "min": int(xs_sorted[0]),
        "max": int(xs_sorted[-1]),
        "mean": mean,
        "std": std,
        "p50": _percentile(xs_sorted, 0.50),
        "p90": _percentile(xs_sorted, 0.90),
        "p95": _percentile(xs_sorted, 0.95),
        "p99": _percentile(xs_sorted, 0.99),
    }
    return out


def make_histogram(xs: List[int], *, bin_size: int, max_bins: int) -> Dict[str, Any]:
    """
    简单等宽直方图：bucket = (x // bin_size) * bin_size
    """
    if not xs:
        return {"bin_size": bin_size, "bins": []}
    if bin_size <= 0:
        raise ValueError("bin_size must be > 0")

    counts: Dict[int, int] = {}
    for x in xs:
        b = (int(x) // bin_size) * bin_size
        counts[b] = counts.get(b, 0) + 1

    items = sorted(counts.items(), key=lambda kv: kv[0])
    if max_bins > 0 and len(items) > max_bins:
        # 合并尾部到最后一桶，避免输出过长
        head = items[: max_bins - 1]
        tail = items[max_bins - 1 :]
        tail_cnt = sum(c for _, c in tail)
        tail_start = tail[0][0]
        head.append((tail_start, tail_cnt))
        items = head

    return {
        "bin_size": bin_size,
        "bins": [{"start": int(k), "count": int(v)} for k, v in items],
    }


def top_k_multiset(values: List[int], k: int) -> Tuple[List[int], Dict[str, Any]]:
    """
    从 values 中按出现频次取出 k 个元素，返回一个长度为 k 的“多重集合”（允许重复）。
    这是在没有 request_id 的情况下，尽量恢复“请求级长度分布”的启发式方法。
    """
    if k <= 0:
        return [], {"warning": "k<=0"}
    if not values:
        return [], {"warning": "empty"}
    freq: Dict[int, int] = {}
    for v in values:
        freq[int(v)] = freq.get(int(v), 0) + 1
    # 按频次降序、长度升序稳定排序
    items = sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))
    out: List[int] = []
    for v, c in items:
        take = min(c, k - len(out))
        out.extend([int(v)] * take)
        if len(out) >= k:
            break
    meta: Dict[str, Any] = {
        "distinct": len(items),
        "requested": k,
        "returned": len(out),
        "top_items": [{"value": int(v), "count": int(c)} for v, c in items[: min(20, len(items))]],
    }
    if len(out) != k:
        meta["warning"] = "not_enough_values_to_fill_k"
    return out, meta


def iter_layer0_records(path: str) -> Iterable[Tuple[str, Dict[str, Any]]]:
    """
    迭代一个文件中每个 step 的 layer0 记录。
    step 边界：layer_idx 从非 0 变回 0，或者 phase 发生变化。
    """
    prev_phase: Optional[str] = None
    prev_layer: Optional[int] = None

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
            if phase not in ("prefill", "decode"):
                continue
            layer_idx = _safe_int(rec.get("layer_idx"))
            if layer_idx is None:
                continue

            # 只输出每个 step 的 layer0：因此仅在 layer_idx==0 时 yield
            if layer_idx == 0:
                # 粗略检查 step 递进：phase 切换时也算新 step
                # 这里不需要显式 step_id，只要抽样一致
                yield phase, rec

            prev_phase = phase
            prev_layer = layer_idx


def choose_trace_files(paths: List[str], *, use_all_ranks: bool) -> List[str]:
    if use_all_ranks:
        return paths
    # 默认只取一个 rank，避免 dp/tp/ep 多份重复统计
    return [sorted(paths)[0]] if paths else []


def choose_one_per_dp(paths: List[str]) -> List[str]:
    """
    选择每个 dp 只取一个文件（优先 tp 最小、ep 最小），用于 DP 把请求分片时合并统计且不重复。
    依赖文件名形如：...dp{d}-tp{t}-ep{e}.jsonl
    """
    import re

    pat = re.compile(r"\.dp(\d+)-tp(\d+)-ep(\d+)\.jsonl$")
    best: Dict[int, Tuple[int, int, str]] = {}
    for p in paths:
        m = pat.search(p)
        if not m:
            continue
        dp = int(m.group(1))
        tp = int(m.group(2))
        ep = int(m.group(3))
        cur = best.get(dp)
        if cur is None or (tp, ep) < (cur[0], cur[1]):
            best[dp] = (tp, ep, p)
    return [best[dp][2] for dp in sorted(best.keys())]

def parse_dp_from_filename(path: str) -> Optional[int]:
    # 形如：...dp0-tp0-ep0.jsonl
    import re

    m = re.search(r"\.dp(\d+)-tp\d+-ep\d+\.jsonl$", path)
    if not m:
        return None
    try:
        return int(m.group(1))
    except Exception:
        return None


def recover_final_lengths_by_decode_dropout(
    layer0_records: Iterable[Tuple[str, Dict[str, Any]]],
    *,
    expect_num_requests: int,
) -> Dict[str, Any]:
    """
    在没有 request_id 的情况下，利用 decode 阶段“请求会从 batch 中消失”的性质，
    恢复每个请求的最终总长度（tokens）与生成长度（tokens）。

    关键观察（vLLM 常见实现）：
      - decode 每一步对仍在 batch 的请求生成 1 token
      - 下一步的 context_lens == 上一步的 seq_lens（对仍在 batch 的请求）
      - 当请求结束，它会从下一步的 context_lens/seq_lens 列表里消失

    我们在 decode layer0 上维护一个 multiset 状态：
      state[s] = list(prompt_len)   # 当前 seq_len == s 的请求，其 prompt_len 分别是多少

    每步用新一轮的 context_lens 作为“仍存活请求的上一轮 seq_len”，逐个从 state 里弹出并推进到 s+1。
    state 中剩余的就是“刚结束”的请求，它们的 final_total_len 就是 s。
    """

    # state: current_seq_len -> list[prompt_len]
    state: Dict[int, List[int]] = {}
    finals_total: List[int] = []
    finals_generated: List[int] = []

    decode_seen = 0
    init_done = False

    arrivals = 0
    mismatches = 0

    for phase, rec in layer0_records:
        if phase != "decode":
            continue
        decode_seen += 1
        attn = rec.get("attn") or {}
        context_lens = attn.get("context_lens") or []
        if not isinstance(context_lens, list):
            continue

        # 初始化：第一条 decode 记录里，context_lens 通常就是 prompt_len（该 step 中每个请求一份）
        # 但注意：在实际调度里，64 个请求可能分批进入 decode；因此后续 step 里也可能出现“新请求进入”。
        if not init_done:
            for c in context_lens:
                if not isinstance(c, int) or c < 0:
                    continue
                s = int(c) + 1  # decode 第一步后 seq_len = context + 1
                state.setdefault(s, []).append(int(c))
            init_done = True
            continue

        # 推进一步：新一轮的 context_lens 应该等于上一轮仍存活请求的 seq_len
        new_state: Dict[int, List[int]] = {}

        for c in context_lens:
            if not isinstance(c, int) or c < 0:
                continue
            prev_s = int(c)
            bucket = state.get(prev_s)
            if bucket:
                prompt_len = bucket.pop()
                new_state.setdefault(prev_s + 1, []).append(prompt_len)
            else:
                # 没匹配到：把它视为“新请求进入 decode”
                # prompt_len 就是它第一次出现在 decode 时的 context_len
                arrivals += 1
                new_state.setdefault(prev_s + 1, []).append(prev_s)

        # 这一轮未被消费的 state，就是刚结束的请求
        for s, prompts in state.items():
            for p in prompts:
                finals_total.append(int(s))
                finals_generated.append(int(s - p))

        state = new_state

    # 文件结束时仍在 state 里的请求：无法确认是否“已结束”
    # 但如果 trace 覆盖了整个过程，state 应该为空；否则把它们作为 censored 输出。
    censored_total: List[int] = []
    censored_generated: List[int] = []
    for s, prompts in state.items():
        for p in prompts:
            censored_total.append(int(s))
            censored_generated.append(int(s - p))

    meta: Dict[str, Any] = {
        "decode_layer0_steps_seen": decode_seen,
        "finalized_requests": len(finals_total),
        "censored_requests": len(censored_total),
        "arrivals_inferred": arrivals,
        "mismatches": mismatches,
        "expect_num_requests": int(expect_num_requests),
        "note": "finalized_requests should be == expect_num_requests if the trace spans until all requests finish decoding.",
    }

    return {
        "meta": meta,
        "final_total_len": summarize(finals_total, "request_final_total_len"),
        "final_generated_len": summarize(finals_generated, "request_final_generated_len"),
        "censored_total_len": summarize(censored_total, "censored_total_len"),
        "censored_generated_len": summarize(censored_generated, "censored_generated_len"),
        # 额外把原始样本带出来，便于画直方图/二次分析
        "_samples": {
            "final_total_len": finals_total,
            "final_generated_len": finals_generated,
            "censored_total_len": censored_total,
            "censored_generated_len": censored_generated,
        },
    }


def plot_hist_png(out_path: str, xs: List[int], title: str, bin_size: int) -> None:
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return
    if not xs:
        return

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=140)
    ax.hist(xs, bins=max(10, int(max(xs) // bin_size) + 1), color="#4C78A8")
    ax.set_title(title)
    ax.set_xlabel("length (tokens)")
    ax.set_ylabel("count")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--trace_glob",
        default="traces/input-unbalanced-64*.jsonl",
        help="trace jsonl glob（相对 repo 根目录）",
    )
    ap.add_argument(
        "--out",
        default="plots/length_distribution/length_distribution.json",
        help="输出 JSON 路径",
    )
    ap.add_argument(
        "--bin_size",
        type=int,
        default=128,
        help="直方图 bin 宽度（token）",
    )
    ap.add_argument(
        "--max_bins",
        type=int,
        default=200,
        help="直方图最多输出多少个 bin（尾部会合并）",
    )
    ap.add_argument(
        "--use_all_ranks",
        action="store_true",
        help="统计所有 rank 的 trace（可能重复计数）",
    )
    ap.add_argument(
        "--one_per_dp",
        action="store_true",
        help="每个 dp 只选一份 trace 合并统计（适用于 DP 把请求分片；不会重复）",
    )
    ap.add_argument(
        "--unique_requests",
        action="store_true",
        help="尽量按“请求级”去重统计（适用于固定请求数；需要设置 --num_requests）",
    )
    ap.add_argument(
        "--unique_requests_by_dropout",
        action="store_true",
        help="按 decode 阶段请求从 batch 消失(dropout)恢复每个请求的最终长度（推荐；不重复统计）",
    )
    ap.add_argument(
        "--per_dp_unique",
        action="store_true",
        help="在 --save_png 下，按每个 DP 单独画 unique 的两张直方图（需要能解析 dpX）",
    )
    ap.add_argument(
        "--num_requests",
        type=int,
        default=64,
        help="请求总数（--unique_requests 用）",
    )
    ap.add_argument(
        "--save_png",
        action="store_true",
        help="如果环境里有 matplotlib，同时保存直方图 PNG",
    )
    args = ap.parse_args()

    paths = sorted(glob(args.trace_glob))
    if not paths:
        raise SystemExit(f"No files matched: {args.trace_glob}")

    if args.one_per_dp and not args.use_all_ranks:
        selected = choose_one_per_dp(paths)
    else:
        selected = choose_trace_files(paths, use_all_ranks=bool(args.use_all_ranks))
    if not selected:
        raise SystemExit("No trace files selected.")

    # time-weighted（原始）
    prompt_lens: List[int] = []
    decode_total_lens: List[int] = []
    decode_generated_lens: List[int] = []

    # unique_requests（启发式请求级）
    prefill_seq_lens_all: List[int] = []
    decode_generated_all: List[int] = []

    layer0_cache: List[Tuple[str, Dict[str, Any]]] = []
    for p in selected:
        for phase, rec in iter_layer0_records(p):
            layer0_cache.append((phase, rec))
            attn = rec.get("attn") or {}
            if phase == "prefill":
                q = attn.get("query_lens") or []
                if isinstance(q, list):
                    prompt_lens.extend([int(x) for x in q if isinstance(x, int) and x >= 0])
                s0 = attn.get("seq_lens") or []
                if isinstance(s0, list):
                    prefill_seq_lens_all.extend([int(x) for x in s0 if isinstance(x, int) and x >= 0])
            else:  # decode
                s = attn.get("seq_lens") or []
                c = attn.get("context_lens") or []
                if isinstance(s, list):
                    decode_total_lens.extend([int(x) for x in s if isinstance(x, int) and x >= 0])
                if isinstance(s, list) and isinstance(c, list) and len(s) == len(c):
                    for si, ci in zip(s, c):
                        if isinstance(si, int) and isinstance(ci, int) and si >= ci >= 0:
                            decode_generated_lens.append(int(si - ci))
                            decode_generated_all.append(int(si - ci))

    out: Dict[str, Any] = {
        "trace_glob": args.trace_glob,
        "selected_files": selected,
        "notes": [
            "Lengths are sampled once per step (layer0 only) to avoid per-layer amplification.",
            "decode_* distributions are time-weighted (no request_id in trace).",
            "If you set --use_all_ranks, results may be multiplied by number of ranks.",
        ],
        "prompt_len": summarize(prompt_lens, "prefill_prompt_len"),
        "decode_total_len": summarize(decode_total_lens, "decode_seq_len"),
        "decode_generated_len": summarize(decode_generated_lens, "decode_generated_len"),
        "unique_requests": {},
        "unique_requests_by_dropout": {},
        "histograms": {
            "prompt_len": make_histogram(prompt_lens, bin_size=int(args.bin_size), max_bins=int(args.max_bins)),
            "decode_total_len": make_histogram(
                decode_total_lens, bin_size=int(args.bin_size), max_bins=int(args.max_bins)
            ),
            "decode_generated_len": make_histogram(
                decode_generated_lens, bin_size=int(args.bin_size), max_bins=int(args.max_bins)
            ),
        },
        "histograms_unique_requests": {},
    }

    if args.unique_requests:
        k = int(args.num_requests)
        uniq_prompt, meta = top_k_multiset(prefill_seq_lens_all, k)
        uniq_out: Dict[str, Any] = {
            "mode": "heuristic_topk_multiset_from_prefill_seq_lens",
            "num_requests": k,
            "prompt_len": summarize(uniq_prompt, "request_prompt_len"),
            "prompt_len_meta": meta,
        }

        # 如果 decode 单步增量恒为 1（你当前 trace 就是这样），则每个请求的“总长度”≈prompt+1
        gen_max = max(decode_generated_all) if decode_generated_all else None
        gen_min = min(decode_generated_all) if decode_generated_all else None
        uniq_out["decode_generated_len_overall"] = {
            "min": gen_min,
            "max": gen_max,
            "note": "overall distribution across decode (time-weighted), used only to decide if +1 approximation is safe",
        }
        if gen_min == gen_max == 1:
            uniq_total = [int(x) + 1 for x in uniq_prompt]
            uniq_out["output_total_len"] = summarize(uniq_total, "request_output_total_len_approx")
            uniq_out["output_total_len_note"] = "Approximated as prompt_len + 1 because decode_generated_len is always 1."
        else:
            uniq_out["warning"] = (
                "decode_generated_len is not constant 1; cannot recover per-request final output lengths without request_id."
            )

        out["unique_requests"] = uniq_out

    if args.unique_requests_by_dropout:
        uniq = recover_final_lengths_by_decode_dropout(
            layer0_cache,
            expect_num_requests=int(args.num_requests),
        )
        out["unique_requests_by_dropout"] = uniq
        samples = (uniq.get("_samples") or {}) if isinstance(uniq, dict) else {}
        finals_total = samples.get("final_total_len") or []
        finals_gen = samples.get("final_generated_len") or []
        if isinstance(finals_total, list) and isinstance(finals_gen, list):
            out["histograms_unique_requests"] = {
                "final_total_len": make_histogram(
                    [int(x) for x in finals_total if isinstance(x, int)],
                    bin_size=int(args.bin_size),
                    max_bins=int(args.max_bins),
                ),
                "final_generated_len": make_histogram(
                    [int(x) for x in finals_gen if isinstance(x, int)],
                    bin_size=int(args.bin_size),
                    max_bins=int(args.max_bins),
                ),
            }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    if args.save_png:
        out_dir = os.path.dirname(args.out)
        plot_hist_png(
            os.path.join(out_dir, "prompt_len_hist.png"),
            prompt_lens,
            "prefill prompt length distribution (layer0 sampling)",
            int(args.bin_size),
        )
        plot_hist_png(
            os.path.join(out_dir, "decode_total_len_hist.png"),
            decode_total_lens,
            "decode total seq length distribution (layer0 sampling)",
            int(args.bin_size),
        )
        plot_hist_png(
            os.path.join(out_dir, "decode_generated_len_hist.png"),
            decode_generated_lens,
            "decode generated length distribution (layer0 sampling)",
            int(args.bin_size),
        )

        # unique_requests_by_dropout 的请求级直方图
        if isinstance(out.get("unique_requests_by_dropout"), dict):
            samp = (out["unique_requests_by_dropout"].get("_samples") or {})  # type: ignore[index]
            finals_total = samp.get("final_total_len") or []
            finals_gen = samp.get("final_generated_len") or []
            if isinstance(finals_total, list) and finals_total:
                plot_hist_png(
                    os.path.join(out_dir, "unique_final_total_len_hist.png"),
                    [int(x) for x in finals_total if isinstance(x, int)],
                    "unique requests: final total length (dropout recovery)",
                    int(args.bin_size),
                )
            if isinstance(finals_gen, list) and finals_gen:
                plot_hist_png(
                    os.path.join(out_dir, "unique_final_generated_len_hist.png"),
                    [int(x) for x in finals_gen if isinstance(x, int)],
                    "unique requests: final generated length (dropout recovery)",
                    int(args.bin_size),
                )

        # per-dp unique：每个 DP 单独恢复 & 出图
        if args.per_dp_unique:
            # 只在 selected_files 能解析出 dp 时生效
            dp_files: Dict[int, str] = {}
            for p in selected:
                dp = parse_dp_from_filename(p)
                if dp is None:
                    continue
                dp_files[dp] = p

            for dp, p in sorted(dp_files.items()):
                layer0 = list(iter_layer0_records(p))
                uniq_dp = recover_final_lengths_by_decode_dropout(
                    layer0,
                    expect_num_requests=max(1, int(args.num_requests // max(1, len(dp_files)))),
                )
                samp = (uniq_dp.get("_samples") or {}) if isinstance(uniq_dp, dict) else {}
                finals_total = samp.get("final_total_len") or []
                finals_gen = samp.get("final_generated_len") or []
                if isinstance(finals_total, list) and finals_total:
                    plot_hist_png(
                        os.path.join(out_dir, f"unique_final_total_len_hist_dp{dp}.png"),
                        [int(x) for x in finals_total if isinstance(x, int)],
                        f"DP{dp}: unique requests final total length",
                        int(args.bin_size),
                    )
                if isinstance(finals_gen, list) and finals_gen:
                    plot_hist_png(
                        os.path.join(out_dir, f"unique_final_generated_len_hist_dp{dp}.png"),
                        [int(x) for x in finals_gen if isinstance(x, int)],
                        f"DP{dp}: unique requests final generated length",
                        int(args.bin_size),
                    )

    print(f"Done. Wrote: {args.out}")


if __name__ == "__main__":
    main()

