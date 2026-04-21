#!/usr/bin/env python3
"""
Mix two datasets (ShareGPT JSON + LongBench folder) into a single prompt/completion
JSONL.
python tools/mix_unbalanced_prompt_completion.py   --sharegpt /nfs/shared_LLM_dataset/ShareGPT_Vicuna_unfiltered/ShareGPT_V3_unfiltered_cleaned_split.json   --longbench /nfs2/jhe/LongBench/data   --out mixed_pool_bucketed.jsonl   --tokenizer /nfs/shared_LLM_model/Qwen/Qwen3-30B-A3B   --from-sharegpt 20000 --from-longbench 20000   --pool-first   --prompt-cut 2048 --completion-cut 512   --pool-ll 16 --pool-sl 16 --pool-ls 16 --pool-ss 16   --shuffle   --scatter mixed_pool_bucketed_scatter.png

Two selection modes:
- Unbalanced (default): favor samples with highly imbalanced input/output lengths.
- Bucketed: pick from 4 buckets (LL/SL/LS/SS) by thresholds.

Design goals:
- Robust to minor schema variations.
- Prefer token-based lengths when a tokenizer is provided; fall back to char length.
- Deterministic sampling via --seed.

Example:
  .venv/bin/python tools/mix_unbalanced_prompt_completion.py \
    --sharegpt ShareGPT_V3_unfiltered_cleaned_split.json \
    --longbench /nfs2/jhe/LongBench/data \
    --out mixed_unbalanced.jsonl \
    --from-sharegpt 2000 \
    --from-longbench 2000 \
    --keep-sharegpt 200 \
    --keep-longbench 200 \
    --tokenizer /nfs/shared_LLM_model/Qwen/Qwen3-30B-A3B

Bucketed example (take 200 from each quadrant per source):
  .venv/bin/python tools/mix_unbalanced_prompt_completion.py \
    --sharegpt ShareGPT_V3_unfiltered_cleaned_split.json \
    --longbench /nfs2/jhe/LongBench/data \
    --out mixed_bucketed.jsonl \
    --tokenizer /nfs/shared_LLM_model/Qwen/Qwen3-30B-A3B \
    --prompt-cut 2048 --completion-cut 512 \
    --sharegpt-ll 200 --sharegpt-sl 200 --sharegpt-ls 200 --sharegpt-ss 200 \
    --longbench-ll 200 --longbench-sl 200 --longbench-ls 200 --longbench-ss 200 \
    --shuffle
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple


JsonDict = Dict[str, Any]


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _iter_jsonl(path: Path) -> Iterator[JsonDict]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def _safe_str(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    return json.dumps(x, ensure_ascii=False)


def _normalize_whitespace(s: str) -> str:
    return s.replace("\r\n", "\n").replace("\r", "\n").strip()


def _as_prompt_completion_from_longbench_obj(obj: JsonDict) -> Optional[Tuple[str, str]]:
    # Common schemas observed across benchmarks.
    if "prompt" in obj and "completion" in obj:
        return _safe_str(obj["prompt"]), _safe_str(obj["completion"])
    if "input" in obj and "output" in obj:
        return _safe_str(obj["input"]), _safe_str(obj["output"])
    if "question" in obj and "answer" in obj:
        return _safe_str(obj["question"]), _safe_str(obj["answer"])
    if "context" in obj and "question" in obj and ("answer" in obj or "output" in obj):
        ctx = _safe_str(obj["context"])
        q = _safe_str(obj["question"])
        a = _safe_str(obj.get("answer", obj.get("output", "")))
        prompt = f"{ctx}\n\nQuestion:\n{q}".strip()
        return prompt, a
    if "instruction" in obj and ("output" in obj or "response" in obj):
        inst = _safe_str(obj["instruction"])
        inp = _safe_str(obj.get("input", ""))
        out = _safe_str(obj.get("output", obj.get("response", "")))
        prompt = inst if not inp else f"{inst}\n\n{inp}"
        return prompt, out
    return None


def _sharegpt_pick_pairs(conversations: Sequence[JsonDict]) -> List[Tuple[str, str]]:
    """
    Extract multiple (prompt, completion) pairs from a ShareGPT conversation.
    We prefer user->assistant adjacent turns.
    """
    pairs: List[Tuple[str, str]] = []

    def role(x: JsonDict) -> str:
        return str(x.get("from") or x.get("role") or "").lower()

    def text(x: JsonDict) -> str:
        return _safe_str(x.get("value", x.get("content", "")))

    for i in range(len(conversations) - 1):
        a, b = conversations[i], conversations[i + 1]
        ra, rb = role(a), role(b)
        if ra in ("human", "user") and rb in ("gpt", "assistant"):
            p, c = _normalize_whitespace(text(a)), _normalize_whitespace(text(b))
            if p and c:
                pairs.append((p, c))
    return pairs


def _as_prompt_completion_from_sharegpt_obj(obj: JsonDict) -> List[Tuple[str, str]]:
    conv = obj.get("conversations") or obj.get("conversation") or obj.get("messages")
    if isinstance(conv, list) and conv:
        # Try adjacent pairs first.
        pairs = _sharegpt_pick_pairs(conv)
        if pairs:
            return pairs

        # Fallback: if it already is prompt/completion-like.
        if "prompt" in obj and "completion" in obj:
            p = _normalize_whitespace(_safe_str(obj["prompt"]))
            c = _normalize_whitespace(_safe_str(obj["completion"]))
            return [(p, c)] if p and c else []

    return []


class LengthFn:
    def __init__(self, tokenizer_name_or_path: Optional[str]):
        self._tok = None
        if tokenizer_name_or_path:
            try:
                from transformers import AutoTokenizer  # type: ignore
            except Exception as e:  # pragma: no cover
                raise SystemExit(
                    "需要用 token 计数时请先安装 transformers，或不传 --tokenizer 改用字符长度。"
                ) from e

            self._tok = AutoTokenizer.from_pretrained(
                tokenizer_name_or_path,
                trust_remote_code=True,
                use_fast=True,
            )

    def __call__(self, text: str) -> int:
        text = text or ""
        if self._tok is None:
            return len(text)
        # Some tokenizers can return empty lists for empty strings.
        return int(len(self._tok.encode(text, add_special_tokens=False)))


def imbalance_score(a: int, b: int, mode: str) -> float:
    """
    Larger is "more unbalanced".
    - abs: |a-b|
    - ratio: max(a,b)/max(1,min(a,b))
    - hybrid: abs * log(1+ratio)
    """
    if mode == "abs":
        return float(abs(a - b))
    lo = min(a, b)
    hi = max(a, b)
    ratio = hi / max(1, lo)
    if mode == "ratio":
        return float(ratio)
    # hybrid
    return float(abs(a - b) * math.log1p(ratio))


@dataclass(frozen=True)
class Sample:
    prompt: str
    completion: str
    prompt_len: int
    completion_len: int
    score: float
    source: str


def _dedup_key(prompt: str, completion: str) -> str:
    # Cheap dedup key; avoids exploding memory.
    return f"{hash(prompt)}:{hash(completion)}"


def _reservoir_sample(
    it: Iterable[Tuple[str, str]],
    k: int,
    rng: random.Random,
) -> List[Tuple[str, str]]:
    if k <= 0:
        return []
    out: List[Tuple[str, str]] = []
    n = 0
    for item in it:
        n += 1
        if len(out) < k:
            out.append(item)
            continue
        j = rng.randrange(n)
        if j < k:
            out[j] = item
    return out


def load_sharegpt_pairs(path: Path) -> Iterator[Tuple[str, str]]:
    data = _read_json(path)
    if isinstance(data, dict):
        # Some variants wrap the list under a key.
        for key in ("data", "train", "samples"):
            if key in data and isinstance(data[key], list):
                data = data[key]
                break

    if not isinstance(data, list):
        raise SystemExit(f"ShareGPT 文件格式不符合预期：{path}")

    for obj in data:
        if not isinstance(obj, dict):
            continue
        for p, c in _as_prompt_completion_from_sharegpt_obj(obj):
            p, c = _normalize_whitespace(p), _normalize_whitespace(c)
            if p and c:
                yield p, c


def load_longbench_pairs(folder: Path) -> Iterator[Tuple[str, str]]:
    # Walk all json/jsonl under folder.
    for path in sorted(folder.rglob("*")):
        if path.is_dir():
            continue
        if path.suffix not in (".jsonl", ".json"):
            continue
        try:
            if path.suffix == ".jsonl":
                for obj in _iter_jsonl(path):
                    pc = _as_prompt_completion_from_longbench_obj(obj)
                    if pc is None:
                        continue
                    p, c = pc
                    p, c = _normalize_whitespace(p), _normalize_whitespace(c)
                    if p and c:
                        yield p, c
            else:
                data = _read_json(path)
                if isinstance(data, list):
                    for obj in data:
                        if not isinstance(obj, dict):
                            continue
                        pc = _as_prompt_completion_from_longbench_obj(obj)
                        if pc is None:
                            continue
                        p, c = pc
                        p, c = _normalize_whitespace(p), _normalize_whitespace(c)
                        if p and c:
                            yield p, c
        except Exception:
            # Ignore files we can't parse; LongBench dirs sometimes include misc metadata.
            continue


def select_most_unbalanced(
    pairs: Sequence[Tuple[str, str]],
    length_fn: LengthFn,
    keep: int,
    score_mode: str,
    source: str,
) -> List[Sample]:
    samples: List[Sample] = []
    seen: set[str] = set()
    for p, c in pairs:
        key = _dedup_key(p, c)
        if key in seen:
            continue
        seen.add(key)
        pl = length_fn(p)
        cl = length_fn(c)
        sc = imbalance_score(pl, cl, score_mode)
        samples.append(
            Sample(
                prompt=p,
                completion=c,
                prompt_len=pl,
                completion_len=cl,
                score=sc,
                source=source,
            ))

    samples.sort(key=lambda s: s.score, reverse=True)
    return samples[: max(0, keep)]


def _bucket_name(prompt_len: int, completion_len: int, prompt_cut: int,
                 completion_cut: int) -> str:
    p_long = prompt_len >= prompt_cut
    c_long = completion_len >= completion_cut
    if p_long and c_long:
        return "ll"  # long prompt, long completion
    if (not p_long) and c_long:
        return "sl"  # short prompt, long completion
    if p_long and (not c_long):
        return "ls"  # long prompt, short completion
    return "ss"  # short prompt, short completion


def _build_samples(
    pairs: Sequence[Tuple[str, str]],
    length_fn: LengthFn,
    score_mode: str,
    source: str,
    max_context_len: Optional[int] = None,
) -> List[Sample]:
    samples: List[Sample] = []
    seen: set[str] = set()
    for p, c in pairs:
        key = _dedup_key(p, c)
        if key in seen:
            continue
        seen.add(key)
        pl = length_fn(p)
        cl = length_fn(c)
        if max_context_len is not None and (pl + cl) > max_context_len:
            continue
        sc = imbalance_score(pl, cl, score_mode)
        samples.append(
            Sample(prompt=p,
                   completion=c,
                   prompt_len=pl,
                   completion_len=cl,
                   score=sc,
                   source=source))
    return samples


def select_bucketed(
    pairs: Sequence[Tuple[str, str]],
    length_fn: LengthFn,
    score_mode: str,
    source: str,
    prompt_cut: int,
    completion_cut: int,
    keep_ll: int,
    keep_sl: int,
    keep_ls: int,
    keep_ss: int,
    rng: random.Random,
    max_context_len: Optional[int] = None,
) -> List[Sample]:
    """
    Pick from 4 buckets:
    - LL: prefer largest total length (prompt+completion)
    - SS: prefer smallest total length
    - SL / LS: prefer most unbalanced (by score_mode)
    """
    all_samples = _build_samples(
        pairs,
        length_fn=length_fn,
        score_mode=score_mode,
        source=source,
        max_context_len=max_context_len,
    )

    buckets: Dict[str, List[Sample]] = {"ll": [], "sl": [], "ls": [], "ss": []}
    for s in all_samples:
        buckets[_bucket_name(s.prompt_len, s.completion_len, prompt_cut,
                             completion_cut)].append(s)

    def pick(bucket: str, n: int) -> List[Sample]:
        if n <= 0:
            return []
        xs = buckets[bucket]
        if not xs:
            return []
        if bucket == "ll":
            xs.sort(key=lambda s: (s.prompt_len + s.completion_len), reverse=True)
        elif bucket == "ss":
            xs.sort(key=lambda s: (s.prompt_len + s.completion_len))
        else:
            xs.sort(key=lambda s: s.score, reverse=True)
        chosen = xs[: min(n, len(xs))]
        # If there are ties / many similar items, randomize within the top 2n a bit.
        if len(xs) > len(chosen):
            top = xs[: min(len(xs), max(len(chosen), 2 * len(chosen)))]
            rng.shuffle(top)
            chosen = top[: min(n, len(top))]
        return chosen

    return [
        *pick("ll", keep_ll),
        *pick("sl", keep_sl),
        *pick("ls", keep_ls),
        *pick("ss", keep_ss),
    ]


def select_most_unbalanced_from_samples(samples: Sequence[Sample],
                                       keep: int) -> List[Sample]:
    xs = list(samples)
    xs.sort(key=lambda s: s.score, reverse=True)
    return xs[: max(0, keep)]


def select_bucketed_from_samples(
    samples: Sequence[Sample],
    *,
    prompt_cut: int,
    completion_cut: int,
    keep_ll: int,
    keep_sl: int,
    keep_ls: int,
    keep_ss: int,
    rng: random.Random,
) -> List[Sample]:
    buckets: Dict[str, List[Sample]] = {"ll": [], "sl": [], "ls": [], "ss": []}
    for s in samples:
        buckets[_bucket_name(s.prompt_len, s.completion_len, prompt_cut,
                             completion_cut)].append(s)

    def pick(bucket: str, n: int) -> List[Sample]:
        if n <= 0:
            return []
        xs = buckets[bucket]
        if not xs:
            return []
        if bucket == "ll":
            xs.sort(key=lambda s: (s.prompt_len + s.completion_len), reverse=True)
        elif bucket == "ss":
            xs.sort(key=lambda s: (s.prompt_len + s.completion_len))
        else:
            xs.sort(key=lambda s: s.score, reverse=True)
        chosen = xs[: min(n, len(xs))]
        if len(xs) > len(chosen):
            top = xs[: min(len(xs), max(len(chosen), 2 * len(chosen)))]
            rng.shuffle(top)
            chosen = top[: min(n, len(top))]
        return chosen

    return [
        *pick("ll", keep_ll),
        *pick("sl", keep_sl),
        *pick("ls", keep_ls),
        *pick("ss", keep_ss),
    ]


def _summarize(samples: Sequence[Sample]) -> JsonDict:
    if not samples:
        return {"count": 0}
    pls = [s.prompt_len for s in samples]
    cls = [s.completion_len for s in samples]
    diffs = [abs(a - b) for a, b in zip(pls, cls)]
    ratios = [max(a, b) / max(1, min(a, b)) for a, b in zip(pls, cls)]

    def q(v: List[float], p: float) -> float:
        v2 = sorted(v)
        idx = int(round((len(v2) - 1) * p))
        return float(v2[idx])

    return {
        "count": len(samples),
        "prompt_len": {"min": min(pls), "p50": q([float(x) for x in pls], 0.5), "p90": q([float(x) for x in pls], 0.9), "max": max(pls)},
        "completion_len": {"min": min(cls), "p50": q([float(x) for x in cls], 0.5), "p90": q([float(x) for x in cls], 0.9), "max": max(cls)},
        "abs_diff": {"min": min(diffs), "p50": q([float(x) for x in diffs], 0.5), "p90": q([float(x) for x in diffs], 0.9), "max": max(diffs)},
        "ratio": {"min": min(ratios), "p50": q(ratios, 0.5), "p90": q(ratios, 0.9), "max": max(ratios)},
    }


def write_scatter_png(
    samples: Sequence[Sample],
    out_png: Path,
    *,
    prompt_cut: Optional[int],
    completion_cut: Optional[int],
    title: str,
    alpha: float = 0.35,
    size: float = 8.0,
    log_axes: bool = False,
) -> None:
    """
    Save a 2D scatter plot of (prompt_len, completion_len).
    Colors by source; optionally draws bucket threshold lines.
    """
    if not samples:
        return
    try:
        import matplotlib.pyplot as plt  # type: ignore
    except Exception as e:  # pragma: no cover
        raise SystemExit("需要画散点图时请安装 matplotlib（例如：uv pip install matplotlib）。") from e

    # Group by source.
    by_source: Dict[str, List[Sample]] = {}
    for s in samples:
        by_source.setdefault(s.source, []).append(s)

    plt.figure(figsize=(8, 6), dpi=150)
    for src, xs in sorted(by_source.items(), key=lambda kv: kv[0]):
        plt.scatter(
            [s.prompt_len for s in xs],
            [s.completion_len for s in xs],
            s=size,
            alpha=alpha,
            label=src,
        )

    if prompt_cut is not None:
        plt.axvline(prompt_cut, linewidth=1.0, linestyle="--", color="gray", alpha=0.8)
    if completion_cut is not None:
        plt.axhline(completion_cut, linewidth=1.0, linestyle="--", color="gray", alpha=0.8)

    plt.xlabel("prompt_len")
    plt.ylabel("completion_len")
    plt.title(title)
    plt.legend(loc="best")
    plt.grid(True, linewidth=0.5, alpha=0.25)
    if log_axes:
        plt.xscale("log")
        plt.yscale("log")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sharegpt", type=str, required=True, help="ShareGPT JSON path")
    ap.add_argument("--longbench", type=str, required=True, help="LongBench data folder")
    ap.add_argument("--out", type=str, required=True, help="Output JSONL path")
    ap.add_argument("--seed", type=int, default=1234)

    ap.add_argument("--from-sharegpt", type=int, default=20000,
                    help="先从 ShareGPT 里随机看多少条 pair（越大越容易挑到极端不平衡样本）")
    ap.add_argument("--from-longbench", type=int, default=20000,
                    help="先从 LongBench 里随机看多少条 pair")
    ap.add_argument("--keep-sharegpt", type=int, default=500,
                    help="最终从 ShareGPT 保留多少条最不平衡的样本")
    ap.add_argument("--keep-longbench", type=int, default=500,
                    help="最终从 LongBench 保留多少条最不平衡的样本")

    ap.add_argument("--score-mode", type=str, default="hybrid", choices=["abs", "ratio", "hybrid"])
    ap.add_argument("--tokenizer", type=str, default=None,
                    help="可选：tokenizer 名称或路径（推荐传你的模型路径，用 token 计数更准）")

    ap.add_argument("--max-context-len", type=int, default=40000,
                    help="样本过滤：prompt_len + completion_len 不超过该值（token 优先；否则字符数）。默认 40000")

    ap.add_argument("--prompt-cut", type=int, default=None,
                    help="分桶阈值：prompt_len >= prompt_cut 视为长输入（启用四象限分桶时必填）")
    ap.add_argument("--completion-cut", type=int, default=None,
                    help="分桶阈值：completion_len >= completion_cut 视为长输出（启用四象限分桶时必填）")

    # Per-source bucket quotas. If any of these are set, bucketed mode is enabled.
    ap.add_argument("--sharegpt-ll", type=int, default=None)
    ap.add_argument("--sharegpt-sl", type=int, default=None)
    ap.add_argument("--sharegpt-ls", type=int, default=None)
    ap.add_argument("--sharegpt-ss", type=int, default=None)
    ap.add_argument("--longbench-ll", type=int, default=None)
    ap.add_argument("--longbench-sl", type=int, default=None)
    ap.add_argument("--longbench-ls", type=int, default=None)
    ap.add_argument("--longbench-ss", type=int, default=None)

    ap.add_argument("--shuffle", action="store_true", help="输出前打乱顺序")
    ap.add_argument("--scatter", type=str, default=None,
                    help="可选：输出 input/output 长度二维散点图 PNG 路径")
    ap.add_argument("--scatter-log", action="store_true",
                    help="可选：散点图使用 log 坐标（适合跨度很大时）")

    ap.add_argument("--pool-first", action="store_true",
                    help="先把两个数据集混到同一个候选池里，再做选择（全局分桶/全局 topK）")
    ap.add_argument("--keep-total", type=int, default=None,
                    help="pool-first + unbalanced 模式：全局保留多少条（忽略 keep-sharegpt/keep-longbench）")
    ap.add_argument("--pool-ll", type=int, default=None,
                    help="pool-first + bucketed 模式：全局 LL 配额（长输入长输出）")
    ap.add_argument("--pool-sl", type=int, default=None,
                    help="pool-first + bucketed 模式：全局 SL 配额（短输入长输出）")
    ap.add_argument("--pool-ls", type=int, default=None,
                    help="pool-first + bucketed 模式：全局 LS 配额（长输入短输出）")
    ap.add_argument("--pool-ss", type=int, default=None,
                    help="pool-first + bucketed 模式：全局 SS 配额（短输入短输出）")
    args = ap.parse_args()

    sharegpt_path = Path(args.sharegpt)
    longbench_dir = Path(args.longbench)
    out_path = Path(args.out)

    rng = random.Random(args.seed)
    length_fn = LengthFn(args.tokenizer)

    share_pairs = _reservoir_sample(load_sharegpt_pairs(sharegpt_path), args.from_sharegpt, rng)
    long_pairs = _reservoir_sample(load_longbench_pairs(longbench_dir), args.from_longbench, rng)

    bucketed_mode = any(
        x is not None for x in (
            args.sharegpt_ll, args.sharegpt_sl, args.sharegpt_ls, args.sharegpt_ss,
            args.longbench_ll, args.longbench_sl, args.longbench_ls, args.longbench_ss,
        ))

    pool_bucketed_mode = any(
        x is not None for x in (args.pool_ll, args.pool_sl, args.pool_ls, args.pool_ss))

    if args.pool_first:
        # Build a single pool of samples (keep source labels).
        share_samples = _build_samples(
            share_pairs,
            length_fn=length_fn,
            score_mode=args.score_mode,
            source="sharegpt",
            max_context_len=args.max_context_len,
        )
        long_samples = _build_samples(
            long_pairs,
            length_fn=length_fn,
            score_mode=args.score_mode,
            source="longbench",
            max_context_len=args.max_context_len,
        )
        pool_samples: List[Sample] = [*share_samples, *long_samples]

        if pool_bucketed_mode:
            if args.prompt_cut is None or args.completion_cut is None:
                raise SystemExit("pool-first + 分桶模式必须同时提供 --prompt-cut 与 --completion-cut")

            def nz(x: Optional[int]) -> int:
                return int(x or 0)

            mixed = select_bucketed_from_samples(
                pool_samples,
                prompt_cut=int(args.prompt_cut),
                completion_cut=int(args.completion_cut),
                keep_ll=nz(args.pool_ll),
                keep_sl=nz(args.pool_sl),
                keep_ls=nz(args.pool_ls),
                keep_ss=nz(args.pool_ss),
                rng=rng,
            )
            share_keep = [s for s in mixed if s.source == "sharegpt"]
            long_keep = [s for s in mixed if s.source == "longbench"]
        else:
            keep_total = int(args.keep_total
                             or (args.keep_sharegpt + args.keep_longbench))
            mixed = select_most_unbalanced_from_samples(pool_samples, keep=keep_total)
            share_keep = [s for s in mixed if s.source == "sharegpt"]
            long_keep = [s for s in mixed if s.source == "longbench"]

    elif bucketed_mode:
        if args.prompt_cut is None or args.completion_cut is None:
            raise SystemExit("启用四象限分桶时必须同时提供 --prompt-cut 与 --completion-cut")

        def nz(x: Optional[int]) -> int:
            return int(x or 0)

        share_keep = select_bucketed(
            share_pairs,
            length_fn=length_fn,
            score_mode=args.score_mode,
            source="sharegpt",
            prompt_cut=int(args.prompt_cut),
            completion_cut=int(args.completion_cut),
            keep_ll=nz(args.sharegpt_ll),
            keep_sl=nz(args.sharegpt_sl),
            keep_ls=nz(args.sharegpt_ls),
            keep_ss=nz(args.sharegpt_ss),
            rng=rng,
            max_context_len=args.max_context_len,
        )
        long_keep = select_bucketed(
            long_pairs,
            length_fn=length_fn,
            score_mode=args.score_mode,
            source="longbench",
            prompt_cut=int(args.prompt_cut),
            completion_cut=int(args.completion_cut),
            keep_ll=nz(args.longbench_ll),
            keep_sl=nz(args.longbench_sl),
            keep_ls=nz(args.longbench_ls),
            keep_ss=nz(args.longbench_ss),
            rng=rng,
            max_context_len=args.max_context_len,
        )
    else:
        share_keep = select_most_unbalanced(
            share_pairs,
            length_fn=length_fn,
            keep=args.keep_sharegpt,
            score_mode=args.score_mode,
            source="sharegpt",
        )
        long_keep = select_most_unbalanced(
            long_pairs,
            length_fn=length_fn,
            keep=args.keep_longbench,
            score_mode=args.score_mode,
            source="longbench",
        )

    if not args.pool_first:
        mixed = [*share_keep, *long_keep]
    if args.shuffle:
        rng.shuffle(mixed)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for s in mixed:
            f.write(json.dumps({"prompt": s.prompt, "completion": s.completion}, ensure_ascii=False) + "\n")

    scatter_path: Optional[Path] = Path(args.scatter) if args.scatter else None
    if scatter_path is not None:
        write_scatter_png(
            mixed,
            scatter_path,
            prompt_cut=args.prompt_cut,
            completion_cut=args.completion_cut,
            title=f"prompt_len vs completion_len (n={len(mixed)})",
            log_axes=bool(args.scatter_log),
        )

    stats = {
        "tokenizer": args.tokenizer or "(char_len)",
        "score_mode": args.score_mode,
        "mode": (
            "pool_bucketed" if (args.pool_first and pool_bucketed_mode) else
            "pool_unbalanced" if args.pool_first else
            "bucketed" if bucketed_mode else "unbalanced"
        ),
        "max_context_len": args.max_context_len,
        "prompt_cut": args.prompt_cut,
        "completion_cut": args.completion_cut,
        "sharegpt": _summarize(share_keep),
        "longbench": _summarize(long_keep),
        "mixed": _summarize(mixed),
        "out": str(out_path),
        "scatter": str(scatter_path) if scatter_path is not None else None,
    }
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

