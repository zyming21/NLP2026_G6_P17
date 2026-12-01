"""
借鉴 D 组第 6 页的统计口径：Wilson 95% 置信区间 + McNemar 精确检验
=================================================================
只读逐题结果，不调用模型、不改动实验配置。

用法：
  # 单个结果文件
  python b_stats_report.py --files results/B_test50_per_item.jsonl
  # 修正前后对照（同题配对）
  python b_stats_report.py --files results/B_test50_per_item.jsonl \
      results/B_test50_v2_per_item.jsonl --out results/B_统计检验.md

输出：每个条件的准确率与 Wilson CI；每个配对的净增与 McNemar exact p；
     若给两份文件，额外给「同一题上 v1→v2 的正确性转移」及显著性。
"""
from __future__ import annotations

import argparse
import math
import sys
from itertools import combinations

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import b_config as C
from b_common import read_jsonl, write_text
from scipy.stats import binomtest

LABELS = {
    "direct": "①直接回答", "two_stage_A": "②两阶段CoT",
    "single_stage_A": "③单阶段消融", "two_stage_B": "④两阶段CoT(B)",
}


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, center - half), min(1.0, center + half)


def mcnemar(only_a: int, only_b: int) -> float:
    disc = only_a + only_b
    if disc == 0:
        return 1.0
    return float(binomtest(min(only_a, only_b), disc, 0.5).pvalue)


def load(path):
    rows = read_jsonl(path)
    return {r["sample_id"]: r for r in rows}


def conds_of(data):
    out = []
    for c in C.CONDITIONS:
        if any(c in r["conditions"] for r in data.values()):
            out.append(c)
    return out


def section_accuracy(data, path, conds):
    n = len(data)
    lines = [f"## {path}｜准确率与 Wilson 95% CI（n={n}）", "",
             "| 条件 | 正确 | 准确率 | 95% CI |", "|---|---|---|---|"]
    for c in conds:
        vals = [r["conditions"][c] for r in data.values() if c in r["conditions"]]
        k = sum(bool(v["correct"]) for v in vals)
        lo, hi = wilson(k, len(vals))
        lines.append(f"| {LABELS.get(c, c)} | {k}/{len(vals)} | {k/len(vals)*100:.1f}% | "
                     f"[{lo*100:.1f}, {hi*100:.1f}] |")
    return lines


def section_pairs(data, path, conds):
    lines = [f"### 同题配对差异（McNemar 精确检验）", "",
             "| 对比 | 都对 | 仅前者对 | 仅后者对 | 都错 | 后者净增 | p |",
             "|---|---|---|---|---|---|---|"]
    for a, b in [("direct", "two_stage_A"), ("two_stage_A", "single_stage_A"),
                 ("direct", "single_stage_A"), ("two_stage_A", "two_stage_B")]:
        if a not in conds or b not in conds:
            continue
        both = oa = ob = neither = 0
        for r in data.values():
            if a not in r["conditions"] or b not in r["conditions"]:
                continue
            ca, cb = r["conditions"][a]["correct"], r["conditions"][b]["correct"]
            if ca and cb: both += 1
            elif ca: oa += 1
            elif cb: ob += 1
            else: neither += 1
        p = mcnemar(oa, ob)
        lines.append(f"| {LABELS.get(a,a)} → {LABELS.get(b,b)} | {both} | {oa} | {ob} | "
                     f"{neither} | {ob-oa:+d} | {p:.4g} |")
    return lines + ["", "> p 为双侧 McNemar 精确二项检验，只使用不一致对（仅前者对 / 仅后者对）。", ""]


def section_version(base, rev, conds):
    common = sorted(set(base) & set(rev), key=lambda x: (isinstance(x, str), x))
    lines = [f"## 修正前后同题对照（共同样本 {len(common)} 题）", "",
             "| 条件 | v1→v2 转对 | v1→v2 转错 | 净增 | p | v1 准确率 | v2 准确率 |",
             "|---|---|---|---|---|---|---|"]
    for c in conds:
        gain = loss = 0
        k1 = k2 = 0
        for sid in common:
            if c not in base[sid]["conditions"] or c not in rev[sid]["conditions"]:
                continue
            a = bool(base[sid]["conditions"][c]["correct"])
            b = bool(rev[sid]["conditions"][c]["correct"])
            k1 += int(a); k2 += int(b)
            if not a and b: gain += 1
            elif a and not b: loss += 1
        n = len(common)
        lines.append(f"| {LABELS.get(c,c)} | {gain} | {loss} | {gain-loss:+d} | "
                     f"{mcnemar(loss, gain):.4g} | {k1/n*100:.1f}% | {k2/n*100:.1f}% |")
    return lines + ["", "> 「转对 / 转错」为同一道题上 v1→v2 的正确性变化；"
                    "p 为双侧 McNemar 精确检验。", ""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="+", required=True)
    ap.add_argument("--out", default=str(C.RESULTS_DIR / "B_统计检验.md"))
    args = ap.parse_args()

    datasets = [(p, load(p)) for p in args.files]
    lines = ["# 成员 B 统计检验（借鉴 D 组第 6 页口径）", "",
             "- Wilson 95% 置信区间用于单组准确率；McNemar 精确检验用于同题配对差异",
             "- 只读取逐题结果，不调用模型、不改配置；p 值为双侧精确二项检验", ""]
    for p, data in datasets:
        conds = conds_of(data)
        lines += section_accuracy(data, p, conds) + [""]
        lines += section_pairs(data, p, conds)
    if len(datasets) >= 2:
        conds = [c for c in C.CONDITIONS
                 if all(any(c in r["conditions"] for r in d.values()) for _, d in datasets[:2])]
        lines += section_version(datasets[0][1], datasets[1][1], conds)
    write_text(args.out, "\n".join(lines) + "\n")
    print("\n".join(lines[:40]))
    print("...\n报告 ->", args.out)


if __name__ == "__main__":
    main()
