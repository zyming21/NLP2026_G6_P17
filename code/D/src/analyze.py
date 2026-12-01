# -*- coding: utf-8 -*-
"""本分片分析：三组准确率、配对比较、解析失败与成本。

用法：python src/analyze.py --split formal
产出：outputs/<split>/table_main.{md,csv} / paired.json / summary.json /
      review_candidates.csv
"""
import argparse
import csv
import json
import math
import os
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

CONDS = ["direct", "two_stage", "single_stage"]
LABEL = {
    "direct": "① 直接回答",
    "two_stage": "② 两阶段 CoT",
    "single_stage": "③ 单阶段 CoT",
}


# ---------- 统计工具（无 scipy 依赖）----------
def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - m) / d, (c + m) / d)


def binom_exact_two_sided(b, c):
    """McNemar 精确检验（二项分布，双侧）。"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def mcnemar(rows_a, rows_b, id_key="item_id"):
    """returns dict with b, c, p"""
    A = {r[id_key]: r for r in rows_a}
    B = {r[id_key]: r for r in rows_b}
    b = c = both_right = both_wrong = 0
    for k in A:
        if k not in B:
            continue
        ca, cb = A[k]["correct"], B[k]["correct"]
        if ca and cb:
            both_right += 1
        elif ca and not cb:
            c += 1
        elif not ca and cb:
            b += 1
        else:
            both_wrong += 1
    return {"b_a_wrong_b_right": b, "c_a_right_b_wrong": c,
            "both_right": both_right, "both_wrong": both_wrong,
            "n": both_right + both_wrong + b + c,
            "p_exact": round(binom_exact_two_sided(b, c), 4)}


# ---------- 数据载入 ----------
def load_records(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def group(records):
    by_cond = defaultdict(list)
    for r in records:
        by_cond[r["condition"]].append(r)
    return by_cond


def cond_stats(rows):
    n = len(rows)
    k = sum(1 for r in rows if r["correct"])
    lo, hi = wilson(k, n)
    pf = sum(1 for r in rows if r["parse_fail"])
    tr = sum(1 for r in rows if r.get("truncated"))
    fb = sum(1 for r in rows if r.get("used_fallback"))
    calls = sum(r.get("n_calls", 1) for r in rows)
    ctok = sum((r.get("completion_tokens") or 0) for r in rows)
    ptok = sum((r.get("prompt_tokens") or 0) for r in rows)
    lat = sum((r.get("latency_s") or 0) for r in rows)
    err = sum(1 for r in rows if r.get("error"))
    return {
        "n": n, "correct": k, "acc": k / n if n else 0.0,
        "ci95": [round(lo, 4), round(hi, 4)],
        "parse_fail": pf,
        "parse_fail_rate": round(pf / n, 4) if n else 0.0,
        "truncated": tr,
        "used_fallback": fb,
        "calls": calls,
        "completion_tokens": ctok,
        "prompt_tokens": ptok,
        "avg_completion_tokens": round(ctok / n, 1) if n else 0.0,
        "total_latency_s": round(lat, 1),
        "avg_latency_s": round(lat / n, 2) if n else 0.0,
        "errors": err,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="formal")
    ap.add_argument("--run", default="adapted")
    ap.add_argument("--records", help="Path to archived JSONL records")
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()

    path = args.records or os.path.join(ROOT, "outputs", args.split, args.run, "records.jsonl")
    records = load_records(path)
    by_cond = group(records)
    outdir = args.outdir or os.path.join(ROOT, "outputs", args.split, args.run)
    os.makedirs(outdir, exist_ok=True)

    # 覆盖性自检：三个条件必须覆盖完全相同的样本
    id_sets = {c: set(r["item_id"] for r in by_cond[c]) for c in CONDS}
    same = len(set(frozenset(v) for v in id_sets.values())) == 1
    n_items = len(id_sets[CONDS[0]])
    print("样本覆盖：%s（每个条件 %s 个 item）"
          % ("一致" if same else "不一致！", {c: len(v) for c, v in id_sets.items()}))

    stats = {c: cond_stats(by_cond[c]) for c in CONDS}
    paired = {
        "direct_vs_two_stage": mcnemar(by_cond["direct"], by_cond["two_stage"]),
        "single_vs_two_stage": mcnemar(by_cond["single_stage"], by_cond["two_stage"]),
    }

    summary = {
        "split": args.split,
        "n_items": n_items,
        "conditions_cover_same_items": same,
        "stats": stats,
        "paired": paired,
    }
    with open(os.path.join(outdir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(os.path.join(outdir, "paired.json"), "w", encoding="utf-8") as f:
        json.dump(paired, f, ensure_ascii=False, indent=2)

    # 主表
    lines = ["| 实验条件 | 题数 | 正确 | 准确率 | 95%CI(Wilson) | 解析失败 | 截断 | 兜底提取 | 平均输出token | 平均耗时(s) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for c in CONDS:
        s = stats[c]
        lines.append("| %s | %d | %d | %.4f | [%.4f, %.4f] | %d | %d | %d | %.1f | %.2f |"
                     % (LABEL[c], s["n"], s["correct"], s["acc"], s["ci95"][0],
                        s["ci95"][1], s["parse_fail"], s["truncated"],
                        s["used_fallback"], s["avg_completion_tokens"],
                        s["avg_latency_s"]))
    table_md = "\n".join(lines)
    with open(os.path.join(outdir, "table_main.md"), "w", encoding="utf-8") as f:
        f.write(table_md + "\n")

    with open(os.path.join(outdir, "table_main.csv"), "w", encoding="utf-8-sig",
              newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "label", "n", "correct", "acc", "ci_lo", "ci_hi",
                    "parse_fail", "truncated", "used_fallback", "calls",
                    "avg_completion_tokens", "avg_latency_s", "total_latency_s"])
        for c in CONDS:
            s = stats[c]
            w.writerow([c, LABEL[c], s["n"], s["correct"], round(s["acc"], 4),
                        s["ci95"][0], s["ci95"][1], s["parse_fail"], s["truncated"],
                        s["used_fallback"], s["calls"], s["avg_completion_tokens"],
                        s["avg_latency_s"], s["total_latency_s"]])

    print("\n" + table_md + "\n")

    for name, p in paired.items():
        print("%s: A错B对=%d, A对B错=%d, McNemar 精确 p=%.4f"
              % (name, p["b_a_wrong_b_right"], p["c_a_right_b_wrong"], p["p_exact"]))

    # 需要人工看的样本：至少有一组解析失败，或三组结论不一致
    per_item = defaultdict(dict)
    for r in records:
        per_item[r["item_id"]][r["condition"]] = r
    review = []
    for iid, d in sorted(per_item.items()):
        if len(d) < len(CONDS):
            continue
        flags = [d[c]["correct"] for c in CONDS]
        pfs = [d[c]["parse_fail"] for c in CONDS]
        need = (len(set(flags)) > 1) or any(pfs)
        if need:
            review.append({
                "item_id": iid,
                "gold": d["direct"]["gold_value"],
                "direct_correct": d["direct"]["correct"],
                "two_stage_correct": d["two_stage"]["correct"],
                "single_stage_correct": d["single_stage"]["correct"],
                "parse_fail": "/".join("Y" if pfs[i] else "n"
                                       for i in range(len(CONDS))),
                "pred_direct": d["direct"]["pred_raw"],
                "pred_two_stage": d["two_stage"]["pred_raw"],
                "pred_single_stage": d["single_stage"]["pred_raw"],
                "reasons": ";".join([
                    *( ["direct错/two_stage对"] if (not d["direct"]["correct"] and d["two_stage"]["correct"]) else [] ),
                    *( ["direct对/two_stage错"] if (d["direct"]["correct"] and not d["two_stage"]["correct"]) else [] ),
                    *( ["single错/two_stage对"] if (not d["single_stage"]["correct"] and d["two_stage"]["correct"]) else [] ),
                    *( ["single对/two_stage错"] if (d["single_stage"]["correct"] and not d["two_stage"]["correct"]) else [] ),
                    *( ["有解析失败"] if any(pfs) else [] ),
                ]),
            })
    with open(os.path.join(outdir, "review_candidates.csv"), "w",
              encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(review[0].keys()) if review else
                           ["item_id"])
        w.writeheader()
        for r in review:
            w.writerow(r)

    print("\n需人工核查的样本 %d 个 -> %s"
          % (len(review), os.path.join(outdir, "review_candidates.csv")))
    reason = Counter()
    for r in review:
        for tag in r["reasons"].split(";"):
            if tag:
                reason[tag] += 1
    print("变化类型计数：")
    for k, v in reason.most_common():
        print("   %-22s %d" % (k, v))


if __name__ == "__main__":
    main()
