"""
成员 B 结果汇总：准确率 / 解析失败率 / 耗时 / 生成成本 / 逐题差异 / 案例 / 图
用法：
  python b_analyze.py --in results/B_test50_per_item.jsonl --tag B_test50
  python b_analyze.py --in results/B_pilot20.jsonl --tag B_pilot20
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import b_config as C
from b_common import read_jsonl, write_json, write_text

LABELS = {
    "direct": "①直接回答",
    "two_stage_A": "②两阶段CoT(A)",
    "single_stage_A": "③单阶段CoT消融",
    "two_stage_B": "④两阶段CoT(B)",
}


def transfer(ca: bool, cb: bool, a_name: str = "A", b_name: str = "B") -> str:
    if ca and cb:
        return "both_correct"
    if ca:
        return f"only_{a_name}"
    if cb:
        return f"only_{b_name}"
    return "both_wrong"


def metrics(rows, cond):
    vals = [r["conditions"][cond] for r in rows if cond in r["conditions"]]
    n = len(vals)
    if n == 0:
        return {}
    correct = sum(bool(v["correct"]) for v in vals)
    parse_failed = sum(v["parse_status"].startswith("parse_failed") or v["parse_status"] == "call_failed" for v in vals)
    fallback = sum(bool(v["fallback_used"]) for v in vals)
    trunc = sum(bool(v["truncated"]) for v in vals)
    call_err = sum(bool(v["call_errors"]) for v in vals)
    total_ms = sum(v["total_ms"] for v in vals)
    tok_in = sum(v["input_tokens"] for v in vals)
    tok_out = sum(v["output_tokens"] for v in vals)
    return {
        "condition": cond, "label": LABELS.get(cond, cond), "n": n,
        "correct": correct, "accuracy": round(correct / n, 4),
        "parse_failed": parse_failed, "parse_failure_rate": round(parse_failed / n, 4),
        "fallback_used": fallback, "fallback_rate": round(fallback / n, 4),
        "truncated": trunc, "call_failed": call_err,
        "total_model_calls": sum(v["model_calls"] for v in vals),
        "total_ms": round(total_ms, 1), "avg_ms_per_item": round(total_ms / n, 1),
        "input_tokens": tok_in, "output_tokens": tok_out,
        "tokens_total": tok_in + tok_out,
        "gen_tokens_per_sec": round(tok_out / (total_ms / 1000), 2) if total_ms > 0 else None,
    }


def pairwise(rows, a, b):
    both = only_a = only_b = neither = 0
    for r in rows:
        if a not in r["conditions"] or b not in r["conditions"]:
            continue
        ca, cb = r["conditions"][a]["correct"], r["conditions"][b]["correct"]
        if ca and cb: both += 1
        elif ca: only_a += 1
        elif cb: only_b += 1
        else: neither += 1
    return {"pair": f"{a} vs {b}", "both_correct": both, f"only_{a}": only_a,
            f"only_{b}": only_b, "both_wrong": neither,
            "net_gain_of_second": only_b - only_a}


def _clip(s, n=420):
    s = (s or "").replace("\r", " ").strip()
    s = " ".join(s.split())
    return s if len(s) <= n else s[:n] + " …[截断]"


def pick_cases(rows, conds):
    """挑选不重复的边界/错误案例，覆盖任务书要求的配对比较与解析失败。"""
    picked, used = [], set()

    def add(title, pred, category, note, tag):
        for r in rows:
            sid = r["sample_id"]
            if sid in used or not pred(r):
                continue
            used.add(sid)
            picked.append((title, r, category, note, tag))
            return True
        return False

    if "direct" in conds and "two_stage_A" in conds:
        add("直接回答错、两阶段CoT对",
            lambda r: not r["conditions"]["direct"]["correct"] and r["conditions"]["two_stage_A"]["correct"],
            "直接回答缺少推理 / 两阶段有效",
            "主实验①vs②的正向差异，检视第一阶段推理是否给出可复核的中间步骤。",
            "direct_wrong__two_stage_correct")
        add("直接回答对、两阶段CoT错",
            lambda r: r["conditions"]["direct"]["correct"] and not r["conditions"]["two_stage_A"]["correct"],
            "两阶段引入的错误 / 冗余步骤",
            "主实验①vs②的反向差异，检视推理链是否在中途改错答案或触发截断。",
            "direct_correct__two_stage_wrong")

    if "single_stage_A" in conds and "two_stage_A" in conds:
        add("单阶段错、两阶段对",
            lambda r: not r["conditions"]["single_stage_A"]["correct"] and r["conditions"]["two_stage_A"]["correct"],
            "第二次模型调用 / 答案提取",
            "消融②vs③：单阶段长输出使程序抽取更困难，注意区分解析问题与推理问题。",
            "single_wrong__two_stage_correct")
        add("单阶段对、两阶段错",
            lambda r: r["conditions"]["single_stage_A"]["correct"] and not r["conditions"]["two_stage_A"]["correct"],
            "第二阶段的代价",
            "消融②vs③反向差异：第二次调用可能覆盖推理链中已出现的正确答案。",
            "single_correct__two_stage_wrong")

    add("解析失败 / 截断样本",
        lambda r: any(v["parse_status"] != "ok" or v["truncated"] for v in r["conditions"].values()),
        "答案提取 / 截断",
        "任务书要求单列解析失败并人工检查；此类问题不能直接解释为模型推理能力变化。",
        "parse_or_truncation")

    if "two_stage_B" in conds and "two_stage_A" in conds:
        add("触发提示A对、B错",
            lambda r: r["conditions"]["two_stage_A"]["correct"] and not r["conditions"]["two_stage_B"]["correct"],
            "触发提示敏感性",
            "扩展实验（方向一）：两个提示均事先固定，差异反映模板鲁棒性而非事后挑选。",
            "trigger_A_correct__B_wrong")
        add("触发提示B对、A错",
            lambda r: not r["conditions"]["two_stage_A"]["correct"] and r["conditions"]["two_stage_B"]["correct"],
            "触发提示敏感性", "扩展实验（方向一）反向案例。",
            "trigger_B_correct__A_wrong")

    add("全条件均错（能力边界）",
        lambda r: all(not v["correct"] for v in r["conditions"].values()),
        "题意理解 / 计算边界", "模型与提示在该题上均失效，用于说明适用边界。",
        "all_wrong")

    # 保底：保证「至少 3 个不重复案例」，即使某些差异类别在真实结果里为空
    if len(picked) < 3:
        for r in rows:
            if len(picked) >= 3:
                break
            sid = r["sample_id"]
            if sid in used:
                continue
            used.add(sid)
            picked.append(("补充边界案例（差异类别未覆盖）", r, "边界 / 结果分布",
                           "该分片中上述配对差异类别未全部出现，按样本顺序补足，"
                           "人工复核时重点检查抽取规则与截断状态。", "supplementary"))
    return picked


def write_cases_md(rows, conds, path):
    cases = pick_cases(rows, conds)
    is_pilot = rows[0].get("split") == "pilot"
    scope = "训练集试跑集" if is_pilot else "GSM8K 第 2 片正式分片"
    lines = [f"# 成员 B {scope}：代表性案例（≥3 个，互不重复）", "",
             f"- 样本范围：{scope} `{len(rows)}` 题" +
             ("" if is_pilot else "（全组 seed 42 抽样打乱四等分）"),
             "- 案例由配对差异与解析失败规则自动定位，逐条人工复核后写原因/边界",
             "- 注意：答案提取问题 ≠ 模型推理能力变化（见任务分工书 §2 消融说明）", ""]
    for i, (title, r, category, note, key) in enumerate(cases, 1):
        lines += [f"## 案例 {i}｜{title}", "",
                  f"- **sample_id**：`{r['sample_id']}`　**参考答案**：`{r['gold_answer']}`　**难度代理**：{r['difficulty']}",
                  f"- **分类**：{category}　**标记**：`{key}`", "",
                  f"**题目**：{r['question']}", ""]
        for c, v in r["conditions"].items():
            lines.append(f"- **{LABELS.get(c, c)}**：pred=`{v['pred_raw']}` "
                         f"correct=`{v['correct']}` rule=`{v['parse_rule']}` "
                         f"fallback=`{v['fallback_used']}` status=`{v['parse_status']}` "
                         f"truncated=`{v['truncated']}`")
        lines.append("")
        for c, v in r["conditions"].items():
            if "output_stage1" in v:
                lines.append(f"<details><summary>{LABELS.get(c, c)} 第一阶段推理</summary>\n\n```text\n{_clip(v['output_stage1'], 700)}\n```\n</details>\n")
            if "output_stage2" in v:
                lines.append(f"<details><summary>{LABELS.get(c, c)} 第二阶段答案输出</summary>\n\n```text\n{_clip(v['output_stage2'], 300)}\n```\n</details>\n")
            if "output" in v and c == "direct":
                lines.append(f"<details><summary>直接回答原始输出</summary>\n\n```text\n{_clip(v['output'], 300)}\n```\n</details>\n")
        lines += [f"**说明**：{note}", "", "---", ""]
    write_text(path, "\n".join(lines))
    return cases


def write_csv(path, header, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def make_charts(rows, conds, out_dir, tag):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
    except Exception as e:
        print(f"[chart] skip: {e}")
        return []

    ms = [metrics(rows, c) for c in conds]
    colors = ["#6b7a90", "#c0392b", "#e0a458", "#4a7fb5"][:len(ms)]
    fig, ax = plt.subplots(figsize=(8.4, 4.2), dpi=160)
    bars = ax.bar([m["label"] for m in ms], [m["accuracy"] * 100 for m in ms], color=colors, width=0.55)
    for b, m in zip(bars, ms):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1,
                f"{m['accuracy']*100:.0f}%\n({m['correct']}/{m['n']})", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(0, 108)
    ax.set_ylabel("准确率 (%)")
    ax.set_title(f"成员 B 分片 {len(rows)} 题：四组条件准确率（贪心解码，同一评分规则）")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p1 = Path(out_dir) / f"{tag}_accuracy.png"
    fig.savefig(p1)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.4, 4.2), dpi=160)
    labels = [m["label"] for m in ms]
    x = range(len(ms))
    ax.bar([i - 0.2 for i in x], [m["parse_failure_rate"] * 100 for m in ms], 0.38,
           label="解析/调用失败率 %", color="#8e6bbf")
    ax.bar([i + 0.2 for i in x], [m["fallback_rate"] * 100 for m in ms], 0.38,
           label="末尾数值兜底率 %", color="#d0a13c")
    ax.set_xticks(list(x)); ax.set_xticklabels(labels)
    ax.set_ylabel("比例 (%)")
    ax.set_title("答案抽取诊断：解析失败与兜底规则使用")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p2 = Path(out_dir) / f"{tag}_parsing.png"
    fig.savefig(p2)
    plt.close(fig)
    return [p1, p2]


def write_result_table_md(rows, conds, ms, pairs, diff_rows, path, tag):
    """可直接粘进报告/PPT 的 Markdown 结果表（本分片结果表）。"""
    scope = "训练集试跑集" if rows[0].get("split") == "pilot" else "GSM8K 第 2 片正式分片"
    ids = [r["sample_id"] for r in rows]
    id_desc = f"唯一 sample_id {len(set(ids))} 个"
    if all(isinstance(x, int) for x in ids):
        id_desc += f"，范围 {min(ids)}–{max(ids)}"
    L = [f"# 成员 B {scope}结果表", "",
         f"- 样本范围：{scope} **{len(rows)} 题**；{id_desc}",
         f"- 配置指纹：`{rows[0].get('config_fingerprint')}`；"
         "**方法迁移验证**（Qwen2.5-7B-Instruct NF4 4bit 本地，非原文数值复现）",
         f"- 分母固定为本表全部 {len(rows)} 题；解析失败/调用失败计为错误；②③ 共享同一次第一阶段输出",
         "", "## 1. 主结果", "",
         "| 条件 | 正确/总数 | 准确率 | 解析失败 | 兜底率 | 截断 | 模型调用 | 总耗时 | 输出 token |",
         "|---|---|---|---|---|---|---|---|---|"]
    for m in ms:
        L.append(f"| {m['label']} | {m['correct']}/{m['n']} | **{m['accuracy']*100:.1f}%** | "
                 f"{m['parse_failed']} ({m['parse_failure_rate']*100:.1f}%) | "
                 f"{m['fallback_rate']*100:.1f}% | {m['truncated']} | "
                 f"{m['total_model_calls']} | {m['total_ms']/1000:.1f}s | {m['output_tokens']} |")
    L += ["", "## 2. 同一道题上的配对差异（2×2 转移）", "",
          "| 对比 | 都对 | 仅前者对 | 仅后者对 | 都错 | 后者的净增 |", "|---|---|---|---|---|---|"]
    for p in pairs:
        onlys = [p[k] for k in p if k.startswith("only_")]
        a, b = (onlys + [0, 0])[:2]
        L.append(f"| {p['pair']} | {p['both_correct']} | {a} | {b} | "
                 f"{p['both_wrong']} | {p['net_gain_of_second']:+d} |")
    L += ["", "> 净增 = 「仅后者对」 − 「仅前者对」。该表只说明本片 50 题上的配对变化，",
          "> 解析/提取问题不能直接解释为模型推理能力变化。", "",
          "## 3. 方向二扩展实验：按题目难度分桶", "",
          "| 难度档（参考解答步数代理） | 题数 | " + " | ".join(LABELS.get(c, c) for c in conds) + " |",
          "|---|---|" + "---|" * len(conds)]
    for d in diff_rows:
        L.append(f"| {d[0]} | {d[1]} | " + " | ".join(f"{x*100:.1f}%" for x in d[2:]) + " |")
    L += ["", "> 分桶依据 GSM8K 参考答案中 `<<...>>` 计算器标注数量，规则事先固定、不依赖模型输出。", "",
          "## 4. 文件对应", "",
          f"- 逐题：`results/{tag}_per_item.jsonl`、`results/{tag}_per_item_flat.csv`",
          f"- 指标：`results/{tag}_metrics.csv`｜配对：`results/{tag}_pairwise.csv`",
          f"- 案例：`results/{tag}_cases.md`｜核查：`results/B_verify.md`", ""]
    write_text(path, "\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default=str(C.RESULTS_DIR / "B_test50_per_item.jsonl"))
    ap.add_argument("--tag", default="B_test50")
    ap.add_argument("--out-dir", default=str(C.RESULTS_DIR))
    args = ap.parse_args()

    rows = read_jsonl(args.inp)
    if not rows:
        raise SystemExit(f"没有结果数据：{args.inp}")
    # 断点续跑可能产生重复，按 sample_id 去重保留最后一条
    uniq = {}
    for r in rows:
        uniq[r["sample_id"]] = r
    rows = sorted(uniq.values(), key=lambda r: r["sample_id"])
    conds = [c for c in C.CONDITIONS if all(c in r["conditions"] for r in rows)]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    ms = [metrics(rows, c) for c in conds]
    pairs = []
    for a, b in [("direct", "two_stage_A"), ("two_stage_A", "single_stage_A"),
                 ("two_stage_A", "two_stage_B"), ("direct", "single_stage_A")]:
        if a in conds and b in conds:
            pairs.append(pairwise(rows, a, b))

    # 逐题差异表
    hdr = ["sample_id", "gold", "difficulty"] + [f"{c}_pred" for c in conds] + \
          [f"{c}_correct" for c in conds] + [f"{c}_parse" for c in conds] + \
          ["direct_vs_two_stage", "two_stage_vs_single", "trigger_A_vs_B"]
    flat = []
    for r in rows:
        d = r["conditions"]
        line = [r["sample_id"], r["gold_answer"], r["difficulty"]]
        line += [d[c]["pred_raw"] for c in conds]
        line += [int(d[c]["correct"]) for c in conds]
        line += [d[c]["parse_rule"] or d[c]["parse_status"] for c in conds]
        line += [
            transfer(d["direct"]["correct"], d["two_stage_A"]["correct"], "direct", "two_stage_A")
            if "direct" in d and "two_stage_A" in d else "",
            transfer(d["two_stage_A"]["correct"], d["single_stage_A"]["correct"], "two_stage_A", "single_stage_A")
            if "single_stage_A" in d else "",
            transfer(d["two_stage_A"]["correct"], d["two_stage_B"]["correct"], "trigger_A", "trigger_B")
            if "two_stage_B" in d else "",
        ]
        flat.append(line)
    write_csv(out / f"{args.tag}_per_item_flat.csv", hdr, flat)

    write_csv(out / f"{args.tag}_metrics.csv", list(ms[0].keys()),
              [[m[k] for k in ms[0].keys()] for m in ms])
    if pairs:
        keys = ["pair", "both_correct", "only_direct", "only_two_stage_A", "only_single_stage_A",
                "only_two_stage_B", "both_wrong", "net_gain_of_second"]
        write_csv(out / f"{args.tag}_pairwise.csv", keys,
                  [[p.get(k, "") for k in keys] for p in pairs])

    # 方向二正式扩展实验：按题目难度分桶（规则事先固定，零额外模型调用）
    buckets = defaultdict(list)
    for r in rows:
        buckets[r["difficulty"]].append(r)
    diff_rows = []
    for b, rs in sorted(buckets.items()):
        row = [b, len(rs)] + [round(metrics(rs, c)["accuracy"], 4) for c in conds]
        diff_rows.append(row)
    write_csv(out / f"{args.tag}_difficulty.csv", ["bucket", "n"] + list(conds), diff_rows)
    write_result_table_md(rows, conds, ms, pairs, diff_rows,
                          out / f"{args.tag}_结果表.md", args.tag)

    cases = write_cases_md(rows, conds, out / f"{args.tag}_cases.md")
    charts = make_charts(rows, conds, out, args.tag)

    summary = {
        "tag": args.tag, "source_file": str(args.inp), "n_items": len(rows),
        "sample_id_min": min(r["sample_id"] for r in rows),
        "sample_id_max": max(r["sample_id"] for r in rows),
        "sample_ids_unique": len({r["sample_id"] for r in rows}),
        "config_fingerprint": rows[0].get("config_fingerprint"),
        "conditions": conds, "metrics": ms, "pairwise": pairs,
        "difficulty_buckets": [dict(zip(["bucket", "n"] + list(conds), d)) for d in diff_rows],
        "cases": [{"title": t, "sample_id": r["sample_id"], "category": cat} for t, r, cat, _, _ in cases],
        "charts": [str(p) for p in charts],
        "total_wall_ms": round(sum(r["wall_ms"] for r in rows), 1),
    }
    write_json(out / f"{args.tag}_summary.json", summary)

    print(f"样本 {len(rows)} 题，唯一ID {summary['sample_ids_unique']}，指纹 {summary['config_fingerprint']}")
    for m in ms:
        print(f"  {m['label']:<16} acc={m['accuracy']*100:5.1f}%  correct={m['correct']:>2}/{m['n']}  "
              f"parse_fail={m['parse_failed']:>2}  fallback={m['fallback_used']:>2}  "
              f"trunc={m['truncated']:>2}  {m['total_ms']/1000:.1f}s  gen_tok={m['output_tokens']}")
    for p in pairs:
        print(f"  {p['pair']}: {p}")
    print(f"案例 {len(cases)} 个 -> {out / f'{args.tag}_cases.md'}")
    print(f"结果表/图 -> {out}/{args.tag}_*")


if __name__ == "__main__":
    main()
