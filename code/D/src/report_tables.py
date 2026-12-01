# -*- coding: utf-8 -*-
"""把逐题记录整理成报告/PPT 能直接用的表格（不含任何手写数字）。

用法：
  python src/report_tables.py --split formal          # 本片 50 题
  python src/report_tables.py --team                  # 全组 200 题
产出：outputs/<split>/tables.md，终端同时打印
"""
import argparse
import json
import os
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CONDS = ["direct", "two_stage", "single_stage"]
LABEL = {"direct": "① 直接回答", "two_stage": "② 两阶段 CoT",
         "single_stage": "③ 单阶段 CoT"}


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def pct(k, n):
    return "%.1f%%" % (100.0 * k / n) if n else "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="formal")
    ap.add_argument("--run", default="adapted")
    ap.add_argument("--team", action="store_true")
    args = ap.parse_args()

    if args.team:
        rows = []
        for p in sorted(os.listdir(os.path.join(ROOT, "team", "inputs"))):
            if p.endswith(".jsonl"):
                rows += load(os.path.join(ROOT, "team", "inputs", p))
        outdir = os.path.join(ROOT, "outputs", "team")
        title = "全组 200 题"
    else:
        rows = load(os.path.join(ROOT, "outputs", args.split, args.run,
                                 "records.jsonl"))
        outdir = os.path.join(ROOT, "outputs", args.split, args.run)
        title = "本人第 4 片 50 题"
    os.makedirs(outdir, exist_ok=True)

    per_item = defaultdict(dict)
    for r in rows:
        per_item[r["item_id"]].setdefault(r["condition"], r)
    items = {k: v for k, v in per_item.items() if len(v) == 3}
    n = len(items)
    md = ["## %s（n=%d）\n" % (title, n)]

    # 表1 主结果
    md.append("### 表1 三组条件的主要指标\n")
    md.append("| 条件 | 正确/题数 | 准确率 | 解析失败 | 截断 | 兜底提取 | 平均输出 token | 平均耗时(s) | 总调用次数 |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    for c in CONDS:
        sub = [v[c] for v in items.values()]
        k = sum(1 for r in sub if r["correct"])
        pf = sum(1 for r in sub if r["parse_fail"])
        tr = sum(1 for r in sub if r.get("truncated"))
        fb = sum(1 for r in sub if r.get("used_fallback"))
        tok = sum((r.get("completion_tokens") or 0) for r in sub) / len(sub)
        lat = sum((r.get("latency_s") or 0) for r in sub) / len(sub)
        calls = sum(r.get("n_calls", 1) for r in sub)
        md.append("| %s | %d/%d | %s | %d | %d | %d | %.1f | %.2f | %d |"
                  % (LABEL[c], k, len(sub), pct(k, len(sub)), pf, tr, fb,
                     tok, lat, calls))
    md.append("")

    # 表2 配对 2×2
    def crosstab(a, b, la, lb):
        cells = Counter()
        for v in items.values():
            cells[(bool(v[a]["correct"]), bool(v[b]["correct"]))] += 1
        return cells

    for a, b in [("direct", "two_stage"), ("single_stage", "two_stage")]:
        cells = crosstab(a, b, LABEL[a], LABEL[b])
        n_ab = sum(cells.values())
        md.append("### 表2 %s vs %s（同一批题逐题配对）\n" % (LABEL[a], LABEL[b]))
        md.append("| | %s 对 | %s 错 |" % (LABEL[b], LABEL[b]))
        md.append("|---|---|---|")
        md.append("| **%s 对** | %d | %d |" % (LABEL[a], cells[(True, True)],
                                               cells[(True, False)]))
        md.append("| **%s 错** | %d | %d |" % (LABEL[a], cells[(False, True)],
                                              cells[(False, False)]))
        delta = sum(1 for v in items.values() if v[b]["correct"]) - \
            sum(1 for v in items.values() if v[a]["correct"])
        md.append("")
        md.append("净变化：%+d 题（%s vs %s，n=%d，单个样本约影响 %.1f 个百分点）\n"
                  % (delta, LABEL[b], LABEL[a], n_ab, 100.0 / n_ab))
    with open(os.path.join(outdir, "paired_tables.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    # 表3 解析失败明细
    md2 = ["### 表3 解析失败与兜底提取明细\n"]
    fail_rows = [iid for iid, v in sorted(items.items())
                 if any(v[c]["parse_fail"] for c in CONDS)]
    if not fail_rows:
        md2.append("本片三条件均无解析失败（parse_fail = 0）；"
                   "单阶段 %d/%d 题的答案来自“取末尾数值”的兜底规则。\n"
                   % (sum(1 for v in items.values()
                          if v["single_stage"].get("used_fallback")),
                      len(items)))
    else:
        md2.append("| 题号 | 标准答案 | 直接回答提取 | 两阶段提取 | 单阶段提取 | 说明 |")
        md2.append("|---|---|---|---|---|---|")
        for iid in fail_rows:
            v = items[iid]
            note = []
            for c in CONDS:
                if v[c]["parse_fail"]:
                    note.append("%s 无有效数值" % LABEL[c])
                elif v[c].get("used_fallback"):
                    note.append("%s 用了兜底" % LABEL[c])
            md2.append("| %s | %s | %s | %s | %s | %s |" % (
                iid, v["direct"]["gold_value"],
                v["direct"]["pred_raw"] or "—",
                v["two_stage"]["pred_raw"] or "—",
                v["single_stage"]["pred_raw"] or "—", "；".join(note)))
    md2.append("")

    # 表4 成本：阶段一被 ②③ 共用，只能算一次
    direct_tok = sum((v["direct"].get("completion_tokens") or 0)
                     for v in items.values())
    stage1_tok = sum((v["single_stage"].get("stage1_completion_tokens") or 0)
                     for v in items.values())
    stage2_tok = sum((v["two_stage"].get("completion_tokens") or 0) -
                     (v["two_stage"].get("stage1_completion_tokens") or 0)
                     for v in items.values())
    direct_lat = sum((v["direct"].get("latency_s") or 0) for v in items.values())
    stage1_lat = sum((v["single_stage"].get("stage1_latency_s") or 0)
                     for v in items.values())
    stage2_lat = sum((v["two_stage"].get("latency_s") or 0) -
                     (v["two_stage"].get("stage1_latency_s") or 0)
                     for v in items.values())
    calls = 3 * n
    ctok = direct_tok + stage1_tok + stage2_tok
    lat = direct_lat + stage1_lat + stage2_lat
    md2.append("### 表4 计算成本（三组合计，阶段一只算一次）\n")
    md2.append("| 项目 | 数值 |")
    md2.append("|---|---|")
    md2.append("| 模型调用次数 | %d 次 = %d 题 ×（1 直接 + 1 阶段一 + 1 阶段二） |"
               % (calls, n))
    md2.append("| 生成 token 总量 | %d（直接 %d、阶段一 %d、阶段二 %d） |"
               % (ctok, direct_tok, stage1_tok, stage2_tok))
    md2.append("| 累计推理耗时 | %.1f 秒（约 %.1f 分钟） |" % (lat, lat / 60))
    md2.append("")

    with open(os.path.join(outdir, "detail_tables.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md2))
    # 一份合并版，交给组里/交作业时只发一个文件就够
    with open(os.path.join(outdir, "tables_all.md"), "w", encoding="utf-8") as f:
        f.write("# 第 4 片 50 题结果表（%s / %s）\n\n" % (args.split, args.run))
        f.write("\n".join(md) + "\n\n")
        f.write("\n".join(md2) + "\n")

    print("\n".join(md))
    print("\n".join(md2))
    print("\n表格已写入 %s" % outdir)


if __name__ == "__main__":
    main()