# -*- coding: utf-8 -*-
"""案例池：把逐题记录渲染成便于人工挑选的清单，并校验选中的案例卡。

  1) 生成案例池  python src/cases.py --split formal --pool
  2) 人工填写 cases_selected.json（每人至少 3 个）
  3) 校验/渲染  python src/cases.py --split formal --render

案例分类（报告里统一用这五类 + 一个"其他"）：
  题意理解 / 计算 / 冗余步骤 / 答案提取 / 截断 / 其他
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

CONDS = ["direct", "two_stage", "single_stage"]
LABEL = {"direct": "①直接", "two_stage": "②两阶段", "single_stage": "③单阶段"}
TYPES = ["题意理解", "计算", "冗余步骤", "答案提取", "截断", "其他"]


def load_records(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def clip(s, n=420):
    s = (s or "").replace("\n", " ⏎ ")
    return s if len(s) <= n else s[:n] + " …"


def build_pool(records, outdir):
    per_item = {}
    for r in records:
        per_item.setdefault(r["item_id"], {})[r["condition"]] = r

    lines = ["# 案例池（按变化类型排序，供人工挑选）\n"]
    order = ["direct错/two_stage对", "direct对/two_stage错",
             "single错/two_stage对", "single对/two_stage错", "有解析失败"]
    buckets = {k: [] for k in order}

    for iid, d in per_item.items():
        if len(d) < 3:
            continue
        tags = []
        if not d["direct"]["correct"] and d["two_stage"]["correct"]:
            tags.append("direct错/two_stage对")
        if d["direct"]["correct"] and not d["two_stage"]["correct"]:
            tags.append("direct对/two_stage错")
        if not d["single_stage"]["correct"] and d["two_stage"]["correct"]:
            tags.append("single错/two_stage对")
        if d["single_stage"]["correct"] and not d["two_stage"]["correct"]:
            tags.append("single对/two_stage错")
        if any(d[c]["parse_fail"] for c in CONDS):
            tags.append("有解析失败")
        for t in tags:
            buckets[t].append((iid, d, tags))

    seen = set()
    for t in order:
        if not buckets[t]:
            continue
        lines.append("\n## %s（%d 个）\n" % (t, len(buckets[t])))
        for iid, d, tags in buckets[t]:
            if iid in seen:
                lines.append("- %s  （同上，见上一组）" % iid)
                continue
            seen.add(iid)
            g = d["direct"]["gold_value"]
            lines.append("\n### %s   gold=%s   标记：%s" % (iid, g, "; ".join(tags)))
            lines.append("- 题目：" + clip(d["direct"]["question"], 260))
            for c in CONDS:
                r = d[c]
                mark = "对" if r["correct"] else ("解析失败" if r["parse_fail"] else "错")
                lines.append("- %s [%s] 提取=%s（%s）%s" % (
                    LABEL[c], mark, r["pred_raw"], r["extract_method"],
                    "｜截断" if r.get("truncated") else ""))
                body = r["final_output"]
                if c == "two_stage":
                    body = "【阶段1】" + (r.get("stage1_output") or "") + \
                           "\n【阶段2】" + (r.get("final_output") or "")
                lines.append("    > " + clip(body))
            lines.append("")

    path = os.path.join(outdir, "cases_pool.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("案例池 -> %s（%d 个条目）" % (path, len(per_item)))
    return path


def validate_selected(path):
    with open(path, encoding="utf-8") as f:
        cases = json.load(f)
    errs = []
    if len(cases) < 3:
        errs.append("每人至少 3 个案例，当前 %d 个" % len(cases))
    ids = [c.get("item_id") for c in cases]
    if len(ids) != len(set(ids)):
        errs.append("存在重复 item_id")
    need = ["item_id", "type", "gold", "what_happened", "evidence", "why",
            "boundary"]
    for i, c in enumerate(cases):
        for k in need:
            if not c.get(k):
                errs.append("第 %d 个案例缺字段 %s" % (i + 1, k))
        if c.get("type") and c["type"] not in TYPES:
            errs.append("第 %d 个案例 type=%r 不在 %s" % (i + 1, c["type"], TYPES))
    return cases, errs


def render(cases, outdir):
    lines = ["# 案例卡（成员D 第4片）\n"]
    for i, c in enumerate(cases, 1):
        lines.append("## 案例 %d：%s（%s）\n" % (i, c["item_id"], c["type"]))
        lines.append("- 标准答案：%s" % c["gold"])
        lines.append("- 发生了什么：%s" % c["what_happened"])
        lines.append("- 证据（原文片段）：")
        lines.append("  > " + clip(c["evidence"], 600))
        lines.append("- 原因判断：%s" % c["why"])
        lines.append("- 适用边界：%s\n" % c["boundary"])
    path = os.path.join(outdir, "cases_selected.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("案例卡 -> %s" % path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="formal")
    ap.add_argument("--run", default="adapted")
    ap.add_argument("--pool", action="store_true")
    ap.add_argument("--render", action="store_true")
    args = ap.parse_args()

    outdir = os.path.join(ROOT, "outputs", args.split, args.run)
    records = load_records(os.path.join(outdir, "records.jsonl"))
    if args.pool or not args.render:
        build_pool(records, outdir)
    if args.render:
        sel = os.path.join(ROOT, "cases", "cases_selected.json")
        if not os.path.exists(sel):
            print("还没有 cases/cases_selected.json，先按案例池写案例卡")
            return
        cases, errs = validate_selected(sel)
        if errs:
            print("校验未通过：")
            for e in errs:
                print("  -", e)
        else:
            print("校验通过：%d 个案例，类型分布 %s"
                  % (len(cases), {t: sum(1 for c in cases if c["type"] == t)
                                  for t in TYPES if any(c["type"] == t for c in cases)}))
        render(cases, outdir)


if __name__ == "__main__":
    main()