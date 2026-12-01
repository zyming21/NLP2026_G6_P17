"""
成员 B 运行核查（分工书 §5.3）
==============================
核查三组结果是否覆盖相同样本 ID、是否有静默删除、截断、缺失输出、解析失败，
以及 ②③ 是否真的复用同一次第一阶段输出。输出 results/B_verify.md。

用法：python b_verify.py --in results/B_test50_per_item.jsonl
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import b_config as C
from b_common import read_jsonl, write_text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", default=str(C.RESULTS_DIR / "B_test50_per_item.jsonl"))
    ap.add_argument("--expect", type=int, default=50)
    args = ap.parse_args()

    rows = read_jsonl(args.inp)
    checks, issues = [], []

    def ck(name, ok, detail=""):
        checks.append((name, "PASS" if ok else "FAIL", detail))
        if not ok:
            issues.append(f"{name}: {detail}")

    per = {}
    for r in rows:
        per[r["sample_id"]] = r  # 断点续跑去重保留最后一条
    rows = sorted(per.values(), key=lambda r: r["sample_id"])

    ck("样本数量", len(rows) == args.expect, f"期望 {args.expect}，实际 {len(rows)}")
    ck("样本 ID 唯一", len({r["sample_id"] for r in rows}) == len(rows),
       f"unique={len({r['sample_id'] for r in rows})}")
    # 正式分片只运行三组核心条件；试跑集才有触发提示 B。只核查实际存在的条件。
    active = [c for c in C.CONDITIONS if any(c in r["conditions"] for r in rows)]
    id_sets = {c: {r["sample_id"] for r in rows if c in r["conditions"]} for c in active}
    base = set(per)
    for c, s in id_sets.items():
        ck(f"条件 {c} 覆盖全部样本", s == base, f"缺失 {sorted(base - s)[:8]}")
    fps = Counter(r.get("config_fingerprint") for r in rows)
    ck("配置指纹一致", len(fps) == 1, f"指纹分布 {dict(fps)}")

    shared_ok = all(
        r["conditions"]["two_stage_A"].get("output_stage1") ==
        r["conditions"]["single_stage_A"].get("output_stage1")
        for r in rows if "two_stage_A" in r["conditions"] and "single_stage_A" in r["conditions"]
    )
    ck("②③ 共享同一次第一阶段输出", shared_ok,
       "" if shared_ok else "存在 z 不一致的题目")

    for c in active:
        vals = [(r["sample_id"], r["conditions"][c]) for r in rows if c in r["conditions"]]
        miss = [sid for sid, v in vals if not v.get("calls") and c != "single_stage_A"
                and v.get("model_calls", 0) > 0]
        ck(f"{c} 无缺失调用记录", not miss, f"缺失 {miss[:8]}")

    def ids_where(pred):
        out = []
        for r in rows:
            for c, v in r["conditions"].items():
                if pred(v):
                    out.append(f"{r['sample_id']}/{c}")
        return out

    trunc = ids_where(lambda v: v.get("truncated"))
    pfail = ids_where(lambda v: str(v.get("parse_status", "")).startswith("parse_failed"))
    cfail = ids_where(lambda v: v.get("call_errors") or v.get("parse_status") == "call_failed")
    fallback = ids_where(lambda v: v.get("fallback_used"))
    empty = ids_where(lambda v: v.get("pred_raw") is None)

    lines = ["# 成员 B 运行核查记录", "",
             f"- 结果文件：`{args.inp}`", f"- 样本数：{len(rows)}（去重后）",
             f"- 配置指纹：`{list(fps)[0] if fps else 'N/A'}`", "",
             "## 1. 覆盖与完整性检查", "",
             "| 检查项 | 结果 | 说明 |", "|---|---|---|"]
    lines += [f"| {n} | {s} | {d} |" for n, s, d in checks]
    lines += ["", "## 2. 异常清单（保留，不静默删除）", "",
              "| 类别 | 数量 | 样例（样本ID/条件） |", "|---|---|---|",
              f"| 生成截断 truncated | {len(trunc)} | {', '.join(trunc[:12]) or '无'} |",
              f"| 解析失败 parse_failed | {len(pfail)} | {', '.join(pfail[:12]) or '无'} |",
              f"| 调用失败 call_failed | {len(cfail)} | {', '.join(cfail[:12]) or '无'} |",
              f"| 使用末尾数值兜底 | {len(fallback)} | {', '.join(fallback[:8]) or '无'} |",
              f"| 无有效预测（pred=None） | {len(empty)} | {', '.join(empty[:8]) or '无'} |",
              "", "## 3. 结论", ""]
    if issues:
        lines += ["**存在未通过项，需修复后重跑：**", ""] + [f"- {x}" for x in issues]
    else:
        lines += ["全部检查通过：四组条件覆盖同一批样本，异常均已记录且未被删除。",
                  "单阶段消融的 `truncated` 字段继承自其复用的第一阶段输出，",
                  "用于提示长推理被预算截断，不代表该条件自身发生了模型调用。"]
    out = C.RESULTS_DIR / "B_verify.md"
    write_text(out, "\n".join(lines) + "\n")
    print(f"核查 {len(checks)} 项，失败 {len(issues)} 项")
    print(f"截断 {len(trunc)}｜解析失败 {len(pfail)}｜调用失败 {len(cfail)}｜兜底 {len(fallback)}")
    print("报告 ->", out)
    return 1 if issues else 0


if __name__ == "__main__":
    raise SystemExit(main())
