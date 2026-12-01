# -*- coding: utf-8 -*-
"""按当前提取规则重评已有记录（规则一旦改动，三组必须统一重评）。

只重算由 final_output 派生的字段：pred_raw / pred_value / extract_method /
used_fallback / parse_fail / suspicious / correct。原始输出一字不动。

用法：
  python src/rescore.py --split formal --run adapted_s512a32          # 直接覆盖
  python src/rescore.py --split formal --run adapted_s512a32 --dry-run
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import answer_extract as ae  # noqa: E402

FIELDS = ["pred_raw", "pred_value", "extract_method", "used_fallback",
          "parse_fail", "suspicious", "correct"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="formal")
    ap.add_argument("--run", default="adapted_s512a32")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    path = os.path.join(ROOT, "outputs", args.split, args.run, "records.jsonl")
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    changed = 0
    by_cond = {}
    for r in rows:
        before = {k: r.get(k) for k in FIELDS}
        ex = ae.extract(r.get("final_output") or "")
        r.update({
            "pred_raw": ex["raw"],
            "pred_value": ex["value"],
            "extract_method": ex["method"],
            "used_fallback": ex["used_fallback"],
            "parse_fail": ex["parse_fail"],
            "suspicious": ex.get("suspicious", False),
            "correct": ae.is_correct(ex["value"], r.get("gold_value")),
        })
        if {k: r[k] for k in FIELDS} != before:
            changed += 1
            key = r["condition"]
            by_cond.setdefault(key, []).append((r["item_id"], before["correct"],
                                                r["correct"], before["pred_raw"],
                                                r["pred_raw"]))
    print("重评 %d 行，判分或提取发生变化的 %d 行" % (len(rows), changed))
    for cond, items in by_cond.items():
        print("  %s：%d 行" % (cond, len(items)))
        for iid, c0, c1, p0, p1 in items[:5]:
            print("    %s  对错 %s->%s  提取 %r->%r" % (iid, c0, c1, p0, p1))

    if args.dry_run:
        print("（dry-run，未写回）")
        return
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("已写回", path)


if __name__ == "__main__":
    main()