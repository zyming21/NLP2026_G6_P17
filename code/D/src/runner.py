# -*- coding: utf-8 -*-
"""三组实验的正式运行脚本。

用法：
  # 试跑 20 题（先确认流程与日志）
  python src/runner.py --split trial --limit 5
  python src/runner.py --split trial

  # 正式跑本人第 4 片的 50 题
  python src/runner.py --split formal

产出：outputs/<split>/records.jsonl   （每个 item × 每个条件一行，可断点续跑）
"""
import argparse
import datetime
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import answer_extract as ae          # noqa: E402
import prompts as P                  # noqa: E402
from llm_client import ChatClient    # noqa: E402


def load_config():
    with open(os.path.join(ROOT, "config.json"), encoding="utf-8") as f:
        return json.load(f)


def load_items(split):
    name = "slice_D.jsonl" if split == "formal" else "trial_20.jsonl"
    with open(os.path.join(ROOT, "data", name), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_done(path):
    done = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    done.add((row["item_id"], row["condition"]))
    return done


def make_row(item, condition, cfg):
    row = {
        "item_id": item["item_id"],
        "slice": cfg["student"]["slice"],
        "source_index": item["source_index"],
        "condition": condition,
        "question": item["question"],
        "gold_raw": item["gold_raw"],
        "gold_value": item["gold_value"],
        "model": cfg["model"]["name"],
        "config_hash": cfg.get("config_hash"),
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    return row


def finalize(row, output, finish_reason, prompt_tokens, completion_tokens,
             latency_s, error):
    """对最终输出做提取与判分。"""
    ex = ae.extract(output)
    row.update({
        "final_output": output,
        "finish_reason": finish_reason,
        "pred_raw": ex["raw"],
        "pred_value": ex["value"],
        "extract_method": ex["method"],
        "used_fallback": ex["used_fallback"],
        "parse_fail": ex["parse_fail"],
        "truncated": finish_reason == "length",
        "correct": ae.is_correct(ex["value"], row["gold_value"]),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "latency_s": latency_s,
        "error": error,
    })
    return row


def run_item(client, item, cfg, conditions, variant, run_name):
    gen = cfg["generation"]
    rows = []
    stage1 = None
    client.mock_gold = item["gold_value"]
    if "two_stage" in conditions or "single_stage" in conditions:
        r1 = client.chat(P.stage1_messages(item["question"], variant),
                         gen["stage1_max_tokens"])
        stage1 = r1

    for cond in conditions:
        row = make_row(item, cond, cfg)
        row["variant"] = variant
        row["run"] = run_name
        if cond == "direct":
            msgs = P.direct_messages(item["question"], variant)
            r = client.chat(msgs, gen["direct_max_tokens"])
            row["prompt_messages"] = msgs
            row = finalize(row, r["output"], r["finish_reason"],
                           r["prompt_tokens"], r["completion_tokens"],
                           r["latency_s"], r["error"])
        elif cond == "two_stage":
            msgs = P.stage2_messages(item["question"], stage1["output"], variant)
            r2 = client.chat(msgs, gen["answer_max_tokens"])
            row["prompt_messages"] = msgs
            row["stage1_output"] = stage1["output"]
            row["stage1_finish_reason"] = stage1["finish_reason"]
            row["stage1_latency_s"] = stage1["latency_s"]
            row["stage1_completion_tokens"] = stage1["completion_tokens"]
            row["n_calls"] = 2
            row = finalize(row, r2["output"], r2["finish_reason"],
                           (r2["prompt_tokens"] or 0) + (stage1["prompt_tokens"] or 0),
                           (r2["completion_tokens"] or 0) + (stage1["completion_tokens"] or 0),
                           round((r2["latency_s"] or 0) + (stage1["latency_s"] or 0), 3),
                           r2["error"] or stage1["error"])
            row["stage2_output"] = r2["output"]
        elif cond == "single_stage":
            row["prompt_messages"] = P.stage1_messages(item["question"])
            row["stage1_output"] = stage1["output"]
            row["stage1_finish_reason"] = stage1["finish_reason"]
            row["stage1_latency_s"] = stage1["latency_s"]
            row["stage1_completion_tokens"] = stage1["completion_tokens"]
            row["n_calls"] = 1
            row["reused_stage1"] = True
            row = finalize(row, stage1["output"], stage1["finish_reason"],
                           stage1["prompt_tokens"], stage1["completion_tokens"],
                           stage1["latency_s"], stage1["error"])
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["trial", "formal"], default="formal")
    ap.add_argument("--variant", choices=["literal", "adapted"], default=None,
                    help="提示变体；默认取 config.prompt_variants.default")
    ap.add_argument("--conditions", default="direct,two_stage,single_stage")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 题（调试）")
    ap.add_argument("--mock", action="store_true", help="用 mock 后端验证流水线")
    ap.add_argument("--force", action="store_true", help="忽略已有记录重跑")
    ap.add_argument("--stage1-max", type=int, default=0,
                    help="覆盖阶段一最大生成长度（试跑期做灵敏度检查用）")
    ap.add_argument("--answer-max", type=int, default=0,
                    help="覆盖答案生成最大长度")
    args = ap.parse_args()

    cfg = load_config()
    if args.stage1_max:
        cfg["generation"]["stage1_max_tokens"] = args.stage1_max
    if args.answer_max:
        cfg["generation"]["answer_max_tokens"] = args.answer_max
        cfg["generation"]["direct_max_tokens"] = args.answer_max
    variant = args.variant or cfg["prompt_variants"]["default"]
    # run 名永远带预算，例如 adapted_s512a32：同一条命令、同一份结果目录
    run_name = "%s_s%da%d" % (variant,
                               cfg["generation"]["stage1_max_tokens"],
                               cfg["generation"]["answer_max_tokens"])
    items = load_items(args.split)
    if args.limit:
        items = items[: args.limit]
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]

    outdir = os.path.join(ROOT, "outputs", args.split, run_name)
    os.makedirs(outdir, exist_ok=True)
    out_path = os.path.join(outdir, "records.jsonl")
    if args.force and os.path.exists(out_path):
        open(out_path, "w").close()        # 重跑就清空，避免追加出重复样本
    done = set() if args.force else load_done(out_path)

    client = ChatClient(cfg["server"]["base_url"], cfg["server"]["api_key"],
                        cfg["server"]["model_arg"],
                        timeout=cfg["generation"]["request_timeout_s"],
                        max_retries=cfg["generation"]["max_retries"],
                        mock=args.mock, verbose=True)

    print("split=%s  variant=%s  conditions=%s  items=%d  续跑跳过=%d  后端=%s"
          % (args.split, variant, conditions, len(items), len(done),
             "mock" if args.mock else cfg["model"]["name"]), flush=True)
    if args.mock:
        print("!! mock 后端仅用于验证流水线，产出的数字不得写进报告 !!", flush=True)

    n_new = 0
    for i, item in enumerate(items, 1):
        todo = [c for c in conditions if (item["item_id"], c) not in done]
        if not todo:
            continue
        rows = run_item(client, item, cfg, todo, variant, run_name)
        with open(out_path, "a", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        n_new += len(rows)
        brief = " ".join(
            "%s:%s" % (r["condition"][:4],
                       "OK" if r["correct"] else ("FAIL" if r["parse_fail"] else "x"))
            for r in rows)
        print("[%d/%d] %s gold=%s %s" % (i, len(items), item["item_id"],
                                         item["gold_raw"], brief), flush=True)

    print("完成，新增 %d 行记录 -> %s" % (n_new, out_path))


if __name__ == "__main__":
    main()