"""Recompute GSM8K results from the four original handoffs without calling a model."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path


CONDITIONS = ("direct", "two_stage", "single_stage")
LABELS = ("① 直接回答", "② 两阶段 CoT", "③ 单阶段 CoT")
MEMBERS = "ABCD"
CONFIG_REF = "configs/实验配置.md"
CONFIG_IDS = {
    "A": "config_sha256",
    "B": "config_fingerprint",
    "C": "config_hash",
    "D": "config_hash",
}
TOKEN_BASIS = {
    "A": "completion_tokens",
    "B": "completion_tokens",
    "C": "prompt_plus_completion_tokens",
    "D": "completion_tokens",
}
COST_NOTE = (
    "成本按分片报告。A/B/D 为生成 token，C 为 API 输入加输出 token。"
    "计时分别来自各实现的原始记录。单阶段包括复用的阶段一，不代表额外 API 调用。"
    "全组不汇总平均 token 或延迟。"
)


def read_jsonl(path):
    with path.open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def number(value):
    return None if value is None else float(str(value).replace(",", ""))


def normalized(source, *, correct, pred, output, method, fallback, parse_fail,
               truncated, call_failed, tokens, latency, stage1="", pred_raw=None):
    if not isinstance(correct, bool):
        raise ValueError(f"Invalid correctness flag in shard {source}")
    return {
        "correct": correct, "pred_raw": pred_raw, "pred": number(pred),
        "output": output, "stage1": stage1, "method": method,
        "fallback": bool(fallback), "parse_fail": bool(parse_fail),
        "truncated": bool(truncated), "call_failed": call_failed,
        "tokens": tokens, "token_basis": TOKEN_BASIS[source], "latency": latency,
    }


def fold_local(row, member):
    if member == "A":
        stage1 = row["two_stage"].get("stage1_output") or ""
        reference = row["single_stage"].get("stage1_output") or ""
    else:
        stage1 = row["stage1"]["output"]
        reference = row["single_stage"]["output"]
    if not stage1 or stage1 != reference:
        raise ValueError(f"Stage-one mismatch for {member} {row['sample_id']}")
    result = {}
    for condition in CONDITIONS:
        item = row[condition]
        is_cot = condition != "direct"
        truncated = item.get("truncated", item["finish_reason"] == "length")
        if member == "D" and is_cot:
            truncated = truncated or row["stage1"]["truncated"]
        result[condition] = normalized(
            member, correct=item["correct"], pred=item["pred_value"],
            pred_raw=item["pred_raw"], output=item.get("final_output", item.get("output")),
            method=item["extract_method"], fallback=item["used_fallback"],
            parse_fail=item["parse_fail"], truncated=truncated,
            call_failed=item.get("call_failed"), tokens=item["completion_tokens"],
            latency=item["latency_s"], stage1=stage1 if is_cot else "",
        )
    return row["gold_value"], result


def fold_b(row):
    items = row["conditions"]
    two = items["two_stage_A"]
    single = items["single_stage_A"]
    stage1 = two["output_stage1"]
    shared_call = two["calls"][0]
    if not stage1 or stage1 != single["output_stage1"] or stage1 != shared_call["text"]:
        raise ValueError(f"Stage-one mismatch for B {row['sample_id']}")
    result = {}
    for condition, key, output_key in zip(
        CONDITIONS, ("direct", "two_stage_A", "single_stage_A"),
        ("output", "output_stage2", "output_stage1"),
    ):
        item = items[key]
        calls = [shared_call] if condition == "single_stage" else item["calls"]
        result[condition] = normalized(
            "B", correct=item["correct"], pred=item["pred_normalized"],
            pred_raw=item["pred_raw"], output=item[output_key], method=item["parse_rule"],
            fallback=item["fallback_used"], parse_fail=item["parse_status"] != "ok",
            truncated=item["truncated"], call_failed=any(c.get("error") for c in calls),
            tokens=sum(c["output_tokens"] for c in calls),
            latency=sum(c["elapsed_ms"] for c in calls) / 1000,
            stage1=stage1 if condition != "direct" else "",
        )
    return row["gold_answer"], result


def fold_c(row):
    two = row["exp2_two_stage_cot"]
    stage1 = two["stage1_output"]
    if not stage1 or stage1 != row["exp3_single_stage_cot"]["reused_stage1_output"]:
        raise ValueError(f"Stage-one mismatch for C {row['sample_id']}")
    result = {}
    for condition, key, output_key in zip(
        CONDITIONS, ("exp1_direct", "exp2_two_stage_cot", "exp3_single_stage_cot"),
        ("raw_output", "stage2_raw_output", "reused_stage1_output"),
    ):
        item = row[key]
        result[condition] = normalized(
            "C", correct=item["is_correct"], pred=item["extracted_answer"],
            pred_raw=item["extracted_answer"], output=item[output_key], method=item["match_rule"],
            fallback=item["used_fallback"], parse_fail=item["parse_failed"],
            truncated=item.get("truncated", False) or item.get("stage1_truncated", False)
            or item.get("stage2_truncated", False),
            call_failed=item["call_failed"], tokens=item["total_tokens"],
            latency=item["latency_sec"], stage1=stage1 if condition != "direct" else "",
        )
    return row["gold_answer"], result


def merge(submission, c_results):
    if not (submission / CONFIG_REF).is_file():
        raise FileNotFoundError(submission / CONFIG_REF)
    main = submission / "results" / "main"
    files = {
        "A": main / "A" / "A_results_50.jsonl",
        "B": main / "B" / "original_handoff" / "B_test50_v2_per_item.jsonl",
        "C": c_results,
        "D": main / "D" / "逐题结果_50行.jsonl",
    }
    merged = []
    for member in MEMBERS:
        config_field = CONFIG_IDS[member]
        rows = read_jsonl(files[member])
        expected = {r["sample_id"]: r for r in
                    read_jsonl(submission / "data" / f"{member}_test_50.jsonl")}
        if len(rows) != 50 or len(expected) != 50 or {r["sample_id"] for r in rows} != set(expected):
            raise ValueError(f"{member} must contain exactly the 50 IDs in its fixed split")
        for item in sorted(rows, key=lambda r: r["sample_id"]):
            sid = item["sample_id"]
            if item["question"].strip() != expected[sid]["question"].strip():
                raise ValueError(f"Question does not match shard {member}, sample {sid}")
            if member == "B":
                gold, conditions = fold_b(item)
            elif member == "C":
                gold, conditions = fold_c(item)
            else:
                gold, conditions = fold_local(item, member)
            if number(gold) != number(expected[sid]["answer"].rsplit("####", 1)[1].strip()):
                raise ValueError(f"Reference answer does not match shard {member}, sample {sid}")
            merged.append({
                "shard": member, "sample_id": sid,
                "item_id": f"GSM8K-{'B' if member == 'B' else 'T'}{sid}",
                "config_ref": CONFIG_REF, "config_id": item[config_field],
                "question": item["question"], "gold": number(gold), "conds": conditions,
            })
    if len(merged) != 200 or len({r["sample_id"] for r in merged}) != 200:
        raise ValueError("The four fixed shards must contain 200 disjoint sample IDs")
    return merged


def wilson(correct, n):
    z = 1.959963984540054
    p = correct / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return [max(0, center - margin), min(1, center + margin)]


def paired(rows, first, second):
    counts = Counter((r["conds"][first]["correct"], r["conds"][second]["correct"]) for r in rows)
    before_only, after_only = counts[True, False], counts[False, True]
    n = before_only + after_only
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(before_only, after_only) + 1)) / 2**n)
    return {
        "both_correct": counts[True, True], "first_only": before_only,
        "second_only": after_only, "both_wrong": counts[False, False], "p": p,
    }


def summarize(rows):
    data = {"n_items": len(rows), "n_unique_ids": len(rows), "duplicates": [], "missing_ids": []}
    data["cost_note"] = COST_NOTE
    data["fallback_note"] = "按各片原记录的标记统计，提取规则的兜底定义有差异。"
    data["by_shard"] = {}
    data["cost_by_shard"] = {}
    for member in MEMBERS:
        shard = [r for r in rows if r["shard"] == member]
        data["by_shard"][member] = {}
        data["cost_by_shard"][member] = {}
        for condition in CONDITIONS:
            values = [r["conds"][condition] for r in shard]
            data["by_shard"][member][condition] = sum(r["correct"] for r in values)
            data["cost_by_shard"][member][condition] = {
                "token_basis": TOKEN_BASIS[member],
                "tokens": sum(r["tokens"] for r in values), "tokens_n": len(values),
                "latency": round(sum(r["latency"] for r in values), 8), "latency_n": len(values),
                "fallback": sum(r["fallback"] for r in values),
            }
    for condition in CONDITIONS:
        values = [r["conds"][condition] for r in rows]
        n, correct = len(values), sum(r["correct"] for r in values)
        data[condition] = {
            "correct": correct, "n": n, "acc": correct / n, "ci95": wilson(correct, n),
            "parse_fail": sum(r["parse_fail"] for r in values),
            "truncated": sum(r["truncated"] for r in values),
            "fallback": sum(r["fallback"] for r in values),
        }
    for first, second in (("direct", "two_stage"), ("single_stage", "two_stage"), ("direct", "single_stage")):
        data[f"paired_{first}_vs_{second}"] = paired(rows, first, second)
    return data


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def write_outputs(rows, summary, output):
    output.mkdir(parents=True, exist_ok=True)
    (output / "原始逐题记录_200.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8",
    )
    (output / "汇总_200.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_csv(output / "200题三组结果汇总.csv",
              ["实验条件", "样本数", "正确数", "准确率(%)", "95%CI 下限", "95%CI 上限", "截断", "解析失败", "兜底提取"],
              [[label, s["n"], s["correct"], f"{100*s['acc']:.1f}",
                *(f"{100*v:.1f}" for v in s["ci95"]), s["truncated"], s["parse_fail"], s["fallback"]]
               for condition, label in zip(CONDITIONS, LABELS) for s in [summary[condition]]])
    write_csv(output / "200题逐题合并数据.csv",
              ["shard", "sample_id", "gold", "config_ref", "config_id", "token_basis", "direct_c", "two_c", "single_c",
               "direct_tok", "two_tok", "single_tok"],
              [[r["shard"], r["sample_id"], r["gold"], r["config_ref"], r["config_id"], TOKEN_BASIS[r["shard"]],
                *(r["conds"][c]["correct"] for c in CONDITIONS), *(r["conds"][c]["tokens"] for c in CONDITIONS)] for r in rows])
    write_csv(output / "四片生成成本.csv", ["分片", "条件", "token 口径", "题数", "合计 token", "平均 token", "平均耗时(秒)"],
              [[m, label, d["token_basis"], d["tokens_n"], d["tokens"], f"{d['tokens']/d['tokens_n']:.2f}",
                f"{d['latency']/d['latency_n']:.4f}"]
               for m in MEMBERS for c, label in zip(CONDITIONS, LABELS) for d in [summary["cost_by_shard"][m][c]]])


def plot_accuracy(summary, path):
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
                        "axes.unicode_minus": False})
    fig, ax = plt.subplots(figsize=(8, 5))
    values = [100 * summary[c]["acc"] for c in CONDITIONS]
    bars = ax.bar(LABELS, values, color=["#95a5a6", "#3498db", "#2ecc71"])
    ax.bar_label(bars, [f"{v:.1f}%" for v in values], padding=3)
    ax.set(title="全组 200 题三组实验准确率对比", ylabel="准确率（%）", ylim=(0, 105))
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission-root", required=True, type=Path)
    parser.add_argument("--c-results", type=Path, help="Default: results/main/C/C_results_50.jsonl under the submission root")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--plot", action="store_true", help="Regenerate the accuracy PNG with Matplotlib")
    args = parser.parse_args()
    c_path = args.c_results or args.submission_root / "results" / "main" / "C" / "C_results_50.jsonl"
    rows = merge(args.submission_root, c_path)
    summary = summarize(rows)
    write_outputs(rows, summary, args.output_dir)
    if args.plot:
        plot_accuracy(summary, args.output_dir / "全组200题准确率对比图.png")
    for condition, label in zip(CONDITIONS, LABELS):
        s = summary[condition]
        print(f"{label}: {s['correct']}/{s['n']} ({100*s['acc']:.1f}%)")
    for first, second in (("direct", "two_stage"), ("single_stage", "two_stage")):
        s = summary[f"paired_{first}_vs_{second}"]
        print(f"{first} -> {second}: {s['second_only']} improved, {s['first_only']} regressed, p={s['p']:.6g}")


if __name__ == "__main__":
    main()
