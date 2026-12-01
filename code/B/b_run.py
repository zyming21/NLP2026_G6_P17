"""
成员 B 实验主入口：三组核心实验 + 触发提示扩展实验
===================================================
四组条件（详见 b_config.CONDITIONS）：
  ① direct         题目 + 最终答案提示 -> 1 次调用 -> 程序抽取
  ② two_stage_A    题目 + CoT 触发提示 -> 推理 z -> 第二次调用 -> 程序抽取
  ③ single_stage_A 复用 ② 的**同一次**第一阶段输出 z，删除第二次调用 -> 程序抽取
  ④ two_stage_B    触发提示换为事先固定的 B，独立跑完整两阶段

②③ 严格共享同一段 z，不分别重新生成推理过程。

用法：
  python b_run.py --split pilot --limit 2 --out results/smoke.jsonl
  python b_run.py --split pilot --out results/B_pilot20.jsonl
  python b_run.py --split test  --out results/B_test50_per_item.jsonl
  python b_run.py --split test  --out results/B_test50_per_item.jsonl --resume
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import b_config as C
from b_common import (
    append_jsonl, difficulty_bucket, direct_prompt, extract_prediction,
    gold_from_answer, load_jsonl, read_jsonl, score, stage1_prompt, stage2_prompt,
)
from b_model import LocalQwenDecoder

MAX_RETRIES = 2  # 仅针对调用异常重试；贪心解码本身确定


def decode_with_retry(decoder, prompt, max_new_tokens, stage):
    r = decoder.decode(prompt, max_new_tokens, stage)
    retries = 0
    while r.error is not None and retries < MAX_RETRIES:
        retries += 1
        print(f"[retry {retries}] {stage}", flush=True)
        time.sleep(1.0)
        r = decoder.decode(prompt, max_new_tokens, stage)
    d = r.as_dict()
    d["retries"] = retries
    return d


def _pack_condition(text, gold, calls, model_calls, stage1_shared=False, parse_ms=0.0):
    if not text and any(c.get("error") for c in calls):
        status = "call_failed"
        ex = {"pred_raw": None, "pred_normalized": None, "parse_rule": None,
              "fallback_used": False, "parse_status": status}
    else:
        ex = extract_prediction(text)
    d = {
        **ex,
        "correct": score(gold, ex["pred_normalized"]),
        "model_calls": model_calls,
        "stage1_shared_with_two_stage_A": stage1_shared,
        "parse_ms": round(parse_ms, 3),
        "total_ms": round(sum(c.get("elapsed_ms", 0) for c in calls) + parse_ms, 2),
        "input_tokens": sum(c.get("input_tokens", 0) for c in calls),
        "output_tokens": sum(c.get("output_tokens", 0) for c in calls),
        "truncated": any(c.get("truncated", False) for c in calls),
        "call_errors": [c["error"] for c in calls if c.get("error")],
        "retries": sum(c.get("retries", 0) for c in calls),
        "calls": calls,
    }
    return d


def run_item(row, decoder, conditions, split):
    q = row["question"]
    gold = gold_from_answer(row["answer"])
    sid = row.get("sample_id", f"pilot-{row['_line_no']}")
    if split == "test":
        sid = int(sid)

    t0 = time.perf_counter()
    zA = zB = aA = aB = None
    c_direct = None
    p_direct = p_stage1_A = p_stage2_A = p_stage1_B = p_stage2_B = ""

    # ① 直接回答
    if "direct" in conditions:
        p_direct = direct_prompt(q)
        c_direct = decode_with_retry(decoder, p_direct, C.MAX_NEW_TOKENS_ANSWER, "direct")

    # ② / ③ 共享的第一阶段输出
    if "two_stage_A" in conditions or "single_stage_A" in conditions:
        p_stage1_A = stage1_prompt(q, "A")
        zA = decode_with_retry(decoder, p_stage1_A, C.MAX_NEW_TOKENS_STAGE1, "stage1_A")

    # ② 第二阶段
    if "two_stage_A" in conditions:
        p_stage2_A = stage2_prompt(q, zA["text"], "A")
        aA = decode_with_retry(decoder, p_stage2_A, C.MAX_NEW_TOKENS_ANSWER, "stage2_A")

    # ④ 触发提示 B（独立完整两阶段）
    if "two_stage_B" in conditions:
        p_stage1_B = stage1_prompt(q, "B")
        zB = decode_with_retry(decoder, p_stage1_B, C.MAX_NEW_TOKENS_STAGE1, "stage1_B")
        p_stage2_B = stage2_prompt(q, zB["text"], "B")
        aB = decode_with_retry(decoder, p_stage2_B, C.MAX_NEW_TOKENS_ANSWER, "stage2_B")

    out = {}
    if "direct" in conditions:
        out["direct"] = {
            **_pack_condition(c_direct["text"], gold, [c_direct], 1),
            "prompt": p_direct, "output": c_direct["text"],
        }

    if "two_stage_A" in conditions:
        out["two_stage_A"] = {
            **_pack_condition(aA["text"], gold, [zA, aA], 2),
            "prompt_stage1": p_stage1_A, "output_stage1": zA["text"],
            "prompt_stage2": p_stage2_A, "output_stage2": aA["text"],
        }

    if "single_stage_A" in conditions:
        t1 = time.perf_counter()
        single = _pack_condition(zA["text"], gold, [zA], 0, stage1_shared=True)
        parse_ms = (time.perf_counter() - t1) * 1000
        # 该消融条件本身 0 次模型调用：第一阶段输出由 two_stage_A 复用，不重复计费
        single["model_calls"] = 0
        single["parse_ms"] = round(parse_ms, 3)
        single["total_ms"] = round(parse_ms, 2)
        single["input_tokens"] = 0
        single["output_tokens"] = 0
        single["calls"] = []  # 完整 zA 保存在 two_stage_A，可追溯
        single.update(prompt_stage1=p_stage1_A, output_stage1=zA["text"])
        single["reused_stage1_output_of"] = "two_stage_A"
        out["single_stage_A"] = single

    if "two_stage_B" in conditions:
        out["two_stage_B"] = {
            **_pack_condition(aB["text"], gold, [zB, aB], 2),
            "prompt_stage1": p_stage1_B, "output_stage1": zB["text"],
            "prompt_stage2": p_stage2_B, "output_stage2": aB["text"],
        }

    return {
        "sample_id": sid, "split": split, "question": q,
        "gold_answer": gold, "gold_reference_cot": row["answer"],
        "difficulty": difficulty_bucket(row["answer"]),
        "config_fingerprint": C.config_fingerprint(),
        "conditions": out,
        "wall_ms": round((time.perf_counter() - t0) * 1000, 2),
    }


def main():
    ap = argparse.ArgumentParser(description="成员 B：Zero-shot-CoT 三组实验 + 触发提示扩展")
    ap.add_argument("--split", choices=["pilot", "test"], default="test")
    ap.add_argument("--limit", type=int, default=0, help="0 = 全部")
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--conditions", type=str, default=",".join(C.CONDITIONS))
    ap.add_argument("--prompt-wrapper", choices=["raw", "chat", "chat_prefix"], default=C.PROMPT_WRAPPER)
    ap.add_argument("--model-dir", type=str, default=str(C.MODEL_DIR))
    ap.add_argument("--resume", action="store_true", help="跳过已完成的 sample_id")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    C.PROMPT_WRAPPER = args.prompt_wrapper
    src = C.PILOT_FILE if args.split == "pilot" else C.TEST_FILE
    out_path = Path(args.out) if args.out else C.RESULTS_DIR / f"B_{args.split}_per_item.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.overwrite and out_path.exists():
        out_path.unlink()

    rows = load_jsonl(src)
    if args.limit:
        rows = rows[: args.limit]
    done = set()
    if args.resume:
        done = {r["sample_id"] for r in read_jsonl(out_path)}
        print(f"[resume] 已完成 {len(done)} 题，跳过", flush=True)

    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    unknown = set(conditions) - set(C.CONDITIONS)
    if unknown:
        raise ValueError(f"未知条件: {unknown}")

    print("=" * 78, flush=True)
    print(f"成员 B | split={args.split} | 题数={len(rows)} | 条件={conditions}", flush=True)
    print(f"config_fingerprint={C.config_fingerprint()} | wrapper={args.prompt_wrapper}", flush=True)
    print(f"model={args.model_dir} | 输出={out_path}", flush=True)
    print("=" * 78, flush=True)

    decoder = LocalQwenDecoder(model_dir=args.model_dir, prompt_wrapper=args.prompt_wrapper)
    n_ok = 0
    for i, row in enumerate(rows, 1):
        sid = row.get("sample_id", f"pilot-{row['_line_no']}")
        if args.split == "test":
            sid = int(sid)
        if sid in done:
            continue
        rec = run_item(row, decoder, conditions, args.split)
        append_jsonl(out_path, rec)
        n_ok += 1
        brief = " ".join(
            f"{c}={'✓' if v['correct'] else '✗'}/{v['parse_status']}"
            for c, v in rec["conditions"].items()
        )
        print(f"[{i:>3}/{len(rows)}] id={sid:<5} gold={rec['gold_answer']:<8} {brief} "
              f"{rec['wall_ms']/1000:.1f}s", flush=True)

    print(f"[done] 新完成 {n_ok} 题 -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
