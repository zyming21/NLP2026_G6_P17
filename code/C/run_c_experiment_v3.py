# -*- coding: utf-8 -*-
"""GSM8K Zero-shot-CoT three-condition experiment (final v3).

Conditions:
  1) Direct answer baseline: one call, explicit answer-only instruction.
  2) Two-stage Zero-shot-CoT: reasoning call + answer-extraction call.
  3) Single-stage CoT ablation: reuse the exact stage-1 output from condition 2.

No third-party packages are required. Read the API key from the provider's environment variable.
"""

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import tempfile
import time
import urllib.error
import urllib.request
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, List, Optional, Tuple


# =============================================================================
# 1. CONFIGURATION
# =============================================================================

PROVIDER = "siliconflow"

PROVIDER_CONFIGS = {
    "siliconflow": {
        "base_url": "https://api.siliconflow.cn/v1",
        "model": "Qwen/Qwen2.5-7B-Instruct",
        "key_env": "SILICONFLOW_API_KEY",
    },
    "dashscope": {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model": "qwen2.5-7b-instruct",
        "key_env": "DASHSCOPE_API_KEY",
    },
}

TEMPERATURE = 0.0
STAGE1_MAX_TOKENS = 512
DIRECT_MAX_TOKENS = 128
STAGE2_MAX_TOKENS = 64

STAGE1_TRIGGER = "Let's think step by step."
DIRECT_ANSWER_TRIGGER = "The answer (arabic numerals) is"
STAGE2_ANSWER_TRIGGER = "Therefore, the answer (arabic numerals) is"

DIRECT_SYSTEM_PROMPT = (
    "You solve arithmetic word problems. Return ONLY the final numerical answer. "
    "Do not show reasoning, explanation, units, or any other text."
)
STAGE2_SYSTEM_PROMPT = (
    "Read the problem and the supplied reasoning. Return ONLY the final numerical answer. "
    "Do not show explanation, units, or any other text."
)

MAX_RETRIES = 4
REQUEST_TIMEOUT_SEC = 90
PIPELINE_VERSION = "gsm8k-zero-shot-cot-final-v3-2026-11-14"
PARSER_VERSION = "explicit-then-conclusion-line-then-last-number-v2"
USER_AGENT = "ZeroShotCoT-GSM8K-Evaluator/3.0"


# =============================================================================
# 2. DATA AND NUMBER PARSING
# =============================================================================

# Thousands separators are accepted only in conventional groups, preventing
# accidental matching of fragments inside malformed decimals.
NUMBER_PATTERN = r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
NUMBER_RE = re.compile(NUMBER_PATTERN)


def get_sample_id(item: Dict[str, Any], fallback_idx: int) -> Any:
    for key in ("sample_id", "id", "idx", "index", "question_id"):
        if key in item and item[key] is not None:
            return item[key]
    return fallback_idx


def normalize_number_str(value: str) -> Optional[str]:
    if value is None:
        return None
    cleaned = str(value).strip().replace(",", "").replace("$", "")
    cleaned = cleaned.rstrip(".,;:，。；：")
    try:
        number = Decimal(cleaned)
        if not number.is_finite():
            return None
        if number == number.to_integral_value():
            return str(int(number))
        return format(number.normalize(), "f")
    except (InvalidOperation, ValueError):
        return None


def extract_gold_answer(raw_answer: Any) -> str:
    text = str(raw_answer)
    match = re.search(r"####\s*(" + NUMBER_PATTERN + r")", text)
    if match:
        normalized = normalize_number_str(match.group(1))
        if normalized is not None:
            return normalized
    numbers = NUMBER_RE.findall(text)
    if numbers:
        normalized = normalize_number_str(numbers[-1])
        if normalized is not None:
            return normalized
    raise ValueError("无法从标准答案字段解析数值：" + text[:300])


def _result(value: Optional[str], rule: str, fallback: bool) -> Dict[str, Any]:
    return {
        "extracted_answer": value,
        "parse_failed": value is None,
        "used_fallback": fallback,
        "match_rule": rule,
    }


def extract_prediction(text: str, is_short_answer_stage: bool = False) -> Dict[str, Any]:
    """Fixed, auditable answer extraction.

    Priority:
      1. Explicit final-answer markers (answer is / final answer / #### / boxed).
      2. For answer-only calls, a number at the start of the output.
      3. For reasoning outputs, the first number in the final conclusion line
         (So / Therefore / Thus / Hence / Consequently ...).
      4. Task-prescribed last-number fallback, explicitly flagged for review.

    The conclusion-line rule addresses common GSM8K endings such as
    "So, she earned $10 for 50 minutes" without silently treating 50 as the answer.
    It remains a heuristic and is recorded separately from explicit extraction.
    """
    if not text or not str(text).strip():
        return _result(None, "empty_output", False)

    cleaned = str(text).strip()

    explicit_patterns = [
        r"(?:therefore\s*,?\s*)?(?:the\s+)?answer(?:\s*\([^)]*\))?\s*(?:is|would\s+be|=|:)\s*\$?\s*(" + NUMBER_PATTERN + r")(?!\d)",
        r"final\s+answer\s*(?:is|=|:)\s*\$?\s*(" + NUMBER_PATTERN + r")(?!\d)",
        r"####\s*\$?\s*(" + NUMBER_PATTERN + r")(?!\d)",
        r"\\boxed\s*\{\s*\$?\s*(" + NUMBER_PATTERN + r")\s*\}",
    ]
    explicit_matches = []
    for pattern in explicit_patterns:
        for match in re.finditer(pattern, cleaned, flags=re.IGNORECASE):
            explicit_matches.append(match)
    if explicit_matches:
        match = max(explicit_matches, key=lambda item: item.start())
        normalized = normalize_number_str(match.group(1))
        if normalized is not None:
            return _result(normalized, "explicit_statement", False)

    if is_short_answer_stage:
        leading = re.match(
            r"^\s*[=:：]?\s*\$?\s*(" + NUMBER_PATTERN + r")(?!\d)",
            cleaned,
        )
        if leading:
            normalized = normalize_number_str(leading.group(1))
            if normalized is not None:
                return _result(normalized, "direct_continuation", False)

    # Find conclusion sentences/lines near the end. For examples such as:
    # "Therefore, Tina makes $990.00 for working 10 hours ... 5 days."
    # the first number after the conclusion cue is the final result.
    conclusion_pattern = re.compile(
        r"(?im)^\s*(?:[-*>]\s*)?(?:so|therefore|thus|hence|consequently|in conclusion|overall)\b[^\n]*"
    )
    conclusions = list(conclusion_pattern.finditer(cleaned))
    if conclusions:
        conclusion = conclusions[-1].group(0)
        numbers = NUMBER_RE.findall(conclusion)
        if numbers:
            normalized = normalize_number_str(numbers[0])
            if normalized is not None:
                return _result(normalized, "conclusion_line_first_number", True)

    numbers = NUMBER_RE.findall(cleaned)
    for candidate in reversed(numbers):
        normalized = normalize_number_str(candidate)
        if normalized is not None:
            return _result(normalized, "last_number_fallback", True)

    return _result(None, "no_number_found", False)


# =============================================================================
# 3. API CALLS
# =============================================================================

DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def failed_call(message: str, reason: str = "call_failed") -> Dict[str, Any]:
    return {
        "output_text": "",
        "finish_reason": reason,
        "truncated": False,
        "call_failed": True,
        "error_msg": message,
        "latency_sec": 0.0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "attempts": 0,
    }


def call_llm(
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    max_tokens: int,
    system_prompt: Optional[str] = None,
) -> Dict[str, Any]:
    endpoint = base_url.rstrip("/") + "/chat/completions"
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    payload = {
        "model": model,
        "messages": messages,
        "temperature": TEMPERATURE,
        "max_tokens": max_tokens,
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": "Bearer " + api_key.strip(),
        "User-Agent": USER_AGENT,
    }

    last_error = "未知 API 错误"
    for attempt in range(1, MAX_RETRIES + 1):
        started = time.perf_counter()
        request = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
        try:
            with DIRECT_OPENER.open(request, timeout=REQUEST_TIMEOUT_SEC) as response:
                response_text = response.read().decode("utf-8", errors="replace")
            elapsed = round(time.perf_counter() - started, 4)
            response_json = json.loads(response_text)
            choices = response_json.get("choices") or []
            if not choices:
                return failed_call("API 响应中没有 choices 字段", "invalid_response")

            choice = choices[0]
            message = choice.get("message") or {}
            content = message.get("content") or ""
            if isinstance(content, list):
                content = "".join(
                    part.get("text", "") if isinstance(part, dict) else str(part)
                    for part in content
                )
            finish_reason = choice.get("finish_reason") or "unknown"
            usage = response_json.get("usage") or {}
            prompt_tokens = int(usage.get("prompt_tokens") or 0)
            completion_tokens = int(usage.get("completion_tokens") or 0)
            total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))

            return {
                "output_text": str(content),
                "finish_reason": finish_reason,
                "truncated": finish_reason == "length",
                "call_failed": False,
                "error_msg": None,
                "latency_sec": elapsed,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
                "attempts": attempt,
            }

        except urllib.error.HTTPError as error:
            details = error.read().decode("utf-8", errors="replace").replace(api_key, "[REDACTED]")
            last_error = "HTTP {}: {}".format(error.code, details[:1200])
            if error.code in (400, 401, 403, 404):
                print("  [API 错误] " + last_error)
                return failed_call(last_error, "http_{}".format(error.code))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as error:
            last_error = str(error).replace(api_key, "[REDACTED]")
        except Exception as error:
            last_error = "{}: {}".format(type(error).__name__, error).replace(api_key, "[REDACTED]")

        if attempt < MAX_RETRIES:
            wait_seconds = min(2 * attempt, 10)
            print("  [重试] {}/{} 失败：{}；等待 {} 秒".format(
                attempt, MAX_RETRIES, last_error, wait_seconds
            ))
            time.sleep(wait_seconds)

    return failed_call(last_error)


# =============================================================================
# 4. RUN THREE CONDITIONS ON ONE SAMPLE
# =============================================================================


def is_correct(parsed: Dict[str, Any], gold: str, call: Dict[str, Any]) -> bool:
    return (
        not call.get("call_failed", False)
        and not call.get("truncated", False)
        and not parsed.get("parse_failed", True)
        and parsed.get("extracted_answer") == gold
    )


def run_three_conditions(
    base_url: str,
    api_key: str,
    model: str,
    item: Dict[str, Any],
    sample_id: Any,
    shard: str,
    config: Dict[str, Any],
) -> Dict[str, Any]:
    question = str(item.get("question", item.get("input", ""))).strip()
    raw_gold = item.get("answer", item.get("gold_answer", item.get("target", "")))
    if not question:
        raise ValueError("sample_id={} 缺少 question/input 字段".format(sample_id))
    gold = extract_gold_answer(raw_gold)

    # ① Direct-answer baseline: one call, no CoT trigger.
    direct_prompt = (
        "Q: {}\nPlease solve the problem. Output only the final numerical answer, "
        "without explanation or units.\nA: {}"
    ).format(question, DIRECT_ANSWER_TRIGGER)
    direct_call = call_llm(
        base_url, api_key, model, direct_prompt, DIRECT_MAX_TOKENS, DIRECT_SYSTEM_PROMPT
    )
    direct_parse = extract_prediction(direct_call["output_text"], is_short_answer_stage=True)

    # ② and ③ share exactly one stage-1 generation.
    stage1_prompt = "Q: {}\nA: {}".format(question, STAGE1_TRIGGER)
    stage1_call = call_llm(
        base_url, api_key, model, stage1_prompt, STAGE1_MAX_TOKENS, system_prompt=None
    )
    stage1_output = stage1_call["output_text"]

    # ③ Single-stage ablation: parse the shared stage-1 text directly.
    single_parse = extract_prediction(stage1_output, is_short_answer_stage=False)

    # ② Second-stage answer extraction. Skip if stage 1 failed or was truncated.
    stage2_prompt = "{} {}\n{}".format(stage1_prompt, stage1_output, STAGE2_ANSWER_TRIGGER)
    if stage1_call["call_failed"] or stage1_call["truncated"]:
        stage2_call = failed_call(
            "第一阶段失败或发生截断，按实验规则不执行第二阶段",
            "skipped_invalid_stage1",
        )
    else:
        stage2_call = call_llm(
            base_url, api_key, model, stage2_prompt, STAGE2_MAX_TOKENS, STAGE2_SYSTEM_PROMPT
        )
    two_parse = extract_prediction(stage2_call["output_text"], is_short_answer_stage=True)

    return {
        "sample_id": sample_id,
        "shard": shard,
        "question": question,
        "gold_answer_raw": raw_gold,
        "gold_answer": gold,
        "config": config,
        "config_hash": config["config_hash"],
        "exp1_direct": {
            "prompt": direct_prompt,
            "system_prompt": DIRECT_SYSTEM_PROMPT,
            "raw_output": direct_call["output_text"],
            "extracted_answer": direct_parse["extracted_answer"],
            "is_correct": is_correct(direct_parse, gold, direct_call),
            "parse_failed": direct_parse["parse_failed"],
            "used_fallback": direct_parse["used_fallback"],
            "match_rule": direct_parse["match_rule"],
            "truncated": direct_call["truncated"],
            "finish_reason": direct_call["finish_reason"],
            "call_failed": direct_call["call_failed"],
            "error_msg": direct_call["error_msg"],
            "latency_sec": direct_call["latency_sec"],
            "prompt_tokens": direct_call["prompt_tokens"],
            "completion_tokens": direct_call["completion_tokens"],
            "total_tokens": direct_call["total_tokens"],
            "attempts": direct_call["attempts"],
        },
        "exp2_two_stage_cot": {
            "stage1_prompt": stage1_prompt,
            "stage1_output": stage1_output,
            "stage1_truncated": stage1_call["truncated"],
            "stage1_finish_reason": stage1_call["finish_reason"],
            "stage2_prompt": stage2_prompt,
            "stage2_system_prompt": STAGE2_SYSTEM_PROMPT,
            "stage2_raw_output": stage2_call["output_text"],
            "extracted_answer": two_parse["extracted_answer"],
            "is_correct": (
                not stage1_call["call_failed"]
                and not stage1_call["truncated"]
                and is_correct(two_parse, gold, stage2_call)
            ),
            "parse_failed": two_parse["parse_failed"],
            "used_fallback": two_parse["used_fallback"],
            "match_rule": two_parse["match_rule"],
            "stage2_truncated": stage2_call["truncated"],
            "stage2_finish_reason": stage2_call["finish_reason"],
            "call_failed": stage1_call["call_failed"] or stage2_call["call_failed"],
            "stage1_error_msg": stage1_call["error_msg"],
            "stage2_error_msg": stage2_call["error_msg"],
            "latency_sec": round(stage1_call["latency_sec"] + stage2_call["latency_sec"], 4),
            "stage1_tokens": stage1_call["total_tokens"],
            "stage2_tokens": stage2_call["total_tokens"],
            "total_tokens": stage1_call["total_tokens"] + stage2_call["total_tokens"],
            "stage1_attempts": stage1_call["attempts"],
            "stage2_attempts": stage2_call["attempts"],
        },
        "exp3_single_stage_cot": {
            "reused_stage1_prompt": stage1_prompt,
            "reused_stage1_output": stage1_output,
            "extracted_answer": single_parse["extracted_answer"],
            "is_correct": is_correct(single_parse, gold, stage1_call),
            "parse_failed": single_parse["parse_failed"],
            "used_fallback": single_parse["used_fallback"],
            "match_rule": single_parse["match_rule"],
            "truncated": stage1_call["truncated"],
            "finish_reason": stage1_call["finish_reason"],
            "call_failed": stage1_call["call_failed"],
            "error_msg": stage1_call["error_msg"],
            "latency_sec": stage1_call["latency_sec"],
            "total_tokens": stage1_call["total_tokens"],
        },
    }


# =============================================================================
# 5. METRICS AND REPORTS
# =============================================================================


def condition_metrics(records: List[Dict[str, Any]], key: str) -> Dict[str, Any]:
    rows = [record[key] for record in records]
    count = len(rows)
    correct = sum(bool(row.get("is_correct", False)) for row in rows)
    parse_failed = sum(bool(row.get("parse_failed", False)) for row in rows)
    fallback = sum(bool(row.get("used_fallback", False)) for row in rows)
    call_failed = sum(bool(row.get("call_failed", False)) for row in rows)

    if key == "exp2_two_stage_cot":
        truncated = sum(
            bool(row.get("stage1_truncated", False) or row.get("stage2_truncated", False))
            for row in rows
        )
    else:
        truncated = sum(bool(row.get("truncated", False)) for row in rows)

    conclusion_rule = sum(row.get("match_rule") == "conclusion_line_first_number" for row in rows)
    explicit_rule = sum(row.get("match_rule") == "explicit_statement" for row in rows)
    avg_latency = sum(float(row.get("latency_sec", 0) or 0) for row in rows) / count if count else 0
    avg_tokens = sum(int(row.get("total_tokens", 0) or 0) for row in rows) / count if count else 0
    total_tokens = sum(int(row.get("total_tokens", 0) or 0) for row in rows)

    return {
        "count": count,
        "correct": correct,
        "accuracy_pct": round(correct * 100 / count, 2) if count else 0,
        "parse_failed": parse_failed,
        "used_fallback": fallback,
        "conclusion_rule": conclusion_rule,
        "explicit_rule": explicit_rule,
        "truncated": truncated,
        "call_failed": call_failed,
        "avg_latency_sec": round(avg_latency, 3),
        "avg_tokens": round(avg_tokens, 1),
        "total_tokens": total_tokens,
    }


def _case_block(record: Dict[str, Any]) -> str:
    e1 = record["exp1_direct"]
    e2 = record["exp2_two_stage_cot"]
    e3 = record["exp3_single_stage_cot"]
    return (
        "### Sample ID: {} | Gold: {}\n\n"
        "**Question:** {}\n\n"
        "- Direct: pred={}, correct={}, truncated={}, parser={}\n"
        "```text\n{}\n```\n\n"
        "- Stage 1 output (truncated={}):\n"
        "```text\n{}\n```\n\n"
        "- Two-stage: pred={}, correct={}, stage2_truncated={}, parser={}\n"
        "```text\n{}\n```\n\n"
        "- Single-stage: pred={}, correct={}, parser={}\n\n"
    ).format(
        record["sample_id"], record["gold_answer"], record["question"],
        e1["extracted_answer"], e1["is_correct"], e1["truncated"], e1["match_rule"], e1["raw_output"],
        e2["stage1_truncated"], e2["stage1_output"],
        e2["extracted_answer"], e2["is_correct"], e2["stage2_truncated"], e2["match_rule"], e2["stage2_raw_output"],
        e3["extracted_answer"], e3["is_correct"], e3["match_rule"],
    )


def write_candidate_cases(records: List[Dict[str, Any]], path: str) -> None:
    categories = [
        ("主实验增益：直接回答错误、两阶段正确",
         [r for r in records if not r["exp1_direct"]["is_correct"] and r["exp2_two_stage_cot"]["is_correct"]]),
        ("消融关键案例：单阶段错误、两阶段正确",
         [r for r in records if not r["exp3_single_stage_cot"]["is_correct"] and r["exp2_two_stage_cot"]["is_correct"]]),
        ("主实验反向：直接回答正确、两阶段错误",
         [r for r in records if r["exp1_direct"]["is_correct"] and not r["exp2_two_stage_cot"]["is_correct"]]),
        ("消融反向：单阶段正确、两阶段错误",
         [r for r in records if r["exp3_single_stage_cot"]["is_correct"] and not r["exp2_two_stage_cot"]["is_correct"]]),
        ("截断、调用失败或解析兜底边界案例",
         [r for r in records if (
             r["exp1_direct"].get("truncated")
             or r["exp2_two_stage_cot"].get("stage1_truncated")
             or r["exp2_two_stage_cot"].get("stage2_truncated")
             or r["exp1_direct"].get("used_fallback")
             or r["exp2_two_stage_cot"].get("used_fallback")
             or r["exp3_single_stage_cot"].get("used_fallback")
         )]),
    ]

    lines = [
        "# C 组候选错误与边界案例\n\n",
        "样本数：{}。以下案例由程序按配对结果及解析/截断标记筛选，提交前请人工核对原始输出。\n\n".format(len(records)),
    ]
    selected_ids = set()
    for title, rows in categories:
        lines.append("## {}\n\n".format(title))
        if not rows:
            lines.append("- 本类别没有样本。\n\n")
            continue
        for row in rows[:12]:
            selected_ids.add(str(row["sample_id"]))
            lines.append(_case_block(row))

    # Ensure a minimum three distinct review candidates if the data permits.
    if len(selected_ids) < 3:
        remaining = [r for r in records if str(r["sample_id"]) not in selected_ids]
        lines.append("## 补充代表性样本（用于人工案例分析）\n\n")
        for row in remaining[: 3 - len(selected_ids)]:
            lines.append(_case_block(row))
            selected_ids.add(str(row["sample_id"]))

    with open(path, "w", encoding="utf-8") as handle:
        handle.write("".join(lines))


def summarize_and_export(records: List[Dict[str, Any]], output_prefix: str) -> None:
    metrics = {
        "①直接回答": condition_metrics(records, "exp1_direct"),
        "②两阶段CoT": condition_metrics(records, "exp2_two_stage_cot"),
        "③单阶段CoT": condition_metrics(records, "exp3_single_stage_cot"),
    }
    unique_ids = len({str(record["sample_id"]) for record in records})

    print("\n" + "=" * 112)
    print("实验结果：n={}，唯一 sample_id={}（应相等）".format(len(records), unique_ids))
    print("=" * 112)
    print("{:<18} {:<16} {:<9} {:<9} {:<9} {:<9} {:<12} {:<10}".format(
        "实验条件", "准确率", "解析失败", "兜底/启发", "截断数", "调用失败", "平均耗时(s)", "平均Tokens"
    ))
    for name, m in metrics.items():
        print("{:<18} {:<16} {:<9} {:<9} {:<9} {:<9} {:<12} {:<10}".format(
            name,
            "{}/{} ({}%)".format(m["correct"], m["count"], m["accuracy_pct"]),
            m["parse_failed"], m["used_fallback"], m["truncated"], m["call_failed"],
            m["avg_latency_sec"], m["avg_tokens"],
        ))
    print("=" * 112)

    exp1 = [r["exp1_direct"]["is_correct"] for r in records]
    exp2 = [r["exp2_two_stage_cot"]["is_correct"] for r in records]
    exp3 = [r["exp3_single_stage_cot"]["is_correct"] for r in records]
    print("配对变化：直接错→两阶段对 {} 题；直接对→两阶段错 {} 题".format(
        sum((not a) and b for a, b in zip(exp1, exp2)),
        sum(a and (not b) for a, b in zip(exp1, exp2)),
    ))
    print("消融变化：单阶段错→两阶段对 {} 题；单阶段对→两阶段错 {} 题".format(
        sum((not a) and b for a, b in zip(exp3, exp2)),
        sum(a and (not b) for a, b in zip(exp3, exp2)),
    ))

    csv_path = output_prefix + "_summary.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "实验条件", "样本数", "正确题数", "准确率(%)", "解析失败数",
            "使用兜底或结论句启发数", "显式答案提取数", "截断样本数", "调用失败数",
            "平均耗时(秒)", "平均Tokens", "总Tokens",
        ])
        for name, m in metrics.items():
            writer.writerow([
                name, m["count"], m["correct"], m["accuracy_pct"], m["parse_failed"],
                m["used_fallback"], m["explicit_rule"], m["truncated"], m["call_failed"],
                m["avg_latency_sec"], m["avg_tokens"], m["total_tokens"],
            ])

    cases_path = output_prefix + "_candidate_cases.md"
    write_candidate_cases(records, cases_path)
    print("已导出：{}".format(csv_path))
    print("已导出：{}".format(cases_path))


# =============================================================================
# 6. CONFIG HASH, RESUME, AND FILE I/O
# =============================================================================


def build_config(model: str, provider: str) -> Dict[str, Any]:
    payload = {
        "pipeline_version": PIPELINE_VERSION,
        "parser_version": PARSER_VERSION,
        "provider": provider,
        "model": model,
        "temperature": TEMPERATURE,
        "stage1_max_tokens": STAGE1_MAX_TOKENS,
        "direct_max_tokens": DIRECT_MAX_TOKENS,
        "stage2_max_tokens": STAGE2_MAX_TOKENS,
        "stage1_trigger": STAGE1_TRIGGER,
        "direct_answer_trigger": DIRECT_ANSWER_TRIGGER,
        "stage2_answer_trigger": STAGE2_ANSWER_TRIGGER,
        "direct_system_prompt": DIRECT_SYSTEM_PROMPT,
        "stage2_system_prompt": STAGE2_SYSTEM_PROMPT,
    }
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    payload["config_hash"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return payload


def reusable_record(record: Dict[str, Any], expected_hash: str) -> bool:
    if record.get("config_hash") != expected_hash:
        return False
    if "record_error" in record:
        return False
    e1 = record.get("exp1_direct") or {}
    e2 = record.get("exp2_two_stage_cot") or {}
    e3 = record.get("exp3_single_stage_cot") or {}
    if not (e1 and e2 and e3):
        return False
    if e1.get("call_failed") or e1.get("truncated"):
        return False
    if e2.get("call_failed") or e2.get("stage1_truncated") or e2.get("stage2_truncated"):
        return False
    if e3.get("call_failed") or e3.get("truncated"):
        return False
    return True


def load_existing(path: str, config_hash: str, no_resume: bool):
    all_records: Dict[str, Dict[str, Any]] = {}
    reusable: Dict[str, Dict[str, Any]] = {}
    if no_resume or not os.path.exists(path):
        return all_records, reusable
    with open(path, "r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                print("[警告] 结果文件第 {} 行 JSON 损坏，已忽略。".format(line_no))
                continue
            if record.get("config_hash") != config_hash:
                continue
            key = str(record.get("sample_id"))
            all_records[key] = record
            if reusable_record(record, config_hash):
                reusable[key] = record
    return all_records, reusable


def atomic_write_jsonl(path: str, records: List[Dict[str, Any]]) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, temp_path = tempfile.mkstemp(prefix="results_", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    except Exception:
        try:
            os.remove(temp_path)
        except OSError:
            pass
        raise


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    samples = []
    with open(path, "r", encoding="utf-8-sig") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError("输入文件第 {} 行 JSON 无效：{}".format(line_no, error))
            if not isinstance(item, dict):
                raise ValueError("输入文件第 {} 行不是 JSON 对象".format(line_no))
            samples.append(item)
    if not samples:
        raise ValueError("输入文件为空：" + path)
    return samples


# =============================================================================
# 7. MAIN
# =============================================================================


def main() -> None:
    parser = argparse.ArgumentParser(
        description="GSM8K 三条件对比：直接回答 / 两阶段 Zero-shot-CoT / 单阶段 CoT"
    )
    parser.add_argument("--input", default="pilot_train_20.jsonl")
    parser.add_argument("--output", default="pilot_20_results_v3.jsonl")
    parser.add_argument("--provider", default=PROVIDER, choices=["siliconflow", "dashscope"])
    parser.add_argument("--shard", default="pilot")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    provider = PROVIDER_CONFIGS[args.provider]
    key_env = provider["key_env"]
    api_key = os.environ.get(key_env, "").strip()
    if not api_key:
        raise SystemExit("\n[错误] 请先在当前终端设置环境变量 {}。\n".format(key_env))
    if not os.path.isfile(args.input):
        raise SystemExit(
            "\n[错误] 找不到输入文件：{}\n请把 JSONL 数据文件放在脚本同一文件夹，或修改 BAT 中的文件名。\n".format(args.input)
        )

    base_url = provider["base_url"]
    model = provider["model"]
    config = build_config(model, args.provider)
    samples = load_jsonl(args.input)
    ids = [str(get_sample_id(item, index)) for index, item in enumerate(samples, start=1)]
    if len(ids) != len(set(ids)):
        raise SystemExit("[错误] 输入数据中 sample_id 不唯一，请先检查数据集。")

    old_records, reusable = load_existing(args.output, config["config_hash"], args.no_resume)
    if os.path.exists(args.output) and not args.no_resume and not old_records:
        print("[提示] 旧结果的配置版本不同，不会复用旧记录；将按 v3 配置运行。")
    if reusable:
        print("检测到同配置、完整且无截断的可复用记录：{} 道。".format(len(reusable)))

    print("\n========== 实验配置 ==========")
    print("Provider: {}".format(args.provider))
    print("Model: {}".format(model))
    print("Temperature: {}".format(TEMPERATURE))
    print("Stage 1 max tokens: {}".format(STAGE1_MAX_TOKENS))
    print("Direct max tokens: {}".format(DIRECT_MAX_TOKENS))
    print("Stage 2 max tokens: {}".format(STAGE2_MAX_TOKENS))
    print("Input: {} ({} samples)".format(args.input, len(samples)))
    print("Output: {}".format(args.output))
    print("Config hash: {}".format(config["config_hash"]))
    print("==============================\n")

    record_map: Dict[str, Dict[str, Any]] = dict(old_records)
    ordered: List[Dict[str, Any]] = []

    for index, item in enumerate(samples, start=1):
        sample_id = get_sample_id(item, index)
        key = str(sample_id)
        if key in reusable:
            record = reusable[key]
            print("[{}/{}] sample_id={}：复用完整结果。".format(index, len(samples), sample_id))
        else:
            print("[{}/{}] 正在运行 sample_id={} ...".format(index, len(samples), sample_id))
            try:
                record = run_three_conditions(
                    base_url=base_url,
                    api_key=api_key,
                    model=model,
                    item=item,
                    sample_id=sample_id,
                    shard=args.shard,
                    config=config,
                )
            except Exception as error:
                record = {
                    "sample_id": sample_id,
                    "shard": args.shard,
                    "question": str(item.get("question", item.get("input", ""))),
                    "record_error": "{}: {}".format(type(error).__name__, error),
                    "config": config,
                    "config_hash": config["config_hash"],
                }
                print("  [单题错误] {}".format(record["record_error"]))
            record_map[key] = record

            # Save progress after every sample; a crash won't lose earlier results.
            snapshot = []
            for sample_index, sample in enumerate(samples, start=1):
                sample_key = str(get_sample_id(sample, sample_index))
                if sample_key in record_map:
                    snapshot.append(record_map[sample_key])
            atomic_write_jsonl(args.output, snapshot)

            if "exp1_direct" in record:
                print(
                    "  gold={} | direct={} ({}) | two-stage={} ({}) | single={} ({}) | trunc(direct/stage1/stage2)={}/{}/{}".format(
                        record["gold_answer"],
                        record["exp1_direct"]["extracted_answer"], "对" if record["exp1_direct"]["is_correct"] else "错",
                        record["exp2_two_stage_cot"]["extracted_answer"], "对" if record["exp2_two_stage_cot"]["is_correct"] else "错",
                        record["exp3_single_stage_cot"]["extracted_answer"], "对" if record["exp3_single_stage_cot"]["is_correct"] else "错",
                        record["exp1_direct"]["truncated"],
                        record["exp2_two_stage_cot"]["stage1_truncated"],
                        record["exp2_two_stage_cot"]["stage2_truncated"],
                    )
                )
        ordered.append(record)

    atomic_write_jsonl(args.output, ordered)
    valid = [record for record in ordered if "exp1_direct" in record]
    invalid_count = len(ordered) - len(valid)
    if invalid_count:
        print("\n[警告] {} 道题存在单题处理错误，详见 JSONL 的 record_error。".format(invalid_count))
    if valid:
        summarize_and_export(valid, os.path.splitext(args.output)[0])
    print("\n运行结束。逐题记录：{}".format(args.output))


if __name__ == "__main__":
    main()
