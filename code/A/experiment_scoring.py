"""Frozen numerical-answer extraction and descriptive experiment statistics.

Only standard-library modules are used. Answer extraction follows the agreed
order: last explicit declaration, bare number, then last numeric token. Model
outputs themselves must be retained separately; ``pred_raw`` is the extracted
numeric token after normalizing currency symbols and Unicode minus signs.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

SCORING_VERSION = "declared-bare-last-v1"
ABS_TOLERANCE = 1e-4

# Commas are recognized only in proper thousands groups. In particular, the
# sequence "1, 2" is two numbers, not the number 12.
_NUMBER = r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_LATEX_FRACTION = (
    r"\\(?:frac|dfrac|tfrac)\s*\{\s*(?P<numerator>" + _NUMBER
    + r")\s*\}\s*\{\s*(?P<denominator>" + _NUMBER + r")\s*\}"
)
_TOKEN = r"(?:\\(?:frac|dfrac|tfrac)\s*\{\s*" + _NUMBER + r"\s*\}\s*\{\s*" + _NUMBER + r"\s*\}|" + _NUMBER + r"\s*/\s*" + _NUMBER + r"|" + _NUMBER + r")"
_TOKEN_RE = re.compile(_TOKEN)
_LATEX_RE = re.compile(_LATEX_FRACTION)
_MARKER = r"(?P<marker>####|\bthe\s+answer\s+is\b|答案\s*是)"
# Accommodate ordinary formatting around a declaration, e.g. **72**, $72,
# \(72\), and \boxed{72}; no expression evaluation is performed.
_DECORATION = r"(?:\s|[:：=*$`_{}\[\]()]|\\boxed\s*\{|\\[\[\]()])*"
_DECLARATION_RE = re.compile(_MARKER + _DECORATION + r"(?P<value>" + _TOKEN + r")", re.IGNORECASE)
_CURRENCY = str.maketrans("", "", "$€£¥￥₹")
_MINUS = str.maketrans({"−": "-", "﹣": "-", "－": "-"})


def _prepare_text(text: str) -> str:
    return text.replace("\\$", "$").translate(_MINUS).translate(_CURRENCY)


def _parse_token(raw: str) -> float | None:
    """Parse a scalar or a numerical fraction, without eval or code execution."""
    token = raw.strip().replace(",", "")
    try:
        latex = _LATEX_RE.fullmatch(token)
        if latex:
            numerator = float(latex["numerator"])
            denominator = float(latex["denominator"])
            value = numerator / denominator
        elif "/" in token:
            numerator, denominator = token.split("/", 1)
            value = float(numerator.strip()) / float(denominator.strip())
        else:
            value = float(token)
    except (ValueError, OverflowError, ZeroDivisionError):
        return None
    return value if math.isfinite(value) else None


def _result(raw: str | None, method: str, *, fallback: bool = False,
            suspicious: bool = False) -> dict[str, Any]:
    value = _parse_token(raw) if raw is not None else None
    return {
        "pred_raw": raw,
        "pred_value": value,
        "extract_method": method,
        "used_fallback": fallback,
        "parse_fail": value is None,
        "suspicious": suspicious or (raw is not None and value is None),
    }


def extract_answer(text: str | None) -> dict[str, Any]:
    """Extract a prediction using the shared, deterministic numerical rules.

    ``extract_method`` is one of explicit_hash, explicit_answer,
    explicit_chinese, bare_number, last_number, or none. Multiple conflicting
    declarations and last-number choices in multi-number text are marked
    suspicious for later case review, without changing the frozen prediction.
    """
    prepared = _prepare_text("" if text is None else str(text))
    declarations = list(_DECLARATION_RE.finditer(prepared))
    if declarations:
        chosen = declarations[-1]
        marker = chosen["marker"].lower()
        method = ("explicit_hash" if marker == "####" else
                  "explicit_chinese" if marker.startswith("答案") else
                  "explicit_answer")
        previous_values = {_parse_token(match["value"]) for match in declarations}
        return _result(chosen["value"], method,
                       suspicious=len(previous_values) > 1 or "%" in prepared)

    # Remove paired math delimiters only for the bare-number check, so a pure
    # LaTeX-rendered scalar is treated the same way as a plain numeric response.
    bare = prepared.strip()
    if (bare.startswith(r"\(") and bare.endswith(r"\)")) or (
        bare.startswith(r"\[") and bare.endswith(r"\]")
    ):
        bare = bare[2:-2].strip()
    if _TOKEN_RE.fullmatch(bare):
        return _result(bare, "bare_number")

    tokens = list(_TOKEN_RE.finditer(prepared))
    if tokens:
        return _result(tokens[-1].group(), "last_number", fallback=True,
                       suspicious=len(tokens) > 1 or "%" in prepared)
    return _result(None, "none")


def gold_answer(reference: str | int | float) -> float:
    """Read a GSM8K reference answer (or an already isolated numeric answer)."""
    extracted = extract_answer(str(reference))
    if extracted["parse_fail"]:
        raise ValueError("Reference answer does not contain a finite numerical answer")
    return extracted["pred_value"]


def score_output(text: str | None, reference: str | int | float) -> dict[str, Any]:
    """Extract and compare with absolute tolerance 1e-4, with no relative tolerance."""
    extracted = extract_answer(text)
    expected = gold_answer(reference)
    extracted.update({
        "gold_value": expected,
        "correct": not extracted["parse_fail"] and math.isclose(
            extracted["pred_value"], expected, rel_tol=0.0, abs_tol=ABS_TOLERANCE
        ),
    })
    return extracted


def wilson_interval(correct: int, total: int) -> list[float] | None:
    """Wilson score 95% interval, in proportions rather than percentages."""
    if total <= 0:
        return None
    if not 0 <= correct <= total:
        raise ValueError("Correct count must be between zero and total")
    z = 1.959963984540054
    proportion = correct / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    half = z * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total)) / denominator
    return [max(0.0, center - half), min(1.0, center + half)]


def _finite_numbers(rows: list[Mapping[str, Any]], key: str) -> list[float]:
    values = []
    for row in rows:
        value = row.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            values.append(float(value))
    return values


def summarize_records(records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize rows without dropping failures or inferring generation costs.

    Each input row is one sample/condition. ``completion_tokens`` and
    ``latency_s`` are used exactly as recorded; the caller must supply complete
    two-stage costs when that is its chosen accounting convention. Missing costs
    remain unknown, and the number of observed cost rows is reported explicitly.
    """
    rows = list(records)
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("condition", "unknown"))].append(row)
    conditions = {}
    for condition in ("direct", "two_stage", "single_stage", *sorted(set(grouped) - {"direct", "two_stage", "single_stage"})):
        selected = grouped.get(condition, [])
        count = len(selected)
        correct = sum(bool(row.get("correct", False)) for row in selected)
        tokens = _finite_numbers(selected, "completion_tokens")
        latency = _finite_numbers(selected, "latency_s")
        conditions[condition] = {
            "n": count,
            "correct": correct,
            "accuracy": correct / count if count else None,
            "accuracy_95_ci": wilson_interval(correct, count),
            "parse_fail": sum(bool(row.get("parse_fail", False)) for row in selected),
            "truncated": sum(bool(row.get("truncated", False)) for row in selected),
            "fallback": sum(bool(row.get("used_fallback", False)) for row in selected),
            "suspicious": sum(bool(row.get("suspicious", False)) for row in selected),
            "call_failed": sum(bool(row.get("call_failed", False)) for row in selected),
            "completion_tokens_total": sum(tokens) if tokens else None,
            "completion_tokens_observed_rows": len(tokens),
            "mean_completion_tokens": sum(tokens) / len(tokens) if tokens else None,
            "latency_s_total": sum(latency) if latency else None,
            "latency_observed_rows": len(latency),
            "mean_latency_s": sum(latency) / len(latency) if latency else None,
        }
    return {"scoring_version": SCORING_VERSION, "total_records": len(rows), "conditions": conditions}
