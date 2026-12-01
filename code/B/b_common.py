"""
成员 B 公共模块：数据读取、提示构造、答案抽取 / 数值规范化 / 判分。

答案抽取流程（三组共用同一套预先固定的规则，ANSWER_RULES_VERSION = v1.0）
---------------------------------------------------------------------
 输入：模型输出文本 text（不含 prompt）
 步骤 1 显式声明：正则匹配 "final answer / the answer ... is / answer: / ####"
                  后面紧跟的数值；若有多个声明，取**最后一个**（最终结论）。
                  -> rule = "declared", fallback_used = False
 步骤 2 兜底规则：无声明时取文本中**最后一个**数值（固定末尾数值规则）。
                  -> rule = "fallback_last_number", fallback_used = True
 步骤 3 解析失败：文本中无任何数值。
                  -> status = "parse_failed", pred = None, 样本保留
 数值规范化：去千分位逗号 / 货币符号 / 百分号，转 Decimal，去掉无意义的 .0，
             参考答案与预测使用完全相同的规范化函数后比较。
"""
from __future__ import annotations

import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Iterable

import b_config as C

GOLD_RE = re.compile(r"####\s*(.+)")
# 显式的最终答案声明；[^0-9\n]{0,60}? 允许 "(arabic numerals)" 之类的插入语
DECL_RE = re.compile(
    r"(?:final\s+answer|the\s+answer|answer|####)\b[^0-9\n]{0,60}?"
    r"(?:is|=|:)?\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)",
    re.IGNORECASE,
)
NUMBER_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
CALC_RE = re.compile(r"<<[^>]*>>")


# ---------------------------------------------------------------- 数据
def load_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            row["_line_no"] = ln
            rows.append(row)
    return rows


def gold_from_answer(answer: str) -> str:
    """GSM8K 参考答案取 '#### ' 之后的部分（作者 utils.py:118）。"""
    m = GOLD_RE.search(answer)
    if not m:
        raise ValueError("参考答案缺少 #### 标记")
    return m.group(1).strip()


def difficulty_bucket(answer: str) -> str:
    """附加分析用：以参考解答中 <<...>> 计算器标注的个数作为推理步数代理。"""
    n = len(CALC_RE.findall(answer))
    if n <= 2:
        return "easy(<=2步)"
    if n == 3:
        return "medium(3步)"
    return "hard(>=4步)"


# ---------------------------------------------------------------- 提示
def base_x(question: str) -> str:
    """作者 main.py:42  x = 'Q: ' + question + '\\n' + 'A:'"""
    return C.Q_PREFIX + question.strip() + C.Q_TO_A_SEP


def direct_prompt(question: str) -> str:
    """① 直接回答：题目 + 最终答案提示，一次调用（作者 main.py:45-46）。"""
    return base_x(question) + " " + C.DIRECT_ANSWER_TRIGGER


def stage1_prompt(question: str, trigger_key: str = C.MAIN_TRIGGER) -> str:
    """② 第一阶段：题目 + 逐步推理提示（作者 main.py:47-48）。"""
    return base_x(question) + " " + C.TRIGGERS[trigger_key]


def stage2_prompt(question: str, reasoning: str, trigger_key: str = C.MAIN_TRIGGER) -> str:
    """② 第二阶段：[X0] [Z] [A]，必须包含原题、第一阶段提示、完整生成内容、
    最终答案提示（作者 main.py:62 / 论文 §3.1、Figure 2）。"""
    x0 = stage1_prompt(question, trigger_key)
    return x0 + reasoning + " " + C.COT_ANSWER_TRIGGER


# ---------------------------------------------------------------- 抽取 / 评分
def normalize_number(raw: str) -> Decimal | None:
    if raw is None:
        return None
    s = str(raw).strip().replace(",", "").replace("$", "").replace("%", "")
    s = s.strip().rstrip(".")
    try:
        d = Decimal(s)
    except (InvalidOperation, ValueError):
        return None
    if d == d.to_integral_value():
        d = d.quantize(Decimal(1))
    return d.normalize()


def extract_prediction(text: str | None) -> dict:
    """统一答案抽取；三组条件调用同一函数，规则不随条件变化。"""
    out = {
        "pred_raw": None,
        "pred_normalized": None,
        "parse_rule": None,
        "fallback_used": False,
        "parse_status": "ok",
    }
    if not text:
        out["parse_status"] = "parse_failed_empty_output"
        return out

    decls = DECL_RE.findall(text)
    nums = NUMBER_RE.findall(text)
    if decls:
        raw = decls[-1]
        out.update(pred_raw=raw, parse_rule="declared", fallback_used=False)
    elif nums:
        raw = nums[-1]
        out.update(pred_raw=raw, parse_rule="fallback_last_number", fallback_used=True)
    else:
        out["parse_status"] = "parse_failed_no_number"
        return out

    d = normalize_number(raw)
    if d is None:
        out["parse_status"] = "parse_failed_unnormalizable"
        out["pred_normalized"] = None
        return out
    out["pred_normalized"] = format(d, "f")
    return out


def score(gold: str, pred_normalized: str | None) -> bool:
    if pred_normalized is None:
        return False
    g, p = normalize_number(gold), normalize_number(pred_normalized)
    return g is not None and p is not None and g == p


def truncate_at_stop(text: str, stops: Iterable[str] = C.STOP_SEQUENCES) -> tuple[str, str | None]:
    """模型输出按 stop 序列截断，返回 (截断后文本, 命中的 stop)。"""
    hit, cut = None, len(text)
    for s in stops:
        i = text.find(s)
        if i != -1 and i < cut:
            cut, hit = i, s
    return text[:cut], hit


# ---------------------------------------------------------------- IO
def append_jsonl(path: str | Path, row: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(l) for l in open(path, "r", encoding="utf-8") if l.strip()]


def write_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_text(path: str | Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
