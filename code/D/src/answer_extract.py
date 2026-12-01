# -*- coding: utf-8 -*-
"""答案提取与数值规范化（四个条件共用同一套规则，规则改动后三组必须统一重评）。

优先级：
  1. "#### 18"                （GSM8K 原生写法）
  2. "The answer is 18"       （论文第二阶段提示诱导的写法，含 final answer）
  3. "答案是 18" / "结果为 18" （中文输出）
  4. 兜底：取全文最后一个数值，标记 used_fallback=True
取不到任何数值 -> parse_fail=True
"""
import re

NUM = r"-?\d[\d,]*(?:\.\d+)?"
FRAC = r"-?\d+\s*/\s*\d+"

# 规则版本：改规则必须同时改这里，并在交付说明里写明用哪一版重评
#   v1.0  2026-11-08  初版：#### / answer is / 答案是 / bare_number / last_number 五级 + 兜底
#   v1.1  2026-11-10  增加 \frac{a}{b} 折算（避免只取到分母）、增加 suspicious 标记
RULES_VERSION = "v1.1"

LATEX_FRAC = re.compile(r"\\(?:d|t)?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}")


def _latex_frac_to_number(m):
    """把 \\frac{48}{2} 换成 24，避免末尾数值提取只取到分母。"""
    a = m.group(1).strip().replace(",", "")
    b = m.group(2).strip().replace(",", "")
    try:
        bf = float(b)
        if bf == 0:
            return m.group(0)
        val = float(a) / bf
        if abs(val - round(val)) < 1e-9:
            return str(int(round(val)))
        return ("%.6f" % val).rstrip("0").rstrip(".")
    except ValueError:
        return m.group(0)


def preprocess(text):
    return LATEX_FRAC.sub(_latex_frac_to_number, text)

PATTERNS = [
    ("hash", re.compile(r"####\s*(" + NUM + ")")),
    ("answer_is", re.compile(
        r"(?i)(?:final\s+)?answer\s*(?:is|:|=)\s*\\?\$?\s*(" + NUM + r"|" + FRAC + ")")),
    ("the_answer_is", re.compile(
        r"(?i)the\s+answer\s+is\s*(?:\\?\$)?\s*(" + NUM + r"|" + FRAC + ")")),
    ("zh", re.compile(
        r"(?:最终)?(?:答案|结果)(?:是|为|：|:)\s*(" + NUM + r"|" + FRAC + ")")),
]

TAIL_NUM = re.compile(NUM)
PERCENT = re.compile(r"(" + NUM + r")\s*%")


def normalize(token):
    """把抽到的字符串变成可比较的浮点数。"""
    t = token.replace(",", "").replace("$", "").replace(" ", "").strip()
    if "/" in t:
        a, b = t.split("/")
        try:
            b_f = float(b)
            return float(a) / b_f if b_f else None
        except ValueError:
            return None
    try:
        return float(t)
    except ValueError:
        return None


def extract(text):
    """返回 dict：value(float|None), raw(str|None), method(str), used_fallback(bool),
    parse_fail(bool), suspicious(bool)"""
    if not text or not text.strip():
        return {"value": None, "raw": None, "method": "empty",
                "used_fallback": False, "parse_fail": True, "suspicious": False}

    body = preprocess(text.strip())

    body = preprocess(text.strip())
    tail_txt = body[-40:]

    def suspicious_of(hit_end):
        """末尾数值的上下文可疑：紧跟等号/运算符/单位悬空，说明推理没写完。"""
        tail = body[hit_end:].strip()
        return bool(re.match(r"^(=|\+|-|\*|/|\\times|\\cdot|\\div)\s*$", tail)) or \
            tail.endswith(("=", "+", "-", "*", "/"))

    # 整段输出就是一个数值（直接回答常见），不算"兜底"，单独记一手
    bare = re.fullmatch(r"\s*\\?\$?\s*(" + NUM + r"|" + FRAC + r")\s*[\.。]?\s*", body)
    if bare:
        val = normalize(bare.group(1))
        if val is not None:
            return {"value": val, "raw": bare.group(1), "method": "bare_number",
                    "used_fallback": False, "parse_fail": False,
                    "suspicious": False}

    for name, pat in PATTERNS:
        hits = list(pat.finditer(body))
        if hits:
            tok = hits[-1].group(1)   # 模型常重复声明，取最后一次
            val = normalize(tok)
            if val is not None:
                return {"value": val, "raw": tok, "method": name,
                        "used_fallback": False, "parse_fail": False,
                        "suspicious": suspicious_of(hits[-1].end())}

    hits = list(TAIL_NUM.finditer(body))
    if hits:
        tok = hits[-1].group(0)
        val = normalize(tok)
        if val is not None:
            pct = PERCENT.search(body[max(0, hits[-1].start() - 2):
                                       hits[-1].end() + 2])
            return {"value": val, "raw": tok, "method": "last_number",
                    "used_fallback": True, "parse_fail": False,
                    "percent_context": bool(pct),
                    "suspicious": suspicious_of(hits[-1].end())}

    return {"value": None, "raw": None, "method": "no_number",
            "used_fallback": False, "parse_fail": True, "suspicious": True}


def is_correct(pred_value, gold_value, tol=1e-4):
    if pred_value is None or gold_value is None:
        return False
    return abs(pred_value - gold_value) <= tol


def gold_from_answer_field(answer_field):
    tail = answer_field.split("####")[-1].strip()
    return normalize(tail)