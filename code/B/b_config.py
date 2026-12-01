"""
成员 B 统一冻结配置 (frozen config v2.0 / 2026-11-11 修正)
========================================
本文件是四组条件的唯一配置来源。试跑结束后即冻结，任何改动都会改变
config_fingerprint，结果文件会记录该指纹以便追溯。

方法来源：
  Kojima et al., "Large Language Models are Zero-Shot Reasoners" (2205.11916v4)
    §3.1 / Figure 2  两阶段 prompting
    Table 9 / Table 10 GSM8K 的答案触发句
    Appendix A.6 / Table 11 答案清洗
  作者官方实现 https://github.com/kojima-takeshi188/zero_shot_cot
    main.py:42-64 提示拼接, main.py:119-122 生成长度, main.py:141/177-179 触发句
    main.py:183-186 两个事先固定的 CoT 触发提示
    utils.py:288-315 数值清洗

移植说明见 README.md「安全清理」与「接口适配」两节。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models" / "Qwen2.5-7B-Instruct-bnb-4bit"
PILOT_FILE = ROOT / "pilot_train_20.jsonl"
TEST_FILE = ROOT / "B_test_50.jsonl"
RESULTS_DIR = ROOT / "results"
LOGS_DIR = ROOT / "logs"
REFERENCE_DIR = ROOT / "reference"

# ---------------- 提示模板（与论文 / 作者实现一致） ----------------
Q_PREFIX = "Q: "
Q_TO_A_SEP = "\nA:"
# Zero-shot 直接回答的答案触发句：论文 Table 9 左列 / 作者 main.py:177-178
DIRECT_ANSWER_TRIGGER = "The answer (arabic numerals) is"
# 两阶段第二阶段的答案触发句：论文 Table 10 左列 / 作者 main.py:141
COT_ANSWER_TRIGGER = "\nTherefore, the answer (arabic numerals) is"

# 扩展实验（方向一）：两个**事先固定**的触发提示，取自作者 main.py
# cot_trigger_no=1 与 =2；在跑正式数据之前写死，不依据结果挑选。
TRIGGERS = {
    "A": "Let's think step by step.",
    "B": "We should think about this step by step.",
}
MAIN_TRIGGER = "A"

# ---------------- 解码（论文 Appendix A.4：贪心 / temperature=0） ----------------
SEED = 42
DECODING = "greedy"                  # do_sample=False, num_beams=1
# v2 修正（2026-11-11）：作者 main.py:119 的 128 是 GPT-3 的设置。作者
# gsm8k 示例日志实测 GPT-3 推理中位数 67 词 / p90 95 词，128 tokens 够用；
# 而 Qwen2.5-7B-Instruct 输出带 LaTeX 的编号列表，v1 实测 50/50 题全部截断。
# 依据 D 组同批实验（冻结 512 时两阶段 88.0%，128 预算时 30.0%）改为 512。
# v1 与 v2 的预算及指纹见提交包的 configs/实验配置.md。
MAX_NEW_TOKENS_STAGE1 = 512
MAX_NEW_TOKENS_ANSWER = 32           # 作者 main.py:122
PROMPT_WRAPPER = "chat_prefix"       # 接口适配：Q 放 user，A 部分作 assistant 前缀续写
STAGE1_STOPS = ("Q:", "\nQ:", "<|im_end|>")
# 答案生成阶段：模型在答案触发句后给出数值即停，避免继续解释污染「末尾数值」抽取。
# 该规则在试跑前固定，三组答案生成阶段统一使用。
ANSWER_STOPS = ("\n", "Q:", "\nQ:", "<|im_end|>")
# 生成后的文本截断只按题目复述 / 特殊 token，不按单独换行（换行仅用于提前停止）
ANSWER_TRUNCATE_STOPS = ("Q:", "\nQ:", "<|im_end|>")
STOP_SEQUENCES = STAGE1_STOPS

# ---------------- 本地模型（方法迁移验证：8GB 显存上 4bit NF4） ----------------
# 任务书指定 Qwen2.5-7B-Instruct；本机 8GB 显存 / 16GB 内存无法承载 15GB 全精度
# 权重，故采用同一权重版本的官方 bitsandbytes NF4 预量化快照（unsloth 镜像，
# ModelScope 获取），无重新量化、无权重替换，config.json 自带量化配置。
MODEL_ID = "Qwen/Qwen2.5-7B-Instruct (bnb-4bit NF4 预量化快照)"
PREQUANTIZED = True
QUANTIZATION = {
    "load_in_4bit": True,
    "bnb_4bit_quant_type": "nf4",
    "bnb_4bit_use_double_quant": True,
    "bnb_4bit_compute_dtype": "bfloat16",
}
COMPUTE_DTYPE = "bfloat16"

# ---------------- 四组条件 ----------------
# direct         : ① 直接回答，1 次模型调用
# two_stage_A    : ② 两阶段 Zero-shot-CoT（主方法，trigger A），2 次模型调用
# single_stage_A : ③ 单阶段消融，与 ② 共享同一次第一阶段输出，0 次额外调用
# two_stage_B    : ④ 方向一触发提示 B 对比（本次在 20 题试跑集运行；正式 50 题分片
#                  以「方向二：按题目难度分桶」作为正式扩展实验，零额外模型调用）
# 说明：正式分片使用 CORE_CONDITIONS，试跑集使用全部 CONDITIONS。
CONDITIONS = ("direct", "two_stage_A", "single_stage_A", "two_stage_B")
CORE_CONDITIONS = ("direct", "two_stage_A", "single_stage_A")

# ---------------- 答案抽取（三组共用同一套、事先固定的规则） ----------------
# 规则 1：显式最终答案声明（取最后一个声明后的数值）
# 规则 2：无声明时取文本中最后一个数值（固定末尾数值规则，记为兜底）
# 规则 3：无任何数值 -> parse_failed，保留样本，绝不静默删除
ANSWER_RULES_VERSION = "v1.0"

_FINGERPRINT_KEYS = [
    "Q_PREFIX", "Q_TO_A_SEP", "DIRECT_ANSWER_TRIGGER", "COT_ANSWER_TRIGGER",
    "TRIGGERS", "MAIN_TRIGGER", "SEED", "DECODING", "MAX_NEW_TOKENS_STAGE1",
    "MAX_NEW_TOKENS_ANSWER", "PROMPT_WRAPPER", "STAGE1_STOPS", "ANSWER_STOPS",
    "ANSWER_TRUNCATE_STOPS",
    "MODEL_ID", "PREQUANTIZED", "QUANTIZATION", "COMPUTE_DTYPE", "ANSWER_RULES_VERSION",
]


def frozen_settings() -> dict:
    g = globals()
    return {k: g[k] for k in _FINGERPRINT_KEYS}


def config_fingerprint() -> str:
    payload = json.dumps(frozen_settings(), sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


if __name__ == "__main__":
    print(json.dumps(frozen_settings(), indent=2, ensure_ascii=False, default=str))
    print("fingerprint:", config_fingerprint())
