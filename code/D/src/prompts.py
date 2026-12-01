# -*- coding: utf-8 -*-
"""三组实验的提示模板。

严格对应论文（Kojima et al., 2022）§3.1 / Figure 2 的三段文本：
  ① 直接回答      "Q: {q}\\nA: The answer is"
  ② 两阶段 CoT    第一阶段 "Q: {q}\\nA: Let's think step by step."
                  第二阶段 "Q: {q}\\nA: {第一阶段输出}\\nThe answer is"
  ③ 单阶段 CoT    第一阶段输出原样保留，不做第二次调用

两个提示变体（三段文本一字不改，差别只在"要不要约束最终答案的书写形式"）：
  literal —— 完全不约束，最接近原论文的 completion 接口
  adapted —— 在**产出最终答案的两处**（① 和 ②的第二阶段）各加一条 system：
             "If the answer is a number, output only that number, with no explanation."
             阶段一不加任何 system，否则模型会把推理过程也压成一个数字，
             三组条件就退化成同一个东西。

为什么要 adapted：原论文用 text-davinci-002 的 completion 接口，"A: The answer is"
之后模型只会续一个数值；Qwen2.5-Instruct 走 chat 模板，收到同样的文本会先自己
长篇重解一遍，32 token 内被截断、取不到答案。这是**接口形式差异**，不处理会把
"直接回答"基线人为压低，后面所有比较都失去意义。trial 里两个变体都跑，用数据说话。
"""

DIRECT = "Q: {question}\nA: The answer is"
STAGE1 = "Q: {question}\nA: Let's think step by step."
STAGE2 = "Q: {question}\nA: {rationale}\nThe answer is"

ANSWER_FORMAT_SYSTEM = ("If the answer is a number, output only that number, "
                        "with no explanation.")


def _msgs(variant, user_content, constrain_answer):
    msgs = []
    if variant == "adapted" and constrain_answer:
        msgs.append({"role": "system", "content": ANSWER_FORMAT_SYSTEM})
    msgs.append({"role": "user", "content": user_content})
    return msgs


def direct_messages(question, variant="adapted"):
    return _msgs(variant, DIRECT.format(question=question), True)


def stage1_messages(question, variant="adapted"):
    # 阶段一只负责生成推理过程，任何变体都不加答案格式约束
    return _msgs("literal", STAGE1.format(question=question), False)


def stage2_messages(question, rationale, variant="adapted"):
    return _msgs(variant, STAGE2.format(question=question,
                                        rationale=rationale.strip()), True)


CONDITIONS = {
    "direct": "① 直接回答（基线）",
    "two_stage": "② 两阶段 Zero-shot-CoT（完整方法）",
    "single_stage": "③ 单阶段 CoT（组件消融：去掉第二次调用）",
}