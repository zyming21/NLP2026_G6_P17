"""
成员 B 模型接口适配层 (interface adapter)
=========================================
作者原实现 utils.py:77-83 调用 OpenAI Completion 接口
    (engine=..., prompt=..., max_tokens=..., temperature=0, stop=None)
本模块把它适配成本地 HuggingFace 生成接口，保持**同样的调用语义**：

    decode(prompt, max_new_tokens, stage) -> GenerationResult
      prompt           : 与论文一致的纯文本 completion 提示（Q:/A: 结构）
      max_new_tokens   : 对应 max_tokens
      temperature      : 贪心解码，等价于 API 的 temperature=0
      stop             : 事先固定的 stop 序列；答案生成阶段遇到换行即停

差异（写进报告「与原文差异」表）：
  * 模型：text-davinci-002 (API, 175B) -> Qwen2.5-7B-Instruct (本地权重)
  * 精度：全精度 API 服务 -> 4bit NF4 量化（8GB 显存约束）
  * 调用：无网络、无 API key、无重试限流；纯本地 CUDA 推理
  * chat 模板：默认 chat_prefix（Q 放 user、A 部分作 assistant 前缀续写），
    提示文本本身一字不改；raw 为论文原始 completion 格式，chat 为整段 user 包装

安全：本模块不读取、不保存、不打印任何 API key；项目全流程不发起外部请求。
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass, asdict

from transformers import StoppingCriteria, StoppingCriteriaList

import b_config as C
from b_common import truncate_at_stop


class _StopOnText(StoppingCriteria):
    """按字符串 stop 序列提前结束生成（HF generate 无原生 stop 字符串参数）。"""

    def __init__(self, tokenizer, prompt_len: int, stops, min_new: int = 2,
                 require_digit: bool = False):
        self.tokenizer = tokenizer
        self.prompt_len = prompt_len
        self.stops = tuple(stops)
        self.min_new = min_new
        self.require_digit = require_digit

    def __call__(self, input_ids, scores, **kwargs):
        n = int(input_ids.shape[1]) - self.prompt_len
        if n < self.min_new:
            return False
        text = self.tokenizer.decode(input_ids[0][self.prompt_len:], skip_special_tokens=True)
        # 答案阶段：只有已经出现数字，才允许按换行停止。否则模型先输出
        # ":" 之类标点就换行结束，会把本可出现的答案数字一起丢掉。
        if self.require_digit and not any(ch.isdigit() for ch in text):
            return False
        return any(s in text for s in self.stops)


@dataclass
class GenerationResult:
    text: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    elapsed_ms: float = 0.0
    truncated: bool = False
    stop_hit: str | None = None
    error: str | None = None

    def as_dict(self) -> dict:
        return asdict(self)


class LocalQwenDecoder:
    """替换作者 Decoder / decoder_for_gpt3 的本地实现。"""

    def __init__(self, model_dir=None, prompt_wrapper: str = C.PROMPT_WRAPPER, verbose: bool = True):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.model_dir = str(model_dir or C.MODEL_DIR)
        self.prompt_wrapper = prompt_wrapper
        self.torch = torch

        if verbose:
            print(f"[model] loading {self.model_dir} (4bit NF4, cuda={torch.cuda.is_available()})", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir, trust_remote_code=True)

        load_kwargs = dict(
            device_map={"": 0} if torch.cuda.is_available() else {"": "cpu"},
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
        quant = dict(C.QUANTIZATION)
        quant["bnb_4bit_compute_dtype"] = getattr(torch, C.COMPUTE_DTYPE)
        load_kwargs["dtype"] = getattr(torch, C.COMPUTE_DTYPE)
        if C.PREQUANTIZED:
            # 权重已是 NF4 4bit。显式给 BitsAndBytesConfig 可绕过 config.json 中
            # 旧格式量化字段的解析差异；bnb quantizer 会识别已量化参数并直接装载，
            # 不做二次量化，也不会把 15GB 全精度张量展开到 CPU 内存。
            load_kwargs["quantization_config"] = BitsAndBytesConfig(**quant)
        else:
            load_kwargs["quantization_config"] = BitsAndBytesConfig(**quant)
        try:
            self.model = AutoModelForCausalLM.from_pretrained(self.model_dir, **load_kwargs)
        except Exception as e:
            # 兼容兜底：让 transformers 直接使用 config.json 自带的量化配置
            print(f"[model] 显式量化配置加载失败，改用 config.json 自带配置: {e}", flush=True)
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            load_kwargs.pop("quantization_config", None)
            self.model = AutoModelForCausalLM.from_pretrained(self.model_dir, **load_kwargs)
        self.model.eval()
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        if verbose:
            print(f"[model] ready on {self.device}", flush=True)

    def _wrap(self, prompt: str) -> str:
        """接口适配：把论文的 completion 风格 'Q: ...\\nA: ...' 映射到
        Qwen2.5-Instruct 的 chat 模板，同时**保留续写语义**。

        raw         : 完全不改论文文本（base/completion 模型适用）
        chat        : 整段提示作为 user 消息（instruct 模型会「回答」而非续写）
        chat_prefix : user 放 Q 部分；A 部分（含触发句，第二阶段还含完整推理 z）
                      作为 assistant 已生成内容的前缀，模型在其后继续生成。
                      这是与论文 Figure 2 的 [X0][Z][A] 自增强续写最接近的适配。
        """
        if self.prompt_wrapper == "raw":
            return prompt
        if self.prompt_wrapper == "chat":
            return self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        if self.prompt_wrapper == "chat_prefix":
            if "\nA:" in prompt:
                q_part, a_part = prompt.split("\nA:", 1)
                assistant_prefix = "A:" + a_part
            else:
                q_part, assistant_prefix = prompt, "A:"
            prefix = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": q_part}],
                tokenize=False,
                add_generation_prompt=True,
            )
            return prefix + assistant_prefix
        raise ValueError(f"unknown prompt_wrapper={self.prompt_wrapper}")

    def decode(self, prompt: str, max_new_tokens: int, stage: str = "") -> GenerationResult:
        """等价于作者 Decoder.decode(args, input, max_length, i, k)。"""
        res = GenerationResult()
        t0 = time.perf_counter()
        try:
            full_prompt = self._wrap(prompt)
            enc = self.tokenizer(full_prompt, return_tensors="pt").to(self.device)
            res.input_tokens = int(enc["input_ids"].shape[1])
            is_answer_stage = stage in ("direct", "stage2_A", "stage2_B")
            stops = C.ANSWER_STOPS if is_answer_stage else C.STAGE1_STOPS
            # 生成后截断不再使用单独的换行，避免把 stop 前后可能出现的数字截掉
            truncate_stops = C.ANSWER_TRUNCATE_STOPS if is_answer_stage else C.STAGE1_STOPS
            criteria = StoppingCriteriaList([
                _StopOnText(self.tokenizer, res.input_tokens, stops,
                            min_new=2 if is_answer_stage else 4,
                            require_digit=is_answer_stage)
            ])
            with self.torch.inference_mode():
                out = self.model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    num_beams=1,
                    pad_token_id=self.tokenizer.eos_token_id,
                    use_cache=True,
                    stopping_criteria=criteria,
                )
            gen_ids = out[0][enc["input_ids"].shape[1]:]
            res.output_tokens = int(gen_ids.shape[0])
            text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
            text, stop_hit = truncate_at_stop(text, truncate_stops)
            res.text, res.stop_hit = text, stop_hit
            # 命中 stop 序列说明模型已自然收敛，不算生成被预算截断
            res.truncated = res.output_tokens >= max_new_tokens and stop_hit is None
        except Exception as e:  # 调用失败必须保留，不静默删除样本
            res.error = f"{type(e).__name__}: {e}"
            print(f"[model][ERROR] stage={stage} {res.error}", file=sys.stderr, flush=True)
        res.elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return res
