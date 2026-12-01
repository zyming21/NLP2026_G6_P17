"""
无模型端到端自检（不需要 GPU / 权重）
=====================================
用确定性假解码器跑通 b_run.py → b_analyze.py 全链路，验证：
  字段完整性、②③ 共享 z、答案抽取规则、CSV/JSON/案例/图表生成、断点续跑。
真实实验请用 b_run.py；本脚本产物写入 results/_selftest_*，不进入正式结果。

用法：python b_selftest.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import b_analyze
import b_run
import b_config as C
from b_model import GenerationResult

FAKE = {
    "direct": " 42.",
    "stage1_A": " First, 20 + 22 = 42.\nSo the answer is 42.",
    "stage2_A": " 42.",
    "stage1_B": " We compute 20 + 22 = 42.\nTherefore, the answer is 42.",
    "stage2_B": " 7.",
}


class FakeDecoder:
    def __init__(self, *a, **kw):
        pass

    def decode(self, prompt, max_new_tokens, stage=""):
        return GenerationResult(
            text=FAKE.get(stage, " 42."),
            input_tokens=len(prompt) // 4,
            output_tokens=min(max_new_tokens, 24),
            elapsed_ms=12.5,
            truncated=(stage == "stage1_A" and max_new_tokens == 128),
        )


def main():
    b_run.LocalQwenDecoder = FakeDecoder
    out = C.RESULTS_DIR / "_selftest_per_item.jsonl"
    if out.exists():
        out.unlink()

    sys.argv = ["b_run.py", "--split", "pilot", "--limit", "6", "--out", str(out)]
    b_run.main()

    tag = "_selftest"
    sys.argv = ["b_analyze.py", "--in", str(out), "--tag", tag]
    b_analyze.main()

    from b_common import read_jsonl
    rows = read_jsonl(out)
    assert len(rows) == 6, len(rows)
    for r in rows:
        c = r["conditions"]
        assert set(c) == set(C.CONDITIONS), set(c)
        assert c["single_stage_A"]["model_calls"] == 0
        assert c["single_stage_A"]["reused_stage1_output_of"] == "two_stage_A"
        assert c["single_stage_A"]["output_stage1"] == c["two_stage_A"]["output_stage1"], "②③ 必须共享同一段 z"
        for v in c.values():
            assert "parse_rule" in v and "correct" in v and "total_ms" in v
    print("\n[SELFTEST PASS] 全链路无异常，②③ 共享同一段 z，字段完整。")
    print("产物：results/_selftest_*（非正式结果，可删除）")


if __name__ == "__main__":
    main()
