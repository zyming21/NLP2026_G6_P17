# -*- coding: utf-8 -*-
"""极简 OpenAI 兼容客户端（只用标准库）。

默认连本机的 llama-server：http://127.0.0.1:8080/v1
若队友改用云端 API，只改 config.json 的 server 段即可，runner 代码不用动。
另带一个 mock 后端，用于在不加载模型的情况下验证整条流水线。
"""
import hashlib
import json
import random
import time
import urllib.error
import urllib.request


class ChatClient:
    def __init__(self, base_url, api_key, model, timeout=300, max_retries=3,
                 mock=False, seed=42, verbose=False):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.mock = mock
        self.seed = seed
        self.verbose = verbose
        self.mock_gold = None   # runner 在 mock 模式下为每题注入 gold，便于验证判分链路

    # ---------- 真实后端 ----------
    def _post(self, payload):
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def chat(self, messages, max_tokens, temperature=0.0):
        if self.mock:
            return self._mock(messages, max_tokens)
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": 1.0,
            "seed": self.seed,
            "n": 1,
            "stream": False,
        }
        last_err = None
        for attempt in range(self.max_retries):
            t0 = time.time()
            try:
                resp = self._post(payload)
                dt = time.time() - t0
                choice = resp["choices"][0]
                usage = resp.get("usage", {}) or {}
                return {
                    "output": choice.get("message", {}).get("content", "") or "",
                    "finish_reason": choice.get("finish_reason"),
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "latency_s": round(dt, 3),
                    "error": None,
                }
            except urllib.error.HTTPError as e:
                last_err = "HTTP %s: %s" % (e.code, e.read()[:300])
            except Exception as e:                        # noqa: BLE001
                last_err = repr(e)[:300]
            if self.verbose:
                print("    retry %d: %s" % (attempt + 1, last_err), flush=True)
            time.sleep(1.5 * (attempt + 1))
        return {"output": "", "finish_reason": "error", "prompt_tokens": None,
                "completion_tokens": None, "latency_s": None, "error": last_err}

    # ---------- mock 后端（只验证流水线，不产生可报告的结果）----------
    def _mock(self, messages, max_tokens):
        content = messages[-1]["content"]
        h = int(hashlib.md5(content.encode("utf-8")).hexdigest()[:8], 16)
        rng = random.Random(h)
        q = content.split("A:")[0]
        gold = self.mock_gold if self.mock_gold is not None else rng.randint(3, 400)
        gold = int(gold) if float(gold).is_integer() else gold
        wrong = gold + rng.choice([-3, -2, -1, 1, 2, 7])
        is_stage1 = "step by step" in content
        is_stage2 = "The answer is" in content and "step by step" in content

        if is_stage1:
            steps = ("She starts with %d items. She gives away %d. "
                     "Then %d * 2 = %d. So the total is %d."
                     % (gold + 5, 5, gold // 2, (gold // 2) * 2, gold))
            rng2 = random.Random(h)
            if rng2.random() < 0.2:      # 模拟截断：推理没写完就被截断
                steps = steps[: int(len(steps) * 0.6)]
            text = steps
        elif is_stage2:
            text = "The answer is %d." % (gold if rng.random() < 0.7 else wrong)
        else:
            text = str(gold if rng.random() < 0.5 else wrong)
            if rng.random() < 0.1:
                text = ""
        toks = max(1, len(text.split()))
        return {"output": text[: max_tokens * 4],
                "finish_reason": "length" if toks > max_tokens else "stop",
                "prompt_tokens": len(q.split()),
                "completion_tokens": min(toks, max_tokens),
                "latency_s": round(0.3 + toks * 0.01, 3),
                "error": None}


def check_server(base_url, timeout=5):
    try:
        with urllib.request.urlopen(base_url.rstrip("/") + "/models",
                                    timeout=timeout) as r:
            return True, json.loads(r.read().decode("utf-8"))
    except Exception as e:                                # noqa: BLE001
        return False, repr(e)[:200]
