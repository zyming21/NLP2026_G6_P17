"""
成员 B 模型下载器（模型文件统一落在 D:/load/nlp-work/models/ 内）
=================================================================
来源：ModelScope `unsloth/Qwen2.5-7B-Instruct-bnb-4bit`
（Qwen2.5-7B-Instruct 的 bitsandbytes NF4 预量化权重，与任务书指定的
  Qwen2.5-7B-Instruct 为同一权重版本，仅存储精度不同；
  本机 8GB 显存 + 16GB 内存无法承载全精度权重，故采用 4bit 迁移验证。）

支持断点续传、大小校验、失败重试；不读取任何凭据，仅访问公开模型仓库。
用法：python b_download.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from urllib.parse import quote

import requests

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "models" / "Qwen2.5-7B-Instruct-bnb-4bit"
REPO = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"
API = "https://www.modelscope.cn/api/v1/models/{repo}/repo?Revision=master&FilePath={path}"

FILES = {
    "config.json": None,
    "generation_config.json": None,
    "added_tokens.json": None,
    "special_tokens_map.json": None,
    "tokenizer_config.json": None,
    "tokenizer.json": None,
    "vocab.json": None,
    "merges.txt": None,
    "model.safetensors": 5547250000,  # 实际大小由响应头校正
}


def url_of(path: str) -> str:
    return API.format(repo=REPO, path=quote(path, safe="/"))


def download(path: str, expected: int | None, retries: int = 5) -> None:
    dest = DEST / path
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = url_of(path)
    for attempt in range(1, retries + 1):
        have = dest.stat().st_size if dest.exists() else 0
        # 先用 HEAD/Range 探测服务端文件总长
        try:
            h = requests.get(url, headers={"Range": "bytes=0-0"}, stream=True, timeout=30)
            cr = h.headers.get("Content-Range", "")
            total = int(cr.split("/")[-1]) if "/" in cr else int(h.headers.get("Content-Length", 0)) + have
            h.close()
        except Exception as e:
            print(f"[warn] probe {path}: {e}", flush=True)
            total = expected or 0
        if total and have >= total:
            print(f"[skip] {path} 已完整 {have/1e6:.1f}MB", flush=True)
            return
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            t0 = time.time()
            with requests.get(url, headers=headers, stream=True, timeout=(30, 120)) as r:
                r.raise_for_status()
                mode = "ab" if have and r.status_code == 206 else "wb"
                if mode == "wb":
                    have = 0
                n, last = 0, t0
                with open(dest, mode) as f:
                    for chunk in r.iter_content(chunk_size=1024 * 512):
                        if not chunk:
                            continue
                        f.write(chunk)
                        n += len(chunk)
                        if time.time() - last > 20:
                            done = have + n
                            pct = f"{done/total*100:.1f}%" if total else "?"
                            spd = n / (time.time() - t0) / 1e6
                            print(f"  {path}: {done/1e9:.2f}GB / {total/1e9:.2f}GB ({pct}) {spd:.2f}MB/s", flush=True)
                            last = time.time()
                got = dest.stat().st_size
                if total and got < total:
                    raise IOError(f"未完成 {got}/{total}，准备续传")
            print(f"[ok] {path} {dest.stat().st_size/1e6:.1f}MB "
                  f"{time.time()-t0:.0f}s", flush=True)
            return
        except Exception as e:
            print(f"[retry {attempt}/{retries}] {path}: {type(e).__name__}: {e}", flush=True)
            time.sleep(3)
    raise RuntimeError(f"下载失败: {path}")


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    print(f"目标目录: {DEST}", flush=True)
    for name, size in FILES.items():
        download(name, size)
    print("DOWNLOAD_DONE", DEST, flush=True)


if __name__ == "__main__":
    main()
