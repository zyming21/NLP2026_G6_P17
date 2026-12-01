"""One entry point for server startup, checks, pilot runs and formal GSM8K runs.

Requires Python 3.10+ and the already downloaded llama.cpp/GGUF files. No pip
packages are required. All inference is local. See EXPERIMENT_README.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone

from experiment_scoring import SCORING_VERSION, score_output, summarize_records

MODEL_NAME = "qwen2.5-7b-instruct"
MODEL_FILE = "Qwen2.5-7B-Instruct-Q4_K_M.gguf"
MODEL_SHA256 = "65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423"
ANSWER_SYSTEM = "If the answer is a number, output only that number, with no explanation."
CONDITIONS = ("direct", "two_stage", "single_stage")
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     allow_nan=False).encode("utf-8")).hexdigest()


def file_digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def write_atomic(path, value, *, jsonl=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            if jsonl:
                for row in value:
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            else:
                json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def read_jsonl(path):
    if not Path(path).exists():
        return []
    rows = []
    with Path(path).open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as error:
                    raise ValueError(f"Invalid JSON at {path}, line {number}; file was preserved") from error
    return rows


def prompts(question, reasoning=None):
    first = f"Q: {question}\nA: Let's think step by step."
    if reasoning is None:
        return {
            "direct": [{"role": "system", "content": ANSWER_SYSTEM},
                       {"role": "user", "content": f"Q: {question}\nA: The answer is"}],
            "reasoning": [{"role": "user", "content": first}],
        }
    return [{"role": "system", "content": ANSWER_SYSTEM},
            {"role": "user", "content": f"{first}\n{reasoning}\nThe answer is"}]


def request_body(messages, budget):
    return {"model": MODEL_NAME, "messages": messages, "temperature": 0,
            "top_p": 1, "seed": 42, "n": 1, "max_tokens": budget, "stream": False}


class APIClient:
    def __init__(self, port=8080, timeout=180):
        self.base = f"http://127.0.0.1:{port}"
        self.timeout = timeout
        # Local inference must never be routed through Windows/environment proxies.
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(self, path, payload=None, timeout=None):
        data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(self.base + path, data=data,
                                         headers={"Content-Type": "application/json; charset=utf-8"})
        try:
            with self.opener.open(request, timeout=timeout or self.timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:2000]
            raise RuntimeError(f"HTTP {error.code}: {detail}") from error


def validate_server_props(props, model_path):
    loaded_path = props.get("model_path", "")
    if not loaded_path:
        raise ValueError("Existing server did not report its model_path")
    loaded = Path(loaded_path)
    if not loaded.is_absolute():
        loaded = model_path.parent.parent / loaded
    if os.path.normcase(str(loaded.resolve())) != os.path.normcase(str(model_path.resolve())):
        raise ValueError(f"Existing server uses another model path: {loaded_path}")
    generation = props.get("default_generation_settings", {})
    if generation.get("n_ctx") != 2048 or props.get("total_slots") != 1:
        raise ValueError("Existing server must use context 2048 and one slot (-np 1)")
    build = str(props.get("build_info", ""))
    if not re.search(r"(?<!\d)12242(?!\d)", build):
        raise ValueError(f"Existing server must be build 12242; reported {build!r}")


class LocalServer:
    def __init__(self, root, output, client, startup_timeout=180, keep=False):
        self.root, self.output, self.client = Path(root), Path(output), client
        self.model = self.root / "models" / MODEL_FILE
        self.executable = self.root / "llama" / "llama-server.exe"
        self.startup_timeout, self.keep = startup_timeout, keep
        self.process = self.log_handle = None

    def __enter__(self):
        try:
            return self.start()
        except BaseException:
            self.close(force=True)
            raise

    def start(self):
        if not self.executable.is_file() or not self.model.is_file():
            raise FileNotFoundError("Expected llama/llama-server.exe and models/" + MODEL_FILE)
        print("Checking model SHA256 ...", flush=True)
        actual = file_digest(self.model)
        if actual != MODEL_SHA256:
            raise ValueError("Model SHA256 mismatch; inference was not started")
        version = subprocess.run([str(self.executable), "--version"], cwd=self.executable.parent,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 encoding="utf-8", errors="replace", timeout=30,
                                 creationflags=CREATE_NO_WINDOW)
        if version.returncode or not re.search(r"(?<!\d)12242(?!\d)", version.stdout):
            raise ValueError("llama-server must be build 12242:\n" + version.stdout)
        self.output.mkdir(parents=True, exist_ok=True)
        self.command = [str(self.executable), "-m", str(self.model), "-ngl", "99", "-c", "2048",
                        "-np", "1", "--jinja", "--temp", "0", "--top-p", "1", "--seed", "42",
                        "--alias", MODEL_NAME, "--host", "127.0.0.1", "--port",
                        self.client.base.rsplit(":", 1)[-1]]
        port = int(self.client.base.rsplit(":", 1)[-1])
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                occupied = True
        except OSError:
            occupied = False
        if occupied:
            print("Port is in use; checking the existing local server ...", flush=True)
        else:
            self.log_handle = (self.output / "server.log").open("ab", buffering=0)
            self.process = subprocess.Popen(self.command, cwd=self.executable.parent,
                                            stdout=self.log_handle, stderr=subprocess.STDOUT,
                                            creationflags=CREATE_NO_WINDOW)
            print(f"Started llama-server (PID {self.process.pid}); log: {self.output / 'server.log'}", flush=True)
        deadline, last_progress = time.monotonic() + self.startup_timeout, 0.0
        while time.monotonic() < deadline:
            if self.process is not None and self.process.poll() is not None:
                log = (self.output / "server.log").read_text(encoding="utf-8", errors="replace")
                raise RuntimeError("llama-server exited. Last log lines:\n" + "\n".join(log.splitlines()[-25:]))
            try:
                if self.client.request("/health", timeout=2).get("status") == "ok":
                    break
            except (OSError, RuntimeError, ValueError):
                pass
            if time.monotonic() - last_progress >= 5:
                print("Waiting for model loading / health check ...", flush=True)
                last_progress = time.monotonic()
            time.sleep(1)
        else:
            raise TimeoutError(f"Model was not ready within {self.startup_timeout}s; see server.log")
        props = self.client.request("/props")
        validate_server_props(props, self.model)
        models = self.client.request("/v1/models")
        if MODEL_NAME not in {entry.get("id") for entry in models.get("data", [])}:
            raise ValueError(f"Existing server must use --alias {MODEL_NAME}")
        self.info = {"checked_at": now(), "model_sha256": actual, "version_output": version.stdout,
                     "command": self.command, "started_by_this_run": self.process is not None,
                     "pid": None if self.process is None else self.process.pid,
                     "props": props, "models": models}
        write_atomic(self.output / "server_info.json", self.info)
        print("Health: OK; model, build, context and single-slot settings verified.", flush=True)
        return self

    def close(self, force=False):
        if self.process is not None and (force or not self.keep):
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=10)
                print('Stopped the model server started by this run.', flush=True)
        elif self.process is not None and self.keep:
            print(f"Server left running (PID {self.process.pid}); future runs can reuse it.", flush=True)
        if self.log_handle is not None:
            self.log_handle.close()

    def __exit__(self, *_):
        self.close()


class Experiment:
    def __init__(self, samples, output, client, retries=2):
        self.samples, self.output, self.client = samples, Path(output), client
        self.output.mkdir(parents=True, exist_ok=True)
        self.retries = retries
        manifest_path = self.output / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        frozen = manifest.get("frozen", {})
        self.record_context = {"member": frozen.get("member"), "mode": frozen.get("mode"),
                               "config_sha256": manifest.get("config_sha256")}
        self.calls = read_jsonl(self.output / "calls.jsonl")
        self.cache = {}
        for call in self.calls:
            if call["status"] == "ok":
                self.cache.setdefault((call["sample_key"], call["stage"], call["request_sha256"]), call)

    def get_call(self, sample, stage, messages, budget):
        body = request_body(messages, budget)
        key = (sample["sample_key"], stage, digest(body))
        if key in self.cache:
            print(f"  {stage}: cached", flush=True)
            return self.cache[key]
        for attempt in range(1, self.retries + 2):
            call = {"call_id": uuid.uuid4().hex, "sample_key": sample["sample_key"],
                    "sample_id": sample["sample_id"], "stage": stage, "attempt": attempt,
                    "created_at": now(), "request_sha256": key[2], "request": body,
                    "status": "running", "latency_s": None}
            self.calls.append(call)
            write_atomic(self.output / "calls.jsonl", self.calls, jsonl=True)
            start = time.perf_counter()
            try:
                response = self.client.request("/v1/chat/completions", body)
                call["raw_response"] = response
                choice = response["choices"][0]
                text = choice["message"].get("content")
                if not isinstance(text, str):
                    raise ValueError("Response message.content is not text")
                usage = response.get("usage", {})
                call.update(status="ok", output=text, finish_reason=choice.get("finish_reason"),
                            prompt_tokens=usage.get("prompt_tokens"),
                            completion_tokens=usage.get("completion_tokens"))
            except (OSError, RuntimeError, ValueError, KeyError, IndexError) as error:
                call.update(status="error", error=str(error), output="", finish_reason="call_error",
                            prompt_tokens=None, completion_tokens=None)
            except KeyboardInterrupt:
                call.update(status="interrupted", error="Interrupted during request",
                            latency_s=time.perf_counter() - start)
                write_atomic(self.output / "calls.jsonl", self.calls, jsonl=True)
                raise
            call["latency_s"] = time.perf_counter() - start
            write_atomic(self.output / "calls.jsonl", self.calls, jsonl=True)
            if call["status"] == "ok":
                self.cache[key] = call
                print(f"  {stage}: {call['completion_tokens']} tokens, {call['latency_s']:.2f}s, "
                      f"finish={call['finish_reason']}", flush=True)
                return call
            print(f"  {stage}: ERROR attempt {attempt}: {call['error']}", flush=True)
            if attempt <= self.retries:
                time.sleep(2)
        return call

    @staticmethod
    def make_record(sample, condition, call, stage1=None, stage2=None):
        first = prompts(sample["question"])
        if condition == "direct":
            messages, pipeline = first["direct"], [call]
        elif condition == "single_stage":
            messages, pipeline = first["reasoning"], [stage1]
        else:
            messages = prompts(sample["question"], stage1["output"])
            pipeline = [stage1, stage2]
        failed = any(item is None or item["status"] != "ok" for item in pipeline)
        text = "" if failed else call["output"]
        scored = score_output(text, sample["answer"])
        if failed:
            # An unavailable response is a call failure, not an extraction failure.
            scored.update(parse_fail=False, extract_method="call_failed", suspicious=True)
        def total(field):
            values = [item.get(field) if item is not None else None for item in pipeline]
            return None if any(value is None for value in values) else sum(values)
        return {
            **sample, "reference_answer": sample["answer"], "condition": condition,
            "prompt_messages": messages, "stage1_prompt_messages": first["reasoning"] if stage1 else None,
            "stage1_output": stage1["output"] if stage1 else None,
            "stage2_output": stage2["output"] if stage2 else None,
            "final_output": text, "finish_reason": call["finish_reason"] if call else "upstream_failure",
            "stage1_call_id": stage1["call_id"] if stage1 else None,
            "stage2_call_id": stage2["call_id"] if stage2 else None,
            "stage1_output_sha256": digest(stage1["output"]) if stage1 else None,
            "physical_call_ids": [item["call_id"] for item in pipeline if item is not None],
            "generation_parameters": {"temperature": 0, "top_p": 1, "seed": 42, "n": 1,
                                      "stage1_max_tokens": 512 if stage1 else None,
                                      "answer_max_tokens": 32 if condition != "single_stage" else None},
            "call_failed": failed,
            "errors": [item["error"] for item in pipeline if item is not None and item["status"] != "ok"],
            "truncated": any(item is not None and item["finish_reason"] == "length" for item in pipeline),
            "stage1_truncated": bool(stage1 and stage1["finish_reason"] == "length"),
            "stage2_truncated": bool(stage2 and stage2["finish_reason"] == "length"),
            "prompt_tokens": total("prompt_tokens"), "completion_tokens": total("completion_tokens"),
            "latency_s": total("latency_s"), **scored,
        }

    def run(self):
        records = []
        for index, sample in enumerate(self.samples, 1):
            print(f"[{index}/{len(self.samples)}] {sample['sample_key']}", flush=True)
            first = prompts(sample["question"])
            direct = self.get_call(sample, "direct", first["direct"], 32)
            stage1 = self.get_call(sample, "reasoning", first["reasoning"], 512)
            stage2 = (self.get_call(sample, "answer", prompts(sample["question"], stage1["output"]), 32)
                      if stage1["status"] == "ok" else None)
            rows = [self.make_record(sample, "direct", direct),
                    self.make_record(sample, "two_stage", stage2, stage1, stage2),
                    self.make_record(sample, "single_stage", stage1, stage1)]
            for row in rows:
                row.update(self.record_context)
            records.extend(rows)
            write_atomic(self.output / "records.jsonl", records, jsonl=True)
            print("  " + " | ".join(f"{row['condition']}: pred={row['pred_value']} "
                                    f"{'OK' if row['correct'] else 'WRONG'}" for row in rows), flush=True)
            self.save_summary(records)
        return records

    def save_summary(self, records):
        summary = summarize_records(records)
        summary.update(expected_samples=len(self.samples), completed_samples=len(records) // 3,
                       complete=len(records) == len(self.samples) * 3,
                       all_calls_succeeded=not any(row["call_failed"] for row in records))
        successful = [call for call in self.calls if call["status"] == "ok"]
        summary["physical_cost"] = {
            "attempted_calls": len(self.calls), "successful_calls": len(successful),
            "failed_attempts": len(self.calls) - len(successful),
            "completion_tokens": sum(call.get("completion_tokens") or 0 for call in successful),
            "prompt_tokens": sum(call.get("prompt_tokens") or 0 for call in successful),
            "usage_unknown_successful_calls": sum(call.get("prompt_tokens") is None or
                                                   call.get("completion_tokens") is None for call in successful),
            "latency_s_all_attempts": sum(call.get("latency_s") or 0 for call in self.calls),
            "latency_unknown_attempts": sum(call.get("latency_s") is None for call in self.calls),
            "interrupted_or_unfinished_attempts": sum(call["status"] in ("running", "interrupted") for call in self.calls),
            "note": "Unique physical calls; shared stage1 counted once. Token totals cover known successful responses; "
                    "failed/in-flight calls may have unknown token usage. Condition costs include full pipelines.",
        }
        paired = {}
        by_sample = {}
        for row in records:
            by_sample.setdefault(row["sample_key"], {})[row["condition"]] = row
        for left, right in [("direct", "two_stage"), ("single_stage", "two_stage")]:
            cells = {"both_correct": 0, "left_only_correct": 0, "right_only_correct": 0, "both_wrong": 0}
            for row in by_sample.values():
                a, b = row[left]["correct"], row[right]["correct"]
                name = "both_correct" if a and b else "left_only_correct" if a else "right_only_correct" if b else "both_wrong"
                cells[name] += 1
            paired[f"{left}_vs_{right}"] = cells
        summary["paired_comparisons"] = paired
        write_atomic(self.output / "summary.json", summary)
        return summary


def load_samples(root, mode, member):
    path = Path(root) / (f"{member}_test_50.jsonl" if mode == "formal" else "pilot_train_20.jsonl")
    source = read_jsonl(path)
    expected = 50 if mode == "formal" else 20
    if len(source) != expected:
        raise ValueError(f"Expected {expected} rows in {path}; found {len(source)}")
    rows = source if mode != "check" else source[:1]
    samples = []
    for index, row in enumerate(rows):
        sample_id = row["sample_id"] if mode == "formal" else index
        if not isinstance(sample_id, int) or not row.get("question") or not row.get("answer"):
            raise ValueError(f"Invalid sample at row {index + 1}")
        samples.append({"sample_id": sample_id,
                        "sample_key": f"GSM8K-T{sample_id}" if mode == "formal" else f"GSM8K-TRAIN{sample_id}",
                        "dataset_split": "test" if mode == "formal" else "train",
                        "question": row["question"], "answer": row["answer"]})
    if len({row["sample_id"] for row in samples}) != len(samples):
        raise ValueError("Duplicate sample IDs")
    return path, samples


def prepare_manifest(root, output, mode, member, data_path, samples):
    frozen = {"schema_version": 1, "mode": mode, "member": member,
              "dataset_sha256": file_digest(data_path), "sample_keys": [row["sample_key"] for row in samples],
              "model_file": MODEL_FILE, "model_sha256": MODEL_SHA256, "llama_build": 12242,
              "server": {"gpu_layers": 99, "context": 2048, "parallel": 1, "jinja": True},
              "generation": {"temperature": 0, "top_p": 1, "seed": 42, "n": 1,
                             "reasoning_tokens": 512, "answer_tokens": 32},
              "prompt_examples": prompts("{question}"),
              "stage2_template": prompts("{question}", "{shared_stage1_output}"),
              "scoring_version": SCORING_VERSION,
              "scoring_sha256": file_digest(Path(__file__).with_name("experiment_scoring.py"))}
    path = output / "manifest.json"
    manifest = {"created_at": now(), "frozen": frozen, "config_sha256": digest(frozen)}
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing.get("config_sha256") != manifest["config_sha256"]:
            raise ValueError("Existing output uses different data/config/scoring; choose a NEW --output directory")
    elif (output / "calls.jsonl").exists() or (output / "records.jsonl").exists():
        raise ValueError("Output contains results without a manifest; choose a new directory")
    else:
        write_atomic(path, manifest)


class OutputLock:
    """OS lock: automatically released on exit/crash, even if run.lock remains."""
    def __init__(self, output):
        self.path, self.stream = Path(output) / "run.lock", None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("a+b")
        self.stream.seek(0, os.SEEK_END)
        if self.stream.tell() == 0:
            self.stream.write(b"0")
            self.stream.flush()
        self.stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            self.stream.close()
            raise RuntimeError("Another experiment is using this output directory") from error
        return self

    def __exit__(self, *_):
        self.stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(self.stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(self.stream.fileno(), fcntl.LOCK_UN)
        self.stream.close()


def pin_server_signature(output, info):
    """Prevent a resumed run from mixing different chat templates/defaults."""
    props = info["props"]
    defaults = props.get("default_generation_settings", {})
    signature = {"build_info": props.get("build_info"), "chat_template": props.get("chat_template"),
                 "generation_defaults": {"n_ctx": defaults.get("n_ctx"), "params": defaults.get("params")},
                 "total_slots": props.get("total_slots"), "model_sha256": info["model_sha256"]}
    path = Path(output) / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if "server_signature" in manifest:
        saved = dict(manifest["server_signature"])
        old_defaults = saved.get("generation_defaults", {}) or {}
        saved["generation_defaults"] = {"n_ctx": old_defaults.get("n_ctx"), "params": old_defaults.get("params")}
        if saved != signature:
            raise ValueError("Server template/defaults differ from this output's saved setup; use a new --output directory")
    if manifest.get("server_signature") != signature:
        manifest["server_signature"] = signature
        write_atomic(path, manifest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("check", "pilot", "formal"), default="check")
    parser.add_argument("--member", choices=tuple("ABCD"), default="A")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path, help="New output directory; defaults are isolated by mode/member")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--startup-timeout", type=float, default=180)
    parser.add_argument("--retries", type=int, default=2, help="Additional attempts for failed calls only")
    parser.add_argument("--keep-server", action="store_true")
    parser.add_argument("--plan", action="store_true", help="Show paths/counts without loading a model")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535 or args.retries < 0 or args.timeout <= 0 or args.startup_timeout <= 0:
        parser.error("Invalid port, retries or timeout")
    root = args.root.resolve()
    data_path, samples = load_samples(root, args.mode, args.member)
    output = (args.output or root / "outputs" / args.mode / f"{args.member}_adapted_s512a32").resolve()
    print(f"Mode={args.mode}; member={args.member}; samples={len(samples)}; conditions=3", flush=True)
    print(f"Expected successful model calls (without cache/retries): {len(samples) * 3}", flush=True)
    print(f"Data: {data_path}\nOutput: {output}", flush=True)
    if args.plan:
        return 0
    with OutputLock(output):
        prepare_manifest(root, output, args.mode, args.member, data_path, samples)
        client = APIClient(args.port, args.timeout)
        with LocalServer(root, output, client, args.startup_timeout, args.keep_server) as server:
            pin_server_signature(output, server.info)
            experiment = Experiment(samples, output, client, args.retries)
            records = experiment.run()
            summary = experiment.save_summary(records)
    print("\nResults:", flush=True)
    for condition in CONDITIONS:
        row = summary["conditions"][condition]
        print(f"  {condition}: {row['correct']}/{row['n']} = {row['accuracy']:.1%}; "
              f"parse_fail={row['parse_fail']}; call_failed={row['call_failed']}", flush=True)
    print(f"Raw calls: {output / 'calls.jsonl'}\nPer-condition records: {output / 'records.jsonl'}\n"
          f"Summary: {output / 'summary.json'}", flush=True)
    if any(row["call_failed"] for row in records):
        print("Some calls failed. Re-run the SAME command to retry only unavailable calls.", flush=True)
        return 2
    print("Done. Re-running uses cached successful calls, including wrong/unparseable answers.", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted. Completed calls are saved; re-run the same command to resume.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
