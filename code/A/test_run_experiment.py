"""Offline regression tests for experiment persistence and shared reasoning.

These tests use fake API responses and temporary directories. They never launch
llama-server, load the GGUF file, or run the formal dataset.
"""
from __future__ import annotations

import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import run_experiment as runner


def response(text, *, prompt_tokens=10, completion_tokens=2, finish_reason="stop"):
    return {
        "choices": [{"message": {"role": "assistant", "content": text},
                     "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": prompt_tokens,
                  "completion_tokens": completion_tokens,
                  "total_tokens": prompt_tokens + completion_tokens},
        "system_fingerprint": "b12242-test",
    }


def request_stage(body):
    if body["max_tokens"] == 512:
        return "reasoning"
    content = body["messages"][-1]["content"]
    return "answer" if "Let's think step by step." in content else "direct"


class FakeClient:
    def __init__(self, actions):
        self.actions = list(actions)
        self.requests = []

    def request(self, path, body):
        stage = request_stage(body)
        self.requests.append((stage, copy.deepcopy(body)))
        if not self.actions:
            raise AssertionError(f"Unexpected model call for {stage}")
        expected_stage, result = self.actions.pop(0)
        if stage != expected_stage:
            raise AssertionError(f"Expected {expected_stage}; received {stage}")
        if isinstance(result, BaseException):
            raise result
        return copy.deepcopy(result)


class ExperimentPersistenceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="nlp_runner_test_")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.output = self.root / "output"
        self.samples = [{
            "sample_key": "GSM8K-TRAIN0", "sample_id": 0,
            "dataset_split": "train", "question": "How many clips were sold?",
            "answer": "Reference solution\n#### 72",
        }]
        self.quiet = mock.patch("sys.stdout", new_callable=io.StringIO)
        self.quiet.start()
        self.addCleanup(self.quiet.stop)

    def experiment(self, client):
        return runner.Experiment(self.samples, self.output, client, retries=0)

    def standard_actions(self):
        return [
            ("direct", response("72", prompt_tokens=10, completion_tokens=3)),
            ("reasoning", response("48 + 24 = 72 clips.", prompt_tokens=20, completion_tokens=11)),
            ("answer", response("72", prompt_tokens=30, completion_tokens=2)),
        ]

    def test_interruption_after_reasoning_reuses_exact_saved_stage1(self):
        first_client = FakeClient(self.standard_actions()[:2] + [("answer", KeyboardInterrupt())])
        with self.assertRaises(KeyboardInterrupt):
            self.experiment(first_client).run()

        saved_calls = runner.read_jsonl(self.output / "calls.jsonl")
        self.assertEqual([call["stage"] for call in saved_calls], ["direct", "reasoning", "answer"])
        self.assertEqual([call["status"] for call in saved_calls], ["ok", "ok", "interrupted"])
        self.assertGreaterEqual(saved_calls[2]["latency_s"], 0)
        interrupted_id = saved_calls[2]["call_id"]
        original_reasoning = saved_calls[1]
        resumed_client = FakeClient(self.standard_actions()[2:])
        resumed = self.experiment(resumed_client)
        records = resumed.run()

        self.assertEqual([stage for stage, _ in resumed_client.requests], ["answer"])
        by_condition = {row["condition"]: row for row in records}
        single, two = by_condition["single_stage"], by_condition["two_stage"]
        self.assertEqual(single["stage1_call_id"], original_reasoning["call_id"])
        self.assertEqual(two["stage1_call_id"], original_reasoning["call_id"])
        self.assertEqual(single["stage1_output"], original_reasoning["output"])
        self.assertEqual(single["stage1_output_sha256"], two["stage1_output_sha256"])
        self.assertIn(original_reasoning["output"], resumed_client.requests[0][1]["messages"][-1]["content"])
        final_calls = runner.read_jsonl(self.output / "calls.jsonl")
        self.assertEqual(len(final_calls), 4)
        self.assertEqual(final_calls[2]["call_id"], interrupted_id)
        self.assertEqual(final_calls[2]["status"], "interrupted")
        self.assertNotEqual(final_calls[3]["call_id"], interrupted_id)
        self.assertEqual(final_calls[3]["status"], "ok")
        summary = resumed.save_summary(records)
        self.assertEqual(summary["physical_cost"]["attempted_calls"], 4)
        self.assertEqual(summary["physical_cost"]["successful_calls"], 3)
        self.assertEqual(summary["physical_cost"]["interrupted_or_unfinished_attempts"], 1)

    def test_each_request_is_saved_as_running_before_client_is_called(self):
        observed_ids = []
        output = self.output
        assertions = self

        class InspectingClient(FakeClient):
            def request(self, path, body):
                latest = runner.read_jsonl(output / "calls.jsonl")[-1]
                assertions.assertEqual(latest["status"], "running")
                assertions.assertEqual(latest["stage"], request_stage(body))
                assertions.assertIsNone(latest["latency_s"])
                observed_ids.append(latest["call_id"])
                return super().request(path, body)

        experiment = self.experiment(InspectingClient(self.standard_actions()))
        experiment.run()
        saved = runner.read_jsonl(self.output / "calls.jsonl")
        self.assertEqual(len(saved), 3)
        self.assertEqual([call["call_id"] for call in saved], observed_ids)
        self.assertTrue(all(call["status"] == "ok" for call in saved))

    def test_unfinished_running_attempt_is_retried_and_unknown_cost_is_retained(self):
        first_client = FakeClient(self.standard_actions()[:1] + [("reasoning", SystemExit(99))])
        with self.assertRaises(SystemExit):
            self.experiment(first_client).run()
        saved = runner.read_jsonl(self.output / "calls.jsonl")
        self.assertEqual([call["status"] for call in saved], ["ok", "running"])
        unfinished_id = saved[1]["call_id"]

        resumed_client = FakeClient(self.standard_actions()[1:])
        resumed = self.experiment(resumed_client)
        records = resumed.run()
        summary = resumed.save_summary(records)
        self.assertEqual([stage for stage, _ in resumed_client.requests], ["reasoning", "answer"])
        self.assertTrue(all(row["correct"] for row in records))
        self.assertEqual(summary["physical_cost"]["attempted_calls"], 4)
        self.assertEqual(summary["physical_cost"]["interrupted_or_unfinished_attempts"], 1)
        self.assertEqual(summary["physical_cost"]["latency_unknown_attempts"], 1)
        for row in records:
            self.assertNotIn(unfinished_id, row["physical_call_ids"])

    def test_wrong_and_unparseable_successes_are_cached_without_regeneration(self):
        actions = [
            ("direct", response("I cannot determine the result.")),
            ("reasoning", response("My final count is 70.")),
            ("answer", response("70")),
        ]
        first = self.experiment(FakeClient(actions)).run()
        self.assertTrue(next(row for row in first if row["condition"] == "direct")["parse_fail"])
        self.assertTrue(all(not row["correct"] for row in first))
        cached_client = FakeClient([])
        second = self.experiment(cached_client).run()
        self.assertEqual(cached_client.requests, [])
        self.assertEqual(first, second)
        self.assertEqual(len(runner.read_jsonl(self.output / "calls.jsonl")), 3)

    def test_logical_pipeline_costs_include_stage1_but_physical_cost_does_not_duplicate_it(self):
        experiment = self.experiment(FakeClient(self.standard_actions()))
        records = experiment.run()
        summary = experiment.save_summary(records)
        by_condition = {row["condition"]: row for row in records}
        self.assertEqual(by_condition["direct"]["completion_tokens"], 3)
        self.assertEqual(by_condition["single_stage"]["completion_tokens"], 11)
        self.assertEqual(by_condition["two_stage"]["completion_tokens"], 13)
        self.assertEqual(summary["physical_cost"]["completion_tokens"], 16)
        self.assertEqual(summary["physical_cost"]["successful_calls"], 3)
        self.assertEqual(len(set(call["call_id"] for call in experiment.calls)), 3)
        self.assertNotEqual(sum(row["completion_tokens"] for row in records), 16)
        reasoning = next(call for call in experiment.calls if call["stage"] == "reasoning")
        answer = next(call for call in experiment.calls if call["stage"] == "answer")
        self.assertAlmostEqual(by_condition["two_stage"]["latency_s"],
                               reasoning["latency_s"] + answer["latency_s"])

    def test_call_failures_stay_in_each_condition_denominator(self):
        client = FakeClient([("direct", RuntimeError("direct request failed")),
                             ("reasoning", RuntimeError("reasoning request failed"))])
        experiment = self.experiment(client)
        records = experiment.run()
        summary = experiment.save_summary(records)
        self.assertEqual(len(records), 3)
        self.assertEqual(len(client.requests), 2)  # No second-stage call after upstream failure.
        for condition in runner.CONDITIONS:
            stats = summary["conditions"][condition]
            self.assertEqual(stats["n"], 1)
            self.assertEqual(stats["accuracy"], 0)
            self.assertEqual(stats["call_failed"], 1)
            self.assertEqual(stats["parse_fail"], 0)
        self.assertEqual(summary["physical_cost"]["failed_attempts"], 2)
        self.assertEqual(summary["expected_samples"], 1)

    def test_resuming_failed_answer_retries_only_that_call_and_keeps_failure_history(self):
        client = FakeClient(self.standard_actions()[:2] + [("answer", RuntimeError("temporary failure"))])
        first = self.experiment(client).run()
        self.assertTrue(next(row for row in first if row["condition"] == "two_stage")["call_failed"])
        self.assertTrue(next(row for row in first if row["condition"] == "single_stage")["correct"])
        resumed_client = FakeClient(self.standard_actions()[2:])
        resumed = self.experiment(resumed_client)
        records = resumed.run()
        summary = resumed.save_summary(records)
        self.assertEqual([stage for stage, _ in resumed_client.requests], ["answer"])
        self.assertTrue(all(row["correct"] for row in records))
        self.assertEqual(summary["physical_cost"]["attempted_calls"], 4)
        self.assertEqual(summary["physical_cost"]["failed_attempts"], 1)

    def test_shared_reasoning_truncation_marks_both_cot_conditions(self):
        actions = self.standard_actions()
        actions[1] = ("reasoning", response("Start computing: 48 + 24", completion_tokens=512,
                                           finish_reason="length"))
        records = self.experiment(FakeClient(actions)).run()
        by_condition = {row["condition"]: row for row in records}
        self.assertTrue(by_condition["single_stage"]["truncated"])
        self.assertTrue(by_condition["two_stage"]["truncated"])
        self.assertTrue(by_condition["two_stage"]["stage1_truncated"])
        self.assertFalse(by_condition["two_stage"]["stage2_truncated"])
        self.assertFalse(by_condition["direct"]["truncated"])

    def test_reference_answer_never_enters_model_requests(self):
        self.samples[0]["answer"] = "SECRET REFERENCE TEXT\n#### 72"
        client = FakeClient(self.standard_actions())
        self.experiment(client).run()
        for stage, body in client.requests:
            serialized = json.dumps(body, ensure_ascii=False)
            self.assertNotIn("SECRET REFERENCE TEXT", serialized)
            self.assertEqual(body["temperature"], 0)
            self.assertEqual(body["top_p"], 1)
            self.assertEqual(body["seed"], 42)
            self.assertEqual(body["max_tokens"], 512 if stage == "reasoning" else 32)
            roles = [message["role"] for message in body["messages"]]
            self.assertEqual(roles, ["user"] if stage == "reasoning" else ["system", "user"])


class ManifestAndAtomicWriteTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="nlp_manifest_test_")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.output = self.root / "output"
        self.data = self.root / "pilot_train_20.jsonl"
        self.data.write_text('{"question":"Example?","answer":"#### 72"}\n', encoding="utf-8")
        self.samples = [{"sample_key": "GSM8K-TRAIN0"}]
        original_digest = runner.file_digest
        self.stable_scoring = mock.patch.object(
            runner, "file_digest",
            side_effect=lambda path: "stable-scoring-hash" if Path(path).name == "experiment_scoring.py"
            else original_digest(path))
        self.stable_scoring.start()
        self.addCleanup(self.stable_scoring.stop)

    def prepare(self):
        runner.prepare_manifest(self.root, self.output, "check", "A", self.data, self.samples)

    def test_identical_configuration_preserves_original_manifest(self):
        self.prepare()
        original = (self.output / "manifest.json").read_bytes()
        self.prepare()
        self.assertEqual((self.output / "manifest.json").read_bytes(), original)

    def test_changed_prompt_refuses_to_mix_results(self):
        self.prepare()
        original = (self.output / "manifest.json").read_bytes()
        with mock.patch.object(runner, "ANSWER_SYSTEM", "A changed instruction"):
            with self.assertRaisesRegex(ValueError, "different data/config/scoring"):
                self.prepare()
        self.assertEqual((self.output / "manifest.json").read_bytes(), original)

    def test_changed_dataset_refuses_to_mix_results(self):
        self.prepare()
        self.data.write_text('{"question":"A changed question","answer":"#### 72"}\n', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "different data/config/scoring"):
            self.prepare()

    def test_results_without_manifest_are_preserved_and_refused(self):
        runner.write_atomic(self.output / "calls.jsonl", [{"existing": "data"}], jsonl=True)
        original = (self.output / "calls.jsonl").read_bytes()
        with self.assertRaisesRegex(ValueError, "without a manifest"):
            self.prepare()
        self.assertEqual((self.output / "calls.jsonl").read_bytes(), original)

    def test_failed_atomic_replace_keeps_old_file_and_next_write_recovers(self):
        target = self.output / "calls.jsonl"
        old = [{"call_id": "already-saved"}]
        new = old + [{"call_id": "next-success"}]
        runner.write_atomic(target, old, jsonl=True)
        original = target.read_bytes()
        with mock.patch.object(runner.os, "replace", side_effect=OSError("interrupted before replace")):
            with self.assertRaisesRegex(OSError, "interrupted"):
                runner.write_atomic(target, new, jsonl=True)
        self.assertEqual(target.read_bytes(), original)
        self.assertEqual(list(self.output.glob("*.tmp")), [])
        runner.write_atomic(target, new, jsonl=True)
        self.assertEqual(runner.read_jsonl(target), new)

    def test_invalid_new_json_does_not_damage_previous_atomic_file(self):
        target = self.output / "summary.json"
        runner.write_atomic(target, {"complete": True})
        original = target.read_bytes()
        with self.assertRaises(ValueError):
            runner.write_atomic(target, {"invalid": float("nan")})
        self.assertEqual(target.read_bytes(), original)
        self.assertEqual(list(self.output.glob("*.tmp")), [])

    def test_corrupt_existing_call_log_is_not_silently_dropped(self):
        self.output.mkdir(parents=True)
        target = self.output / "calls.jsonl"
        content = '{"saved":"valid"}\n{"unfinished":'
        target.write_text(content, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "line 2"):
            runner.read_jsonl(target)
        self.assertEqual(target.read_text(encoding="utf-8"), content)

    def server_info(self):
        return {"model_sha256": runner.MODEL_SHA256,
                "checked_at": "first-run", "pid": 123,
                "props": {
                    "build_info": "b12242-3b4d6ab3f", "chat_template": "original model template",
                    "total_slots": 1,
                    "default_generation_settings": {
                        "n_ctx": 2048, "params": {"temperature": 0, "top_p": 1, "seed": 42},
                    },
                }}

    def test_server_signature_accepts_same_settings_despite_process_metadata_changes(self):
        self.prepare()
        info = self.server_info()
        runner.pin_server_signature(self.output, info)
        pinned = (self.output / "manifest.json").read_bytes()
        info["checked_at"] = "another-run"
        info["pid"] = 456
        runner.pin_server_signature(self.output, info)
        self.assertEqual((self.output / "manifest.json").read_bytes(), pinned)

    def test_changed_server_template_is_refused_without_changing_saved_signature(self):
        self.prepare()
        info = self.server_info()
        runner.pin_server_signature(self.output, info)
        pinned = (self.output / "manifest.json").read_bytes()
        info["props"]["chat_template"] = "different template"
        with self.assertRaisesRegex(ValueError, "Server template/defaults differ"):
            runner.pin_server_signature(self.output, info)
        self.assertEqual((self.output / "manifest.json").read_bytes(), pinned)

    def test_changed_server_sampling_defaults_are_refused(self):
        self.prepare()
        info = self.server_info()
        runner.pin_server_signature(self.output, info)
        info["props"]["default_generation_settings"]["params"]["temperature"] = 0.8
        with self.assertRaisesRegex(ValueError, "Server template/defaults differ"):
            runner.pin_server_signature(self.output, info)

    def test_runtime_slot_state_changes_do_not_invalidate_server_configuration(self):
        self.prepare()
        info = self.server_info()
        defaults = info["props"]["default_generation_settings"]
        defaults.update(id_task=-1, is_processing=False, prompt="",
                        next_token={"n_decoded": 0, "n_remain": -1})
        runner.pin_server_signature(self.output, info)
        pinned = (self.output / "manifest.json").read_bytes()
        defaults.update(id_task=24, is_processing=True, prompt="a different request",
                        next_token={"n_decoded": 123, "n_remain": 389})
        runner.pin_server_signature(self.output, info)
        self.assertEqual((self.output / "manifest.json").read_bytes(), pinned)

    def test_legacy_server_signature_discards_runtime_state_without_changing_frozen_setup(self):
        self.prepare()
        info = self.server_info()
        runner.pin_server_signature(self.output, info)
        path = self.output / "manifest.json"
        saved = json.loads(path.read_text(encoding="utf-8"))
        frozen = copy.deepcopy(saved["frozen"])
        config_hash = saved["config_sha256"]
        saved["server_signature"]["generation_defaults"].update(
            id_task=99, is_processing=True, prompt="old runtime state")
        runner.write_atomic(path, saved)
        runner.pin_server_signature(self.output, info)
        normalized = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(normalized["frozen"], frozen)
        self.assertEqual(normalized["config_sha256"], config_hash)
        self.assertEqual(set(normalized["server_signature"]["generation_defaults"]), {"n_ctx", "params"})


class OutputLockTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="nlp_lock_test_")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_second_writer_is_refused_and_lock_can_be_reacquired_after_release(self):
        output = self.root / "shared-output"
        with runner.OutputLock(output):
            with self.assertRaisesRegex(RuntimeError, "Another experiment"):
                with runner.OutputLock(output):
                    self.fail("A concurrent writer acquired an already held output lock")
            # A refused competitor must not release the first writer's lock.
            with self.assertRaisesRegex(RuntimeError, "Another experiment"):
                with runner.OutputLock(output):
                    self.fail("The first output lock was released by a refused competitor")
        self.assertTrue((output / "run.lock").exists())
        # A remaining lock file alone must not prevent a later run.
        with runner.OutputLock(output):
            pass

    def test_exception_releases_lock(self):
        output = self.root / "error-output"
        with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
            with runner.OutputLock(output):
                raise RuntimeError("simulated interruption")
        with runner.OutputLock(output):
            pass

    def test_independent_output_directories_can_be_locked_together(self):
        with runner.OutputLock(self.root / "check"):
            with runner.OutputLock(self.root / "pilot"):
                pass


class ExistingServerValidationTests(unittest.TestCase):
    def props(self, model):
        return {"model_path": str(model), "build_info": "b12242-3b4d6ab3f",
                "total_slots": 1, "default_generation_settings": {"n_ctx": 2048}}

    def test_matching_server_is_accepted(self):
        model = Path(__file__).resolve().parent / "models" / runner.MODEL_FILE
        runner.validate_server_props(self.props(model), model)

    def test_wrong_context_build_or_slot_count_is_rejected(self):
        model = Path(__file__).resolve().parent / "models" / runner.MODEL_FILE
        for name, value in [("build_info", "b12243-other"), ("total_slots", 4)]:
            with self.subTest(name=name):
                props = self.props(model)
                props[name] = value
                with self.assertRaises(ValueError):
                    runner.validate_server_props(props, model)
        props = self.props(model)
        props["default_generation_settings"]["n_ctx"] = 512
        with self.assertRaises(ValueError):
            runner.validate_server_props(props, model)


if __name__ == "__main__":
    unittest.main()
