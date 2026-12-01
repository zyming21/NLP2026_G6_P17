"""Meaningful regression checks for the frozen answer-extraction rules."""

import unittest

from experiment_scoring import extract_answer, gold_answer, score_output, summarize_records, wilson_interval


class AnswerExtractionTests(unittest.TestCase):
    def test_last_number_can_be_a_distractor_and_is_flagged(self):
        result = score_output("Rosie can run a total of 50 miles in 7 hours.", "#### 50")
        self.assertEqual(result["pred_value"], 7)
        self.assertEqual(result["extract_method"], "last_number")
        self.assertTrue(result["used_fallback"])
        self.assertTrue(result["suspicious"])
        self.assertFalse(result["correct"])

    def test_last_explicit_declaration_wins_across_marker_types(self):
        result = extract_answer("#### 10\nThe answer is 20.\n答案是 30\nAnother number 99")
        self.assertEqual(result["pred_value"], 30)
        self.assertEqual(result["extract_method"], "explicit_chinese")
        self.assertFalse(result["used_fallback"])
        self.assertTrue(result["suspicious"])
        self.assertEqual(extract_answer("答案是 30\n#### 10")["pred_value"], 10)

    def test_explicit_answer_ignores_later_incidental_numbers(self):
        result = extract_answer("The answer is 50, over 7 hours.")
        self.assertEqual(result["pred_value"], 50)
        self.assertFalse(result["used_fallback"])

    def test_currency_thousands_and_unicode_minus(self):
        result = extract_answer("￥−1,234.50")
        self.assertEqual(result["pred_value"], -1234.5)
        self.assertEqual(result["extract_method"], "bare_number")
        self.assertEqual(extract_answer("1, 2")["pred_value"], 2)

    def test_plain_and_latex_fractions(self):
        for text in ("-3 / 4", r"\frac{-3}{4}", r"The answer is \dfrac{-3}{4}."):
            with self.subTest(text=text):
                self.assertTrue(score_output(text, "#### -0.75")["correct"])

    def test_latex_formatting_around_numeric_answers(self):
        self.assertEqual(extract_answer(r"The answer is \boxed{72}.")["pred_value"], 72)
        self.assertEqual(extract_answer(r"\(72\)")["extract_method"], "bare_number")
        self.assertEqual(extract_answer("The answer is **72**")["pred_value"], 72)

    def test_non_numeric_and_invalid_fraction_are_failures(self):
        for text in ("I cannot determine the answer.", "", None, "1/0", "1e999"):
            with self.subTest(text=text):
                result = score_output(text, "#### 72")
                self.assertTrue(result["parse_fail"])
                self.assertIsNone(result["pred_value"])
                self.assertFalse(result["correct"])

    def test_reference_and_absolute_tolerance(self):
        self.assertEqual(gold_answer("Calculation 12 * 6 = 72\n#### 72"), 72)
        self.assertTrue(score_output("0.33333", "#### 1/3")["correct"])
        self.assertFalse(score_output("1000000.5", "#### 1000000")["correct"])
        with self.assertRaises(ValueError):
            gold_answer("no numeric reference")


class SummaryTests(unittest.TestCase):
    def test_failures_remain_in_accuracy_denominator(self):
        records = [
            {"condition": "direct", **score_output("72", "#### 72"), "completion_tokens": 2, "latency_s": 0.2},
            {"condition": "direct", **score_output("unavailable", "#### 72"), "call_failed": True},
        ]
        summary = summarize_records(records)["conditions"]["direct"]
        self.assertEqual(summary["n"], 2)
        self.assertEqual(summary["accuracy"], 0.5)
        self.assertEqual(summary["parse_fail"], 1)
        self.assertEqual(summary["call_failed"], 1)
        self.assertEqual(summary["completion_tokens_observed_rows"], 1)
        self.assertEqual(summary["mean_completion_tokens"], 2)

    def test_two_stage_costs_are_not_implicitly_added_again(self):
        records = [{"condition": "two_stage", "correct": True, "completion_tokens": 110, "latency_s": 2.5}]
        summary = summarize_records(records)["conditions"]["two_stage"]
        self.assertEqual(summary["mean_completion_tokens"], 110)
        self.assertEqual(summary["mean_latency_s"], 2.5)

    def test_wilson_interval_for_all_right_and_all_wrong(self):
        self.assertIsNone(wilson_interval(0, 0))
        self.assertAlmostEqual(wilson_interval(0, 50)[0], 0)
        self.assertAlmostEqual(wilson_interval(50, 50)[1], 1)
        self.assertGreater(wilson_interval(25, 50)[0], 0)
        self.assertLess(wilson_interval(25, 50)[1], 1)


if __name__ == "__main__":
    unittest.main()
