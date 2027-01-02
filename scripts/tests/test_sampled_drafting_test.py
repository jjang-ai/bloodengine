#!/usr/bin/env python3
"""Host-only tests for the decision in scripts/sampled_drafting_test.py. No model or GPU."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sampled_drafting_test as t  # noqa: E402
from server_test import Failed  # noqa: E402


class Judge(unittest.TestCase):
    def test_a_build_with_the_fix_passes(self):
        self.assertIsNone(t.judge(greedy=91.0, sampled=84.0, ratio=t.DEFAULT_RATIO))  # ratio above the floor

    def test_a_build_without_the_fix_fails(self):
        reason = t.judge(greedy=90.0, sampled=63.6, ratio=t.DEFAULT_RATIO)  # ratio below the floor
        self.assertIn("0.71", reason)
        self.assertIn("0.85", reason)

    def test_the_limit_itself_passes(self):
        self.assertIsNone(t.judge(greedy=100.0, sampled=85.0, ratio=0.85))


class Median(unittest.TestCase):
    def test_one_slow_start_does_not_decide(self):
        self.assertEqual(t.median_tokens_per_second([(400, 4.0), (400, 40.0), (400, 4.4)]), 400 / 4.4)

    def test_no_samples_is_an_error(self):
        with self.assertRaises(Failed):
            t.median_tokens_per_second([])


if __name__ == "__main__":
    unittest.main()
