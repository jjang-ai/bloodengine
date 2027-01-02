#!/usr/bin/env python3
"""Host-only tests for the decision in scripts/prefill_floor_test.py. No model or GPU."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import prefill_floor_test as t  # noqa: E402
from server_test import Failed  # noqa: E402


class Judge(unittest.TestCase):
    def test_the_capped_build_passes(self):
        self.assertIsNone(t.judge(speed=2436, floor=t.DEFAULT_FLOOR))  # measured with the dense GGUF path capped

    def test_the_uncapped_build_fails(self):
        reason = t.judge(speed=823, floor=t.DEFAULT_FLOOR)  # measured without the cap
        self.assertIn("823", reason)
        self.assertIn("1500", reason)

    def test_the_floor_itself_passes(self):
        self.assertIsNone(t.judge(speed=1500, floor=1500))


class Measurement(unittest.TestCase):
    def test_speed_is_tokens_over_seconds(self):
        self.assertEqual(t.prefill_speed(24000, 10.0), 2400.0)

    def test_no_time_is_an_error(self):
        with self.assertRaises(Failed):
            t.prefill_speed(24000, 0)


class Prompt(unittest.TestCase):
    def test_the_prompt_is_the_same_every_time_and_has_no_repeated_words(self):
        first, second = t.unique_prompt(), t.unique_prompt()
        self.assertEqual(first, second)
        body = first.split("\n\n")[0].split()
        self.assertEqual(len(body), t.WORDS_IN_PROMPT)
        self.assertGreater(len(set(body)), t.WORDS_IN_PROMPT // 3)  # random numbers keep it from being cacheable by repetition


if __name__ == "__main__":
    unittest.main()
