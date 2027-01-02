#!/usr/bin/env python3
"""Host-only tests for the comparison in scripts/expert_cache_test.py. No model or GPU."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import expert_cache_test as t  # noqa: E402


class FirstDifference(unittest.TestCase):
    def test_the_same_text_passes(self):
        self.assertIsNone(t.first_difference("one two", "one two"))

    def test_another_word_is_found_where_it_starts(self):
        self.assertIn("character 4", t.first_difference("one two", "one six"))

    def test_a_shorter_answer_is_a_difference(self):
        self.assertIn("character 3", t.first_difference("one two", "one"))
        self.assertIn("character 3", t.first_difference("one", "one two"))


if __name__ == "__main__":
    unittest.main()
