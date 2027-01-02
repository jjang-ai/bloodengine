"""scripts/contribute.py: which hardware label each Apple chip gets."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import contribute


def probe(chip: str) -> dict:
    """probe_machine() on a stand-in for a 16 GB Mac with this chip."""
    answers = {"machdep.cpu.brand_string": chip, "hw.memsize": str(16 * 1024**3)}
    with mock.patch.object(contribute.platform, "system", return_value="Darwin"), \
         mock.patch.object(contribute.platform, "machine", return_value="arm64"), \
         mock.patch.object(contribute, "run_cmd", side_effect=lambda cmd, timeout=20: (0, answers.get(cmd[-1], ""))):
        return contribute.probe_machine(Path("/nonexistent"))


class AppleChipLabels(unittest.TestCase):
    def check(self, chips: list[str], hardware_class: str, label: str) -> None:
        for chip in chips:
            with self.subTest(chip=chip):
                info = probe(chip)
                self.assertEqual((info["hardware_class"], info["hw_label"]), (hardware_class, label))

    def test_m5_and_m6_share_a_label(self) -> None:
        self.check(["Apple M5", "Apple M5 Max", "Apple M6", "Apple M6 Pro"], "apple-m5", "hw:m5")

    def test_older_chips_keep_theirs(self) -> None:
        self.check(["Apple M4", "Apple M4 Pro"], "apple-m4", "hw:m4")
        self.check(["Apple M1", "Apple M2 Pro", "Apple M3 Ultra"], "apple-m1-m3", "hw:m1-m3")


if __name__ == "__main__":
    unittest.main()
