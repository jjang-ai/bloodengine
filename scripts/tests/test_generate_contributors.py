#!/usr/bin/env python3
"""Unit tests for scripts/generate_contributors.py."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import generate_contributors as gc


class TestGenerateContributors(unittest.TestCase):
    def test_excludes_coowners_and_deduplicates_across_releases(self):
        releases = [
            {"tag_name": "v0.1.0-beta.1", "name": "v0.1.0-beta.1", "published_at": "2027-01-01T22:00:00Z", "draft": False, "prerelease": True},
            {"tag_name": "v0.2.0", "name": "v0.2.0", "published_at": "2027-01-10T22:00:00Z", "draft": False, "prerelease": False},
        ]
        prs = [
            {"number": 1, "state": "closed", "merged_at": "2027-01-01T10:00:00Z", "title": "metal: fast nax", "user": {"login": "jjang-ai"}, "labels": []},
            {"number": 2, "state": "closed", "merged_at": "2027-01-01T11:00:00Z", "title": "spark: graph fix", "user": {"login": "Blackwellboy"}, "labels": []},
            {"number": 3, "state": "closed", "merged_at": "2027-01-01T12:00:00Z", "title": "feat(vulkan): load Q8_0 GGUF", "user": {"login": "alice"}, "labels": []},
            {"number": 4, "state": "closed", "merged_at": "2027-01-05T12:00:00Z", "title": "feat(vulkan): load Q4_K_M GGUF on RX 7900 XTX", "user": {"login": "alice"}, "labels": []},
            {"number": 5, "state": "closed", "merged_at": "2027-01-06T12:00:00Z", "title": "bump deps", "user": {"login": "dependabot[bot]"}, "labels": []},
        ]
        issues = [
            {"number": 10, "state": "open", "created_at": "2027-01-04T12:00:00Z", "title": "V9: Galaxy S23 Ultra (Adreno 740), Android 16", "user": {"login": "bob"}, "labels": []},
            {"number": 11, "state": "open", "created_at": "2027-01-07T12:00:00Z", "title": "V3 / V9: Intel Arc 140T Linux", "user": {"login": "carol"}, "labels": [{"name": "hw:intel"}]},
            {"number": 12, "state": "open", "created_at": "2027-01-07T12:00:00Z", "title": "A3: M4 Max and M5 Max verification", "user": {"login": "dave"}, "labels": []},
        ]
        data = gc.build_contributors_data("jjang-ai/bloodengine", releases, prs, issues, {})
        logins = [c["login"] for c in data["contributors"]]
        self.assertNotIn("jjang-ai", logins)
        self.assertNotIn("Blackwellboy", logins)
        self.assertNotIn("dependabot[bot]", logins)
        self.assertEqual(set(logins), {"alice", "bob", "carol", "dave"})

        alice = next(c for c in data["contributors"] if c["login"] == "alice")
        self.assertEqual(alice["pr_count"], 2)
        self.assertEqual(alice["total_contributions"], 2)
        self.assertEqual(alice["releases"], ["v0.1.0-beta.1", "v0.2.0"])
        self.assertIn("vulkan", alice["categories"])
        self.assertIn("amd", alice["categories"])
        self.assertIn("AMD RX 7900 XTX", alice["hardware_chips"])

        bob = next(c for c in data["contributors"] if c["login"] == "bob")
        self.assertIn("android", bob["categories"])
        self.assertIn("vulkan", bob["categories"])
        self.assertIn("Galaxy S23 Ultra (Adreno 740)", bob["hardware_chips"])

        carol = next(c for c in data["contributors"] if c["login"] == "carol")
        self.assertIn("intel", carol["categories"])
        self.assertIn("Intel Arc 140T", carol["hardware_chips"])

        dave = next(c for c in data["contributors"] if c["login"] == "dave")
        self.assertIn("apple-m4", dave["categories"])
        self.assertIn("apple-m5", dave["categories"])

    def test_rtx_5060_direct_committers_and_offline_avatar_cache(self):
        import tempfile

        releases = [
            {"tag_name": "v0.1.0-beta.2", "name": "v0.1.0-beta.2", "published_at": "2027-01-02T00:00:00Z", "draft": False, "prerelease": True},
        ]
        issues = [
            {"number": 261, "state": "open", "created_at": "2027-01-01T12:00:00Z", "title": "RTX 5060 8 GB, Debian 13 — Qwen3-4B Q4_K_M benchmark", "user": {"login": "clara"}, "labels": []},
            {"number": 262, "state": "open", "created_at": "2027-01-01T13:00:00Z", "title": "RTX 5060 Ti 16 GB benchmark", "user": {"login": "ed"}, "labels": []},
        ]
        repo_contribs = [
            {"login": "jjang-ai", "contributions": 900, "type": "User"},
            {"login": "Blackwellboy", "contributions": 400, "type": "User"},
            {"login": "direct-dev", "contributions": 3, "type": "User"},
        ]
        data = gc.build_contributors_data(
            "jjang-ai/bloodengine",
            releases,
            [],
            issues,
            {},
            repo_contributors=repo_contribs,
        )
        logins = {c["login"] for c in data["contributors"]}
        self.assertEqual(logins, {"clara", "ed", "direct-dev"})

        clara = next(c for c in data["contributors"] if c["login"] == "clara")
        self.assertEqual(clara["hardware_chips"], ["RTX 5060"])
        self.assertIn("blackwell", clara["categories"])

        ed = next(c for c in data["contributors"] if c["login"] == "ed")
        self.assertEqual(ed["hardware_chips"], ["RTX 5060 Ti"])

        with tempfile.TemporaryDirectory() as td:
            av_dir = Path(td)
            gc.cache_contributor_avatars(data, av_dir, offline=True)
            for c in data["contributors"]:
                self.assertTrue(c["avatar_url"].startswith("/assets/avatars/"))
                fname = c["avatar_url"].rsplit("/", 1)[-1]
                self.assertTrue((av_dir / fname).is_file())

    def test_dynamic_future_devices_classified_automatically(self):
        releases = [
            {"tag_name": "v0.2.0", "name": "v0.2.0", "published_at": "2027-02-01T00:00:00Z", "draft": False, "prerelease": False},
        ]
        issues = [
            {"number": 301, "state": "open", "created_at": "2027-01-15T12:00:00Z", "title": "V9: AMD RX 9070 XT and Radeon 890M Vulkan benchmark", "user": {"login": "dev1"}, "labels": []},
            {"number": 302, "state": "open", "created_at": "2027-01-16T12:00:00Z", "title": "Intel Arc B580 Linux Vulkan report", "user": {"login": "dev2"}, "labels": []},
            {"number": 303, "state": "open", "created_at": "2027-01-17T12:00:00Z", "title": "Pixel 9 Pro (Mali-G715) Android Termux run", "user": {"login": "dev3"}, "labels": []},
            {"number": 304, "state": "open", "created_at": "2027-01-18T12:00:00Z", "title": "MacBook Air M4 24GB server smoke test", "user": {"login": "dev4"}, "labels": []},
            {"number": 305, "state": "open", "created_at": "2027-01-19T12:00:00Z", "title": "RTX 4070 Ti Super Linux Vulkan benchmark", "user": {"login": "dev5"}, "labels": []},
        ]
        data = gc.build_contributors_data("jjang-ai/bloodengine", releases, [], issues, {})
        by_login = {c["login"]: c for c in data["contributors"]}
        self.assertEqual(set(by_login.keys()), {"dev1", "dev2", "dev3", "dev4", "dev5"})
        self.assertIn("AMD RX 9070 XT", by_login["dev1"]["hardware_chips"])
        self.assertIn("AMD Radeon 890M", by_login["dev1"]["hardware_chips"])
        self.assertIn("Intel Arc B580", by_login["dev2"]["hardware_chips"])
        self.assertIn("intel", by_login["dev2"]["categories"])
        self.assertIn("Google Pixel 9 Pro", by_login["dev3"]["hardware_chips"])
        self.assertIn("android", by_login["dev3"]["categories"])
        self.assertIn("Apple M4", by_login["dev4"]["hardware_chips"])
        self.assertIn("apple-m4", by_login["dev4"]["categories"])
        self.assertIn("RTX 4070 Ti Super", by_login["dev5"]["hardware_chips"])
        self.assertIn("ampere-nvidia", by_login["dev5"]["categories"])


if __name__ == "__main__":
    unittest.main()
