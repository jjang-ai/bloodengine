#!/usr/bin/env python3
# Licensed under the MIT License.
"""Check AMD LLVM kernel resource remarks for scratch, stack, and spills."""

import argparse
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest


PASS_NAME = "kernel-resource-usage"
REMARK = re.compile(r"(?:.*:[0-9]+:[0-9]+: )?remark: (.*)")
SUFFIX = f" [-Rpass-analysis={PASS_NAME}]"
FIELDS = (
    ("SGPRs", "SGPRs"),
    ("VGPRs", "VGPRs"),
    ("AGPRs", "AGPRs"),
    ("ScratchSize [bytes/lane]", "Scratch"),
    ("Dynamic Stack", "DynStack"),
    ("Occupancy [waves/SIMD]", "Occ"),
    ("SGPRs Spill", "SGPRSpill"),
    ("VGPRs Spill", "VGPRSpill"),
    ("LDS Size [bytes/block]", "LDS"),
)


def parse_kernels(stderr):
    kernels = []
    kernel = None
    for line in stderr.splitlines():
        remark = REMARK.fullmatch(line.removesuffix(SUFFIX))
        if remark is None:
            continue
        message = remark[1]
        name = re.fullmatch(r"Function Name: (\S+)", message)
        if name:
            if kernel is not None:
                raise ValueError(f"incomplete resource remarks for {kernel['Name']}")
            kernel = {"Name": name[1]}
        elif kernel is not None:
            field, column = FIELDS[len(kernel) - 1]
            pattern = r"True|False" if column == "DynStack" else r"[0-9]+"
            value = re.fullmatch(r"    " + re.escape(field) + r": (" + pattern + r")", message)
            if value is None:
                raise ValueError(f"expected {field} resource remark for {kernel['Name']}")
            kernel[column] = value[1] == "True" if column == "DynStack" else int(value[1])
            if len(kernel) == len(FIELDS) + 1:
                kernels.append(kernel)
                kernel = None
    if kernel is not None:
        raise ValueError(f"incomplete resource remarks for {kernel['Name']}")
    return kernels


def violations(kernel, max_lds):
    failures = [
        f"{column}={kernel[column]}"
        for column in ("Scratch", "DynStack", "SGPRSpill", "VGPRSpill")
        if kernel[column]
    ]
    if max_lds is not None and kernel["LDS"] > max_lds:
        failures.append(f"LDS={kernel['LDS']} exceeds {max_lds} bytes/block")
    return failures


def print_table(kernels):
    headers = ("Name", *(column for _, column in FIELDS))
    rows = [headers, *(tuple(str(kernel[column]) for column in headers) for kernel in kernels)]
    widths = [max(map(len, column)) for column in zip(*rows)]
    for name, *values in rows:
        print("  ".join([name.ljust(widths[0]), *(
            value.rjust(width) for value, width in zip(values, widths[1:])
        )]))


class CheckerTests(unittest.TestCase):
    LOG = """remark: Function Name: example [-Rpass-analysis=kernel-resource-usage]
remark:     SGPRs: 17
remark:     VGPRs: 14
remark:     AGPRs: 0
remark:     ScratchSize [bytes/lane]: 0
remark:     Dynamic Stack: False
remark:     Occupancy [waves/SIMD]: 8
remark:     SGPRs Spill: 0
remark:     VGPRs Spill: 0
remark:     LDS Size [bytes/block]: 0"""

    def test_passing_formats(self):
        located = "\n".join(
            f"example.hip:21:1: {line.removesuffix(SUFFIX)}{SUFFIX}"
            for line in self.LOG.replace("Name: example", "Name: second").splitlines()
        )
        kernels = parse_kernels(self.LOG + "\n" + located)
        self.assertEqual([kernel["Name"] for kernel in kernels], ["example", "second"])
        for kernel in kernels:
            self.assertEqual(violations(kernel, 0), [])
            self.assertEqual(kernel["SGPRs"], 17)
            self.assertEqual(kernel["VGPRs"], 14)
            self.assertEqual(kernel["Occ"], 8)

    def test_failures(self):
        for field, column in (FIELDS[i] for i in (3, 4, 6, 7, 8)):
            with self.subTest(field=field):
                old, new = ("False", "True") if column == "DynStack" else ("0", "16")
                kernel, = parse_kernels(self.LOG.replace(f"{field}: {old}", f"{field}: {new}"))
                self.assertEqual(len(violations(kernel, 0)), 1)
                self.assertEqual(bool(violations(kernel, None)), column != "LDS")
                if column == "LDS":
                    self.assertEqual(violations(kernel, 16), [])

    def test_missing_and_incomplete_remarks(self):
        self.assertEqual(parse_kernels("warning: no resource remarks"), [])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            parse_kernels(self.LOG.rsplit("\n", 1)[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hipcc", default="hipcc", metavar="PATH")
    parser.add_argument("--arch", default="gfx90a")
    parser.add_argument("--max-lds", type=int, metavar="BYTES")
    parser.add_argument("-I", "--include", action="append", default=[], metavar="DIR")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("files", nargs="*", type=Path, metavar="SOURCE.hip")
    args = parser.parse_args()
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(CheckerTests)
        return int(not unittest.TextTestRunner().run(suite).wasSuccessful())
    if not args.files or any(src.suffix != ".hip" for src in args.files):
        parser.error("provide one or more .hip source files")

    includes = [part for directory in args.include for part in ("-I", directory)]
    failed = False
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_obj = str(Path(tmp_dir) / "kernel.o")
        for src in args.files:
            command = [
                args.hipcc, "-x", "hip", "-O3", "-Wall", "-Wextra", "-Werror",
                f"--offload-arch={args.arch}", f"-Rpass-analysis={PASS_NAME}",
                *includes, "-c", str(src), "-o", tmp_obj,
            ]
            try:
                result = subprocess.run(command, capture_output=True, text=True, errors="replace")
            except OSError as error:
                print(f"{src}: {error}", file=sys.stderr)
                return 1
            if result.returncode:
                print(f"{src}: hipcc exited with status {result.returncode}", file=sys.stderr)
                if result.stderr:
                    print(result.stderr, end="" if result.stderr.endswith("\n") else "\n", file=sys.stderr)
                failed = True
                continue
            try:
                kernels = parse_kernels(result.stderr)
                if not kernels:
                    raise ValueError("no kernel resource remarks found")
            except ValueError as error:
                print(f"{src}: {error}", file=sys.stderr)
                failed = True
                continue
            print(src)
            print_table(kernels)
            for kernel in kernels:
                failures = violations(kernel, args.max_lds)
                if failures:
                    print(f"{src}: {kernel['Name']}: {', '.join(failures)}", file=sys.stderr)
                    failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
