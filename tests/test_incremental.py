"""Cache isolation and schedule policy checks independent of GPU hardware."""

from contextlib import redirect_stderr
import io
import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from benchmarks.tune import pick, TRIALS
from ftlc_cuda import cli
from ftlc_cuda.tuning import read_profile, validate

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class TuningTests(unittest.TestCase):
    def test_reject_bad_profiles(self):
        for settings in TRIALS.values():
            self.assertEqual(validate(dict(arch="sm_89", schedules=settings), "sm_89"), settings)
        for settings in (None, {"bogus": {}}, {"matvec": {}}, {"matmul": {"depth": True}},
                         {"strided_sum": {"depth": 12}}, {"normalize_exp": {"group": 32}},
                         {"sparse_dot": {"unroll": 5}}, {"matvec": {"fragments": 3.0}}):
            with self.assertRaises(ValueError):
                validate(dict(arch="sm_89", schedules=settings), "sm_89")
        with self.assertRaises(ValueError):
            validate(dict(arch="sm_89", schedules={}), "sm_90")
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "profile"
            src.write_text('{"arch":"sm_89","schedules":{},"schedules":{}}')
            with self.assertRaises(ValueError):
                read_profile(src, "sm_89")

    def test_holdout_is_not_a_second_search(self):
        scores = {"best": [[1.2], [0.95]], "other": [[1.15], [1.3]]}
        self.assertEqual(pick(scores), "default")
        scores["best"][1] = [1.04]
        self.assertEqual(pick(scores), "best")
        for bad in (0, -1, math.nan, math.inf, 0.95, 0.92):
            self.assertEqual(pick({"bad": [[bad, 2], [1.3, 1.3]]}), "default")


@unittest.skipUnless(os.environ.get("FTLC"), "requires the pinned frontend")
class IncrementalTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.src = self.dir / "kernel.cu"
        self.src.write_bytes((EXAMPLES / "softmax.cu").read_bytes())
        self.cache = self.dir / "cache"
        self.dest = self.dir / "output"

    def build(self, *options, ok=True):
        log = io.StringIO()
        with redirect_stderr(log):
            status = cli.main([str(self.src), "--cache-dir", str(self.cache), "-v",
                               "-o", str(self.dest), "--cooperative", *options])
        self.assertEqual(status, int(not ok), log.getvalue())
        return log.getvalue()

    def test_reuse_and_invalidate(self):
        profile = self.dir / "schedule"
        profile.write_text(json.dumps(dict(arch="sm_89", schedules=TRIALS["wide"])))
        self.build("--ptx")
        original = self.dest.read_bytes()
        with patch("subprocess.Popen", side_effect=AssertionError("ran external command")):
            log = self.build("--ptx", "--keep", str(self.dir / "keep"))
            self.assertIn("cache hit ir", log)
            self.assertIn("cache hit ptx", log)
            self.assertIn("softmax -> normalize_exp", log)
            self.assertEqual((self.dir / "keep/device.ptx").read_bytes(), original)
            self.assertIn("cache miss ptx", self.build("--ptx", "--tuning-profile", str(profile)))
            self.assertNotEqual(self.dest.read_bytes(), original)
            self.assertIn("cache miss ptx", self.build("--ptx", "-arch=sm_86"))
            self.assertIn("cache miss ptx", self.build("--ptx", "--unroll", "1"))
        self.src.write_text(self.src.read_text().replace("float sum = 0.0f", "float sum = 1.0f"))
        self.assertIn("cache miss ir", self.build("--ptx"))
        self.assertNotEqual(original, self.dest.read_bytes())

    def test_corruption_and_fail_closed(self):
        self.build("--ptx")
        original = self.dest.read_bytes()
        for stage in ("ir", "ptx"):
            entry, = (self.cache / stage).iterdir()
            entry.write_bytes(b"torn")
            self.assertIn("cache miss " + stage, self.build("--ptx"))
            self.assertEqual(self.dest.read_bytes(), original)
        self.build("--ptx", "--ftlc", str(self.src), ok=False)
        self.build("--fallback-nvcc", ok=False)
        self.assertEqual(self.dest.read_bytes(), original)

    def test_assembler_identity_and_hits(self):
        tool = self.dir / "assembler"
        tool.write_text("#!/bin/sh\nprintf '\\177ELFtest' > device.cubin\n")
        tool.chmod(0o700)
        flags = ("--ptxas", str(tool))
        self.assertIn("cache miss cubin", self.build(*flags))
        with patch("subprocess.Popen", side_effect=AssertionError("reran build")):
            self.assertIn("cache hit cubin", self.build(*flags))
        tool.write_text(tool.read_text().replace("ELFtest", "ELFchanged"))
        self.assertIn("cache miss cubin", self.build(*flags))
        self.assertEqual(self.dest.read_bytes(), b"\x7fELFchanged")
