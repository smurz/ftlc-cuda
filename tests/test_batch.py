"""The batch driver must validate the tool once and publish complete directories."""

from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ftlc_cuda import cli
from tools.time_compile import file_summary

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class BatchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / "result"
        self.compiler = self.root / "bad-compiler"
        self.compiler.write_bytes(b"invalid")
        self.options = ["--batch", "-o", str(self.output), "--ftlc", str(self.compiler)]

    def reject(self, message, *args):
        errors = StringIO()
        with redirect_stderr(errors):
            self.assertNotEqual(cli.main([*self.options, *args]), 0)
        self.assertIn(message, errors.getvalue())

    def test_single_file_timing_totals(self):
        rows = {"a": [{"ftlc": 1, "nvcc": 4}, {"ftlc": 2, "nvcc": 6}],
                "b": [{"ftlc": 3, "nvcc": 4}, {"ftlc": 3, "nvcc": 9}]}
        with redirect_stdout(StringIO()):
            summary = file_summary(rows)
        self.assertEqual(summary["median_ms"], {"ftlc": 4.5, "nvcc": 11.5})
        self.assertEqual(summary["paired_total"], 2.5)

    def test_duplicate(self):
        self.reject("duplicate output", "x/a.cu", "y/a.cu")
        self.assertFalse(self.output.exists())

    def test_preserve_directory(self):
        self.output.mkdir()
        sentinel = self.output / "x.cubin"
        sentinel.write_bytes(b"existing")
        self.reject("must be new", "x.cu")
        self.assertEqual(sentinel.read_bytes(), b"existing")

    def test_check_before_fallback(self):
        self.reject("expected the FTLC", "--fallback-nvcc", "x.cu")
        self.assertFalse(self.output.exists())

    def test_no_partial_publish(self):
        def compile_one(args, compiler):
            if args.source.stem == "a":
                args.output.write_bytes(b"first")
            else:
                raise ValueError("bad kernel")

        with patch.object(cli, "FTLC_SHA256", sha256(self.compiler.read_bytes()).hexdigest()), \
                patch.object(cli, "compile_file", side_effect=compile_one):
            self.reject("b.cu: bad kernel", "a.cu", "b.cu")
        self.assertFalse(self.output.exists())

    @unittest.skipUnless(os.environ.get("FTLC"), "requires the pinned frontend")
    def test_reuse_verified_tool(self):
        sources = [str(EXAMPLES / name) for name in ("saxpy.cu", "histogram.cu")]
        common = ["--cooperative", "--ptx"]
        with patch.object(cli, "verified_compiler", wraps=cli.verified_compiler) as verify:
            self.assertEqual(cli.main([*common, "--batch", *sources, "-o", str(self.output)]), 0)
            self.assertEqual(verify.call_count, 1)
        for name in sources:
            single = self.root / (Path(name).stem + ".ptx")
            self.assertEqual(cli.main([name, *common, "-o", str(single)]), 0)
            self.assertEqual(single.read_bytes(), (self.output / single.name).read_bytes())
