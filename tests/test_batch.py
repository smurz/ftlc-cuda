"""The batch driver must validate the tool once and publish complete directories."""

from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
import os
import subprocess
import sys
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

    def test_worker_errors_and_no_partial_publish(self):
        dest = self.root / "kept"
        dest.write_bytes(b"sentinel")
        errors = StringIO()
        commands = [json.dumps([str(self.root / "missing"), str(dest)]), '["bad"]']
        with patch.object(cli, "FTLC_SHA256", sha256(self.compiler.read_bytes()).hexdigest()), \
                patch("sys.stdin", StringIO("\n".join(commands))), redirect_stdout(errors):
            self.assertEqual(cli.main(["--worker", "--ftlc", str(self.compiler)]), 1)
        self.assertEqual([json.loads(line)["ok"] for line in errors.getvalue().splitlines()], [False, False])
        self.assertEqual(dest.read_bytes(), b"sentinel")

    @unittest.skipUnless(sys.platform == "linux", "Linux sendfile path")
    def test_copy_after_partial_transfer(self):
        sendfile = os.sendfile

        def interrupted(dst, src, offset, size):
            if os.lseek(src, 0, os.SEEK_CUR):
                raise OSError("copy stopped")
            return sendfile(dst, src, offset, 1)

        with patch("os.sendfile", side_effect=interrupted):
            copied = cli.stage(self.compiler, self.output)
        self.assertEqual(copied, sha256(self.compiler.read_bytes()).hexdigest())
        self.assertEqual(self.output.read_bytes(), self.compiler.read_bytes())

    def test_hash_covers_staged_tail(self):
        from ftlc_cuda.bootstrap import COPY_SIZE
        data = b"a" * (2 * COPY_SIZE) + b"end"
        self.compiler.write_bytes(data)
        self.assertEqual(cli.stage(self.compiler, self.output), sha256(data).hexdigest())
        self.assertEqual(self.output.read_bytes(), data)
        self.compiler.unlink()
        with self.assertRaises(FileNotFoundError):
            cli.stage(self.compiler, self.output)

    def test_job_count(self):
        for jobs in ("0", "-1"):
            self.reject("--jobs", "--jobs", jobs, "x.cu")
        with redirect_stderr(StringIO()) as error:
            self.assertNotEqual(cli.main(["x.cu", "-o", str(self.output), "-j", "2"]), 0)
        self.assertIn("--jobs", error.getvalue())

    def test_parallel_failure_joins_workers(self):
        from threading import Barrier

        # Neither task can finish until both have entered the compiler.
        rendezvous = Barrier(2, timeout=5)
        with patch.object(cli, "FTLC_SHA256", sha256(self.compiler.read_bytes()).hexdigest()):
            def compile_one(args, compiler):
                rendezvous.wait()
                if args.source.stem == "a":
                    raise ValueError("invalid kernel")
                args.output.write_bytes(compiler.read_bytes())

            with patch.object(cli, "compile_file", side_effect=compile_one):
                self.reject("a.cu: invalid kernel", "-j", "2", "a.cu", "b.cu")
        self.assertEqual(list(self.root.iterdir()), [self.compiler])

    @unittest.skipUnless(os.environ.get("FTLC"), "requires the pinned frontend")
    def test_parallel_batch_matches_serial(self):
        sources = [str(p) for p in sorted(EXAMPLES.rglob("*.cu"))]
        opts = ["--cooperative", "--ptx", "--batch", *sources]
        serial = self.root / "serial"
        self.assertEqual(cli.main([*opts, "-o", str(serial)]), 0)
        with patch.object(cli, "verified_compiler", wraps=cli.verified_compiler) as verify:
            self.assertEqual(cli.main([*opts, "-j", "4", "-o", str(self.output)]), 0)
            self.assertEqual(verify.call_count, 1)
        for name in sources:
            file = Path(name).stem + ".ptx"
            self.assertEqual((serial / file).read_bytes(), (self.output / file).read_bytes())

    def test_bad_environment_tool(self):
        env = dict(os.environ, FTLC=str(self.compiler), PYTHONPATH=str(EXAMPLES.parent / "tests/reference"))
        for data in (b"invalid", b""):
            self.compiler.write_bytes(data)
            proc = subprocess.run([sys.executable, "-B", "-m", "ftlc_cuda", str(EXAMPLES / "saxpy.cu"),
                                   "--ptx", "-o", str(self.output)], env=env, text=True, capture_output=True)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("expected the FTLC", proc.stderr)
            self.assertFalse(self.output.exists())

    @unittest.skipUnless(os.environ.get("FTLC"), "requires the pinned frontend")
    def test_worker_rereads_source(self):
        source = self.root / "edit.cu"
        result = self.root / "edit.ptx"
        reply = StringIO()

        def changes():
            for example in ("saxpy", "histogram"):
                source.write_bytes((EXAMPLES / (example + ".cu")).read_bytes())
                yield json.dumps([str(source), str(result)])
                self.assertIn(".entry " + example + "(", result.read_text())

        with patch.object(cli, "verified_compiler", wraps=cli.verified_compiler) as verify:
            with patch("sys.stdin", changes()), redirect_stdout(reply):
                self.assertEqual(cli.main(["--worker", "--ptx"]), 0)
            self.assertEqual(verify.call_count, 1)
        self.assertEqual([json.loads(line)["ok"] for line in reply.getvalue().splitlines()], [True, True])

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
