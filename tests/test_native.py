"""Exercise the C executable with the archived frontend adapter as a differential oracle."""

from pathlib import Path
import json
import os
import subprocess
import tempfile
import unittest

from benchmarks.fusion.build import sources, SUITES
from benchmarks.native import ROOT, compiler
from benchmarks.tune import TRIALS
from ftlc_cuda.backend import translate
from ftlc_cuda.cli import frontend
from ftlc_cuda.nvptx import guarded_ptx
from ftlc_cuda.source import parse
from tests.test_extensions import PTX

EXAMPLES = ROOT / "examples"


def reference(text, arch="sm_89", **opts):
    kernels = parse(text)
    with tempfile.TemporaryDirectory() as tmp:
        ir = frontend(kernels, os.environ["FTLC"], Path(tmp))
    return translate(ir, kernels, arch, unroll=None, **opts)


@unittest.skipUnless(os.environ.get("FTLC"), "requires pinned frontend and a native build")
class DriverCase(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.dir = Path(work.name)
        self.src = self.dir / "test.cu"
        self.dest = self.dir / "result.ptx"

    def invoke(self, *args, ok=True, stdin=None):
        result = subprocess.run([compiler(), *args], input=stdin, text=True, capture_output=True, cwd=self.dir)
        if ok:
            self.assertEqual(result.returncode, 0, result.stderr)
        else:
            self.assertGreater(result.returncode, 0, result.stderr)
        return result


class Native(DriverCase):
    def build(self, *args, ok=True):
        return self.invoke(self.src, "--ptx", *args, "-o", self.dest, ok=ok)

    def test_every_entry_and_schedule(self):
        files = sorted(EXAMPLES.rglob("*.cu"))
        self.assertEqual(len(files), 20)
        for mode, jobs in ((False, "1"), (True, "4")):
            options = ["--cooperative"] if mode else []
            self.invoke("--batch", "-j", jobs, "--ptx", *options, *files, "-o", jobs)
            for path in files:
                expected = reference(path.read_text(), cooperative=mode)
                self.assertEqual((self.dir / jobs / path.with_suffix(".ptx").name).read_text(), expected, path.name)

    def test_chain_abi(self):
        for suite, chains in SUITES.items():
            text = sources(suite)["ftlc"].decode()
            self.src.write_text(text)
            requests = [name + "=" + ",".join(stages) for name, stages in chains.items()]
            flags = [arg for request in requests for arg in ("--fuse", request)]
            self.build("--cooperative", *flags)
            self.assertEqual(self.dest.read_text(), reference(text, cooperative=True, fusions=requests))

    def test_tuned_ir(self):
        profile = self.dir / "settings.json"
        for name in ("softmax", "matrix", "csr_spmv", "grid_stride"):
            source = (EXAMPLES / (name + ".cu")).read_text()
            self.src.write_text(source)
            for settings in TRIALS.values():
                profile.write_text(json.dumps(dict(arch="sm_89", schedules=settings)))
                self.build("--cooperative", "--tuning-profile", profile)
                self.assertEqual(self.dest.read_text(), reference(source, cooperative=True, tuning=settings))
        profile.write_text('{"arch":"sm_89","schedules":{"sparse_dot":{"group":12}}}')
        self.build("--cooperative", "--tuning-profile", profile, ok=False)
        profile.write_text('{"arch":"sm_89","arch":"sm_89","schedules":{}}')
        self.build("--cooperative", "--tuning-profile", profile, ok=False)
        profile.write_text('{"arch":"sm_90","schedules":{}}')
        self.build("--cooperative", "--tuning-profile", profile, ok=False)

    def test_typed_dispatch_and_near_misses(self):
        text = (EXAMPLES / "extra/columns.cu").read_text().replace("column_norm2", "squared")
        for change, selected in (("k * columns", True), ("k * rows", False)):
            current = text.replace("k * columns", change)
            self.src.write_text(current)
            log = self.build("--cooperative", "-v").stderr
            self.assertEqual("squared -> column_norm2" in log, selected)
            self.assertEqual(self.dest.read_text(), reference(current, cooperative=True))
        source = sources("normalized")["ftlc"].decode()
        for old, new in (("x[index[i]]", "x[index[i]+1]"), ("/ sum", "* sum"), ("x[start + i]", "x[i]")):
            self.src.write_text(source.replace(old, new))
            self.build("--fuse", "out=gather,relu,softmax", ok=False)

    def test_guarded_entries(self):
        self.src.write_text(PTX)
        self.build("--optimize-ptx", "--specialize-zero", "f.0")
        self.assertEqual(self.dest.read_text(), guarded_ptx(PTX, "sm_89", ["f.0"]))
        self.src.write_text(PTX.replace("[enabled]", "[enabled+4]"))
        self.build("--optimize-ptx", "--specialize-zero", "f.0", ok=False)
        self.src.write_bytes((EXAMPLES / "optional_bias.cu").read_bytes())
        self.build("--auto-specialize")
        self.assertIn("bra.uni generic;", self.dest.read_text())

    def test_atomic_failure_and_worker_recovery(self):
        self.dest.write_text("original")
        self.src.write_text("__global__ void nope(){asm(\"trap;\");}")
        self.build(ok=False)
        self.assertEqual(self.dest.read_text(), "original")
        target = self.dir / "results"
        valid = EXAMPLES / "saxpy.cu"
        self.invoke("--batch", "-j", "2", "--ptx", valid, self.src, "-o", target, ok=False)
        self.assertFalse(target.exists())
        good = self.dir / "строка 🖥.ptx"
        requests = [None, ["bad"], [str(self.src), str(self.dest)], [str(valid), str(good)]]
        result = self.invoke("--worker", "--ptx", ok=False,
                             stdin="".join(json.dumps(x) + "\n" for x in requests))
        self.assertEqual([json.loads(x)["ok"] for x in result.stdout.splitlines()], [False, False, False, True])
        self.assertEqual(good.read_text(), reference(valid.read_text()))
        self.assertEqual(self.dest.read_text(), "original")

    def test_reject_modified_frontend_tail(self):
        frontend = Path(os.environ["FTLC"])
        altered = self.dir / "changed"
        contents = bytearray(frontend.read_bytes())
        contents[-1] ^= 1
        altered.write_bytes(contents)
        self.src.write_bytes((EXAMPLES / "saxpy.cu").read_bytes())
        error = self.build("--ftlc", altered, ok=False)
        self.assertIn("expected the FTLC 0.4.26", error.stderr)
        self.assertFalse(self.dest.exists())

    def test_assembler_cache_identity(self):
        self.src.write_bytes((EXAMPLES / "saxpy.cu").read_bytes())
        tool = self.dir / "assembler"
        tool.write_text("#!/bin/sh\nprintf '\\177ELFfirst' > device.cubin\n")
        tool.chmod(0o700)
        options = (self.src, "--cache-dir", "objects", "--ptxas", tool, "-o", self.dest, "-v")
        self.assertIn("cache miss cubin", self.invoke(*options).stderr)
        self.assertIn("cache hit cubin", self.invoke(*options).stderr)
        tool.write_text(tool.read_text().replace("ELFfirst", "ELFsecond"))
        self.assertIn("cache miss cubin", self.invoke(*options).stderr)
        self.assertEqual(self.dest.read_bytes(), b"\x7fELFsecond")

    def test_cache_and_invalid_tool(self):
        self.src.write_bytes((EXAMPLES / "rows.cu").read_bytes())
        cache = self.dir / "cache"
        options = ["--cache-dir", cache, "--cooperative", "-v"]
        first = self.build(*options)
        self.assertIn("cache miss ir", first.stderr)
        original = self.dest.read_bytes()
        warm = self.build(*options, "--keep", "inspection")
        self.assertIn("cache hit ptx", warm.stderr)
        self.assertIn("row_norm2 -> row_norm", warm.stderr)
        self.assertEqual((self.dir / "inspection/device.ptx").read_bytes(), original)
        for stage in ("ir", "ptx"):
            entry, = [p for p in (cache / stage).iterdir() if not p.suffix]
            entry.write_bytes(b"broken")
            self.assertIn("cache miss " + stage, self.build(*options).stderr)
            self.assertEqual(self.dest.read_bytes(), original)
        changed = self.build(*options, "-arch=sm_90")
        self.assertIn("cache hit ir", changed.stderr)
        self.assertIn("cache miss ptx", changed.stderr)
        self.assertIn(".target sm_90", self.dest.read_text())
        self.build(*options, "--ftlc", self.src, ok=False)
        self.assertIn(".target sm_90", self.dest.read_text())
