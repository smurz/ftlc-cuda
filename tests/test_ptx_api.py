"""Exercise both assembler selections without a GPU, including the static SDK when present."""

import json

from tests.test_native import DriverCase, EXAMPLES, PTX


class Assembler(DriverCase):
    def setUp(self):
        super().setUp()
        self.api = "NVIDIA PTX Compiler API" in self.invoke("--version").stdout
        self.src.write_bytes((EXAMPLES / "saxpy.cu").read_bytes())
        self.flags = (self.src, "-o", self.dest)
        self.tool = self.dir / "assembler"
        self.tool.write_text("#!/bin/sh\nprintf '\\177ELFexternal' > device.cubin\n")
        self.tool.chmod(0o700)

    def require_api(self):
        if not self.api:
            self.skipTest("requires make api")

    def test_selection(self):
        for options in [("--assembler", "unknown"), ("--assembler", "api", "--ptxas", self.tool),
                        ("--assembler", "api", "--assembler", "ptxas")]:
            self.invoke(*self.flags, *options, ok=False)
        if not self.api:
            error = self.invoke(*self.flags, "--assembler", "api", ok=False)
            self.assertIn("make api", error.stderr)
        self.assertFalse(self.dest.exists())
        self.invoke(*self.flags, "--ptxas", self.tool)
        self.assertEqual(self.dest.read_bytes(), b"\x7fELFexternal")

    def test_default_api_cache_and_explicit_external_tool(self):
        self.require_api()
        args = (*self.flags, "--cache-dir", "objects", "-v")
        self.assertIn("cache miss cubin", self.invoke(*args, "--keep", "stages").stderr)
        image = self.dest.read_bytes()
        self.assertTrue(image.startswith(b"\x7fELF"))
        self.invoke(*self.flags, "--ptx")
        self.assertEqual(self.dest.read_bytes(), (self.dir / "stages/device.ptx").read_bytes())
        self.assertIn("cache hit cubin", self.invoke(*args, "--assembler", "api").stderr)
        self.assertEqual(self.dest.read_bytes(), image)
        self.assertIn("cache miss cubin", self.invoke(*args, "--assembler", "ptxas", "--ptxas", self.tool).stderr)
        self.assertEqual(self.dest.read_bytes(), b"\x7fELFexternal")
        (cached,) = [f for f in (self.dir / "objects/cubin").iterdir() if f.read_bytes() == image]
        cached.write_bytes(image[:-1])
        self.assertIn("cache miss cubin", self.invoke(*args).stderr)
        self.assertEqual(self.dest.read_bytes(), image)

    def test_assembly_error_leaves_existing_output(self):
        self.require_api()
        self.src.write_text(PTX.replace("ret;", "bad_instruction;\nret;"))
        self.dest.write_bytes(b"original")
        error = self.invoke(*self.flags, "--optimize-ptx", "--specialize-zero", "f.0", ok=False)
        self.assertIn("PTX Compiler API failed", error.stderr)
        self.assertIn("bad_instruction", error.stderr)
        self.assertEqual(self.dest.read_bytes(), b"original")

    def test_worker_recovers_and_parallel_publication_is_atomic(self):
        self.require_api()
        other = self.dir / "other.cu"
        other.write_text("invalid")
        paths = [[self.src.name, name] for name in ("one", "two")]
        paths.insert(1, [other.name, "bad"])
        result = self.invoke("--worker", stdin="".join(json.dumps(p) + "\n" for p in paths), ok=False)
        self.assertEqual([json.loads(line)["ok"] for line in result.stdout.splitlines()], [True, False, True])
        self.assertFalse((self.dir / "bad").exists())
        self.assertEqual((self.dir / "one").read_bytes(), (self.dir / "two").read_bytes())
        args = ("--batch", "-j", "4", "-o", "batch", self.src, other, EXAMPLES / "rows.cu")
        self.invoke(*args, ok=False)
        self.assertFalse((self.dir / "batch").exists())
        other.write_bytes(self.src.read_bytes())
        self.invoke(*args)
        for stem in ("test", "other"):
            self.assertEqual((self.dir / "one").read_bytes(), (self.dir / f"batch/{stem}.cubin").read_bytes())

    def test_shared_frontend_respects_file_boundaries(self):
        self.require_api()
        duplicate = self.dir / "duplicate.cu"
        duplicate.write_text("__global__ void saxpy(int *x) { x[0] = 1; }")
        inputs = (self.src, duplicate, EXAMPLES / "rows.cu", EXAMPLES / "matrix.cu", EXAMPLES / "record_math.cu")
        args = ("--batch", "-j", "4", "--cooperative", "-v", *inputs)
        batch = self.invoke(*args, "-o", "images")
        self.assertIn("shared frontend 2 files, 4 entries", batch.stderr)
        for source in inputs:
            self.invoke("--cooperative", source, "-o", self.dest)
            self.assertEqual(self.dest.read_bytes(), (self.dir / "images" / (source.stem + ".cubin")).read_bytes())
        cached = self.invoke(*args, "--cache-dir", "cache", "-o", "cached")
        self.assertNotIn("shared frontend", cached.stderr)
        for original in (self.dir / "images").iterdir():
            self.assertEqual(original.read_bytes(), (self.dir / "cached" / original.name).read_bytes())
