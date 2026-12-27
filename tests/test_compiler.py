"""No compiler installation is needed for this suite."""

from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
import tempfile
import unittest

from ftlc_cuda.backend import translate
from ftlc_cuda.cli import main
from ftlc_cuda.intrinsics import f32
from ftlc_cuda.ir import KernelBody, parse_blocks
from ftlc_cuda.optimize import optimize
from ftlc_cuda.source import adapt, parse

SOURCE = '__global__ void scale(float* data, unsigned n) { data[threadIdx.x] = 0; }'
IR = """func scale(i64, i32, i32) -> void {
b0:
  %0:i64 = Arg #0
  %1:i32 = Arg #1
  %2:i32 = Arg #2
  %3:i32 = Ult %2, %1
  CondBr %3, b1, b2
b1:
  %4:i64 = ZExt %2
  %5:i64 = Shl %4, 2
  %6:i64 = Add %0, %5
  Store.f32!t4 %6, 0
  Br b2
b2:
  Ret
}
"""


class SourceTests(unittest.TestCase):
    def test_multiple_entries(self):
        kernels = parse('#include <stdint.h>\n// } comment\n' + SOURCE +
                        '\nextern "C" __global__ void second(const int *p, double a) { /* { */ }')
        self.assertEqual([k.signature for k in kernels], ["scale(i64, i32, i32) -> void",
                                                          "second(i64, f64) -> void"])
        cpp = adapt(kernels)
        self.assertNotIn("threadIdx.x", cpp)
        self.assertIn("unsigned ftlc_tid_x", cpp)
        self.assertIn("second((const int *)argv[0], *(double*)argv[1])", cpp)

    def test_builtin_deduplication(self):
        kernel, = parse("__global__ void k(int *p) { p[threadIdx . z] = gridDim.z + threadIdx.z; }")
        self.assertEqual([p.builtin for p in kernel.inputs], ["", "tid.z", "nctaid.z"])

    def test_invalid_source(self):
        for text in ("", SOURCE + SOURCE, SOURCE + " trailing", SOURCE[:-1],
                     "#define N 2\n" + SOURCE, SOURCE.replace("float*", "Unknown*"),
                     SOURCE.replace("float*", "float**"), SOURCE.replace("unsigned n", "int data"),
                     SOURCE.replace("threadIdx.x", "threadIdx.w"),
                     SOURCE.replace("threadIdx.x", "blockIdx"),
                     SOURCE.replace("data[", "__shared__ int a; data["),
                     SOURCE.replace("data[", "__syncthreads(); data[")):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse(text)


class BackendTests(unittest.TestCase):
    def test_abi(self):
        ptx = translate(IR, parse(SOURCE), "sm_89")
        self.assertIn(".visible .entry scale(.param .u64 p0, .param .u32 p1)", ptx)
        self.assertIn("mov.u32 %v2, %tid.x;", ptx)
        self.assertIn("mul.wide.u32 %v5, %v2, 4;", ptx)
        self.assertNotIn("setp.ne.u32 %cond, %v3", ptx)
        self.assertIn("shl.b64", translate(IR, parse(SOURCE), "sm_86", False))

    def test_reject_inconsistent_ir(self):
        for text in ("", IR.replace("i64, i32", "i32, i32"), IR.replace("#1", "#11"),
                     IR.replace("Arg #1", "Foo #1"), IR.replace("b2:", "b1:"),
                     IR.replace("Br b2", "Br b9"), IR.replace("  Ret", ""),
                     IR.replace("Ult %2, %1", "Ult %2, %0")):
            with self.subTest(text=text), self.assertRaises(ValueError):
                translate(text, parse(SOURCE), "sm_89")

    def test_phi_parallel_copy(self):
        body = KernelBody(parse_blocks("""b0:
  Br b1
b1:
  %1:i32 = Phi [b0: 2], [b1: %2]
  %2:i32 = Phi [b0: 3], [b1: %1]
  Br b1"""), ())
        self.assertEqual(list(body.edge("b1", "b1")), [
            "mov.u32 %copy2, %v2;", "mov.u32 %copy1, %v1;",
            "mov.u32 %v1, %copy2;", "mov.u32 %v2, %copy1;", "bra b1;"])
        with self.assertRaises(ValueError):
            KernelBody(parse_blocks("b0:\n  Br b1\nb1:\n  %0:i32 = Phi [b0: 1]\n  Br b1"), ())

    def test_reject_partial_warp(self):
        ir = IR.replace("Ult %2, %1", "Call @__ballot_sync 255, %1")
        with self.assertRaisesRegex(ValueError, "full warp"):
            translate(ir, parse(SOURCE), "sm_86")

    def test_versioned_abi(self):
        ptx = translate(IR, parse(SOURCE), "sm_89", specialize_zero=["scale.n"])
        self.assertEqual(ptx.count(".entry"), 1)
        self.assertIn("@%cond bra.uni generic;", ptx)
        self.assertIn("mov.u32 %v1, 0;", ptx)
        self.assertIn("ld.param.u32 %v1, [p1];", ptx.split("generic:")[1])
        self.assertIn("bra fast_b2;", ptx)
        for invalid in (["scale.ftlc_tid_x"], ["scale.n", "scale.n"], ["other.n"]):
            with self.assertRaises(ValueError):
                translate(IR, parse(SOURCE), "sm_89", specialize_zero=invalid)

    def test_register_reuse(self):
        # A masked value derived from a mutable phi must be saved before the phi is overwritten.
        lines = ["mov.u32 %v0, 1;", "and.b32 %v1, %v0, 1;", "mov.u32 %v0, 0;", "mov.u32 %v2, %v1;"]
        self.assertEqual(optimize(lines), lines)

    def test_float_sign(self):
        self.assertEqual(f32(-0.0), "0f80000000")


class DriverTests(unittest.TestCase):
    def test_unverified_compiler_preserves_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            src, out = root / "in.cu", root / "out"
            src.write_text(SOURCE)
            out.write_text("unchanged")
            errors = StringIO()
            with redirect_stderr(errors):
                self.assertEqual(main([str(src), "--ftlc", str(src), "--ptx", "-o", str(out)]), 1)
            self.assertIn("FTLC 0.4.26", errors.getvalue())
            self.assertEqual(out.read_text(), "unchanged")

    def test_reject_source_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            src = Path(temp) / "in.cu"
            src.write_text(SOURCE)
            with redirect_stderr(StringIO()):
                self.assertEqual(main([str(src), "-o", str(src)]), 1)
            self.assertEqual(src.read_text(), SOURCE)
