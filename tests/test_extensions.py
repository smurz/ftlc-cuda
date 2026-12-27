"""Check the boundary between the supported CUDA subset and rejected constructs."""

from pathlib import Path
import tempfile
import unittest

from ftlc_cuda.backend import translate
from ftlc_cuda.cli import main
from ftlc_cuda.nvptx import guarded_ptx
from ftlc_cuda.source import adapt, parse
from ftlc_cuda.specialize import discover

ROOT = Path(__file__).resolve().parents[1]
PTX = """.version 8.7
.target sm_89
.address_size 64
.visible .entry f(.param .u32 enabled, .param .f32 scale)
{
.reg .b32 %r<2>;
ld.param.u32 %r1, [enabled];
bra $L__end;
$L__end:
ret;
}
"""


class Extensions(unittest.TestCase):
    def test_records_and_helpers(self):
        source = (ROOT / "examples/record_math.cu").read_text()
        kernels = parse(source)
        self.assertEqual([k.signature for k in kernels], [f"{k}(i64, i64, i32, i32, i32, i32) -> void"
                                                         for k in ("lengths2", "project")])
        cpp = adapt(kernels)
        self.assertEqual(cpp.count("struct Point"), 1)
        self.assertEqual(cpp.count("always_inline"), 2)
        with self.assertRaises(ValueError):
            parse(source.replace("const Point *p", "Point p"))

    def test_storage_safety(self):
        template = "__global__ void k(__half *x) { %s }"
        for body in ("x[0] += x[1];", "x[1] = 1;", "float a = x[0];", "auto y = x;",
                     "x[0] = __float2bfloat16_rn(1);", "x[0] = __float2half_rn(x[1] + 1);"):
            with self.subTest(body=body), self.assertRaises(ValueError):
                parse(template % body)

    def test_shared_abi(self):
        kernels = parse("__global__ void k() { __shared__ float tile[4]; tile[0]=1; __syncthreads(); }")
        ir = """func k(i64) -> void {
b0:
  %0:i64 = Arg #0
  %1:i64 = Syscall 0, %0, 1
  %2:i32 = Call @ftlc_barrier 0
  Ret
}
"""
        code = translate(ir, kernels, "sm_120")
        self.assertIn(".version 8.7", code)
        self.assertIn(".entry k()", code)
        self.assertIn("ftlc_tile_tile[16]", code)
        self.assertLess(code.index("st.shared.f32"), code.index("bar.sync 0;"))
        with self.assertRaises(ValueError):
            translate(ir, parse("__global__ void k(float *x) {}"), "sm_89")
        for text in ("__shared__ float x[0];", "__shared__ float x[8]; float *p=x;",
                     "__shared__ float x[8]; unsigned n = sizeof(x);", "extern __shared__ float x[];",
                     "__shared__ float x[8]; auto p = &x[0];"):
            with self.assertRaises(ValueError):
                parse("__global__ void k() {" + text + "}")

    def test_discovery(self):
        kernels = parse((ROOT / "examples/optional_bias.cu").read_text())
        self.assertEqual(discover(kernels), ["affine.bias", "affine.clamp"])
        self.assertEqual(discover(parse((ROOT / "examples/saxpy.cu").read_text())), [])

    def test_nvcc_ptx(self):
        output = guarded_ptx(PTX, "sm_89", ["f.0"])
        self.assertIn("mov.u32 %r1, 0;", output)
        self.assertIn("bra $L__ftlc_end;", output)
        self.assertIn("ld.param.u32 %r1, [enabled];", output.split("ftlc_generic:")[1])
        for guards in ([], ["f.1"], ["f.0", "f.0"], ["g.0"], ["f.2"]):
            with self.assertRaises(ValueError):
                guarded_ptx(PTX, "sm_89", guards)
        for source in (PTX + PTX, PTX.replace("sm_89", "sm_90"), PTX.replace("[enabled]", "[enabled+4]")):
            with self.assertRaises(ValueError):
                guarded_ptx(source, "sm_89", ["f.0"])

    def test_blackwell_nvcc_pointer(self):
        source = (PTX.replace("sm_89", "sm_120").replace(".u32 enabled", ".u64 .ptr .align 1 enabled")
                  .replace("ld.param.u32", "ld.param.b64").replace(".b32", ".b64"))
        code = guarded_ptx(source, "sm_120", ["f.0"])
        self.assertIn("mov.b64 %r1, 0;", code)
        self.assertIn(".ptr .align 1 enabled", code)
        with self.assertRaises(ValueError):
            guarded_ptx(source.replace("ld.param.b64", "ld.param.b32"), "sm_120", ["f.0"])

    def test_guard_cli(self):
        with tempfile.TemporaryDirectory() as d:
            src, out = Path(d) / "in.ptx", Path(d) / "out.ptx"
            src.write_text(PTX)
            self.assertEqual(main(["--optimize-ptx", "--specialize-zero", "f.0", "--ptx",
                                   str(src), "-o", str(out)]), 0)
            self.assertEqual(out.read_text(), guarded_ptx(PTX, "sm_89", ["f.0"]))
