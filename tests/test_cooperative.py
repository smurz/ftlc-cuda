"""Reject partial matches. Check schedule selection independently of kernel names."""

import os
from pathlib import Path
import tempfile
import re
import unittest

from ftlc_cuda.backend import translate
from ftlc_cuda.cli import frontend
from ftlc_cuda.cooperative import schedule
from ftlc_cuda.source import parse

ROOT = Path(__file__).resolve().parents[1] / "examples"


def lowered(text):
    kernel = parse(text)[-1]
    return "\n".join(schedule(kernel, ["ret;"]))


class Cooperative(unittest.TestCase):
    def test_schedules(self):
        instructions = dict(histogram="red.shared.add", block_scan="shfl.sync.up",
                            transpose="st.shared.b32", softmax="ex2.approx", csr_spmv="shfl.sync.bfly")
        for stem, operation in instructions.items():
            with self.subTest(stem=stem):
                text = (ROOT / (stem + ".cu")).read_text()
                changed = text.replace("void " + stem + "(", "void renamed(")
                for name in ("i", "lane", "x", "sum", "columns", "input", "height", "offset", "values"):
                    changed = re.sub(r"(?<!\.)\b" + name + r"\b", "new_" + name, changed)
                fast = lowered(changed)
                self.assertIn(operation, fast)
                self.assertIn("ftlc_scalar:", fast)

    def test_equivalent_spellings(self):
        text = (ROOT / "csr_spmv.cu").read_text()
        variant = (text.replace("unsigned", "uint32_t").replace("++k", "k++")
                   .replace("blockIdx.x * blockDim.x + threadIdx.x", "threadIdx.x + blockDim.x * blockIdx.x")
                   .replace("sum += values[k] * x[columns[k]];", "{ sum += values[k] * x[columns[k]]; }"))
        self.assertIn("ftlc_scalar:", lowered(variant))
        self.assertEqual(lowered(text), lowered(variant))

    def test_roles_follow_the_abi(self):
        text = (ROOT / "csr_spmv.cu").read_text()
        text = text.replace("const float *x, float *y", "float *y, const float *x")
        code = lowered(text)
        self.assertIn("ld.param.u64 %a_dst, [p3];", code)
        self.assertIn("ld.param.u64 %a_vector, [p4];", code)

    def test_near_misses(self):
        changes = (("histogram", "1u", "2u"), ("histogram", "unsigned *bins", "int *bins"),
                   ("block_scan", "offset *= 2", "offset += 2"),
                   ("transpose", "x * height", "y * height"), ("softmax", "/ sum", "* sum"),
                   ("csr_spmv", "columns[k]", "columns[row]"), ("csr_spmv", "k < end", "k <= end"),
                   ("csr_spmv", "sum += ", "sum -= "), ("csr_spmv", "y[row] = sum;", "y[row] = sum; y[0] = sum;"))
        for stem, old, new in changes:
            with self.subTest(stem=stem, old=old):
                text = (ROOT / (stem + ".cu")).read_text()
                self.assertIn(old, text)
                self.assertEqual(lowered(text.replace(old, new)), "ret;")

    @unittest.skipUnless(os.environ.get("FTLC"), "requires the pinned frontend")
    def test_opt_in_and_fallback(self):
        for name in ("histogram", "csr_spmv", "softmax", "block_scan", "transpose"):
            kernels = parse((ROOT / (name + ".cu")).read_text())
            with tempfile.TemporaryDirectory() as temp:
                ir = frontend(kernels, os.environ["FTLC"], Path(temp))
            plain = translate(ir, kernels, "sm_89")
            optimized = translate(ir, kernels, "sm_89", cooperative=True)
            self.assertNotIn("ftlc_scalar:", plain)
            self.assertEqual(optimized.count("ftlc_scalar:"), 1)
            self.assertEqual(plain.count(".entry"), optimized.count(".entry"))
            fallback = optimized.split("ftlc_scalar:", 1)[1].strip()
            self.assertTrue(plain.strip().endswith(fallback))

    def test_other_kernels_keep_their_code(self):
        for name in ("saxpy", "grid_stride", "warp_sum", "block_reverse"):
            self.assertEqual(lowered((ROOT / (name + ".cu")).read_text()), "ret;")
