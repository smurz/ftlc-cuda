"""Reject partial matches. Check schedule selection independently of kernel names."""

from functools import lru_cache
import os
from pathlib import Path
import subprocess
import tempfile
import re
import unittest

from benchmarks.native import compiler
from ftlc_cuda.backend import translate
from ftlc_cuda.cli import frontend
from ftlc_cuda.cooperative import schedule
from ftlc_cuda.ir import KernelBody, function, parse_blocks
from ftlc_cuda.source import parse
from .ptx_model import launch

ROOT = Path(__file__).resolve().parents[1] / "examples"
LOCAL_COLUMN = ("sum += values[k] * x[columns[k]];",
                "{ unsigned c = columns[k]; sum += values[k] * x[c]; }")


@lru_cache(maxsize=None)
def compile_ir(kernels):
    with tempfile.TemporaryDirectory() as temp:
        return frontend(kernels, os.environ["FTLC"], Path(temp))


@lru_cache(maxsize=None)
def lowered(text):
    kernels = parse(text)
    kernel = kernels[-1]
    ir = compile_ir(tuple(kernels))
    blocks = parse_blocks(function(ir, kernel.signature))
    code, _ = schedule(KernelBody(blocks, kernel.inputs), ["ret;"])
    # Compare the entire native module, including fallbacks and rejected matches.
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "variant.cu"
        dest = source.with_suffix(".ptx")
        source.write_text(text)
        subprocess.run([compiler(), source, "--cooperative", "--ptx", "-o", dest], check=True)
        expected = translate(ir, kernels, "sm_89", unroll=None, cooperative=True)
        if dest.read_text() != expected:
            raise AssertionError(f"native PTX differs for {kernel.name} in {text}")
    return "\n".join(code)


@unittest.skipUnless(os.environ.get("FTLC"), "requires the pinned frontend")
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

    def test_histogram_equivalents(self):
        text = (ROOT / "histogram.cu").read_text()
        early = """if (i >= count) return;
            const unsigned key = values[i];
            if (key < size) atomicAdd(bins + key, 1u);"""
        variants = {
            "renamed": text.replace("values", "items").replace("histogram(", "tally("),
            "address": text.replace("bins + values[i]", "&bins[values[i]]"),
            "constant": text.replace("1u", "1"),
            "local": text[:text.index("if (i < count")] + early + "\n}",
            "reversed": text.replace("values[i] < size", "size > values[i]"),
            "helper": ("__device__ unsigned fetch(const unsigned *p, unsigned index) "
                       "{ return p[index]; }\n" + text.replace("values[i]", "fetch(values, i)")),
        }
        baseline = lowered(text)
        self.assertIn("red.shared.add", baseline)
        for key, variant in variants.items():
            with self.subTest(variant=key):
                self.assertNotEqual(variant, text)
                self.assertEqual(lowered(variant), baseline)

    def test_roles_follow_the_abi(self):
        text = (ROOT / "csr_spmv.cu").read_text()
        text = text.replace("const float *x, float *y", "float *y, const float *x")
        code = lowered(text)
        self.assertIn("ld.param.u64 %a_dst, [p3];", code)
        self.assertIn("ld.param.u64 %a_vector, [p4];", code)

    def test_signed_atomic_pointer_rejected_by_matcher(self):
        # FTLC itself rejects int* at atomicAdd. Keep the same IR and change the ABI only.
        text = (ROOT / "histogram.cu").read_text()
        kernels = parse(text)
        ir = compile_ir(tuple(kernels))
        signed = parse(text.replace("unsigned *bins", "int *bins"))
        self.assertNotEqual(signed[-1].inputs, kernels[-1].inputs)
        self.assertNotIn("ftlc_scalar:", translate(ir, signed, "sm_89", cooperative=True))

    def test_dataflow_variants(self):
        variants = (
            ("csr_spmv", *LOCAL_COLUMN),
            ("transpose", "if (x < width && y < height)",
             "if (x >= width) return; if (y < height)"),
            ("softmax", "x[start + i] - maximum", "x[i + start] - maximum"),
            ("block_scan", "offset *= 2", "offset = offset << 1"),
        )
        for stem, old, new in variants:
            with self.subTest(stem=stem):
                text = (ROOT / (stem + ".cu")).read_text()
                self.assertIn(old, text)
                fast = lowered(text.replace(old, new))
                self.assertIn("ftlc_scalar:", fast)
                self.assertEqual(fast, lowered(text))

    def test_reordered_csr_scalar_fallback(self):
        source = (ROOT / "csr_spmv.cu").read_text().replace(*LOCAL_COLUMN)
        kernels = tuple(parse(source))
        ir = compile_ir(kernels)
        optimized = translate(ir, kernels, "sm_89", cooperative=True)
        plain = translate(ir, kernels, "sm_89")
        self.assertIn("ftlc_scalar:", optimized)
        self.assertTrue(plain.strip().endswith(optimized.split("ftlc_scalar:")[1].strip()))
        # Empty rows, several warp boundaries and a partial block.
        lengths = (0, 1, 31, 32, 33, 127, 128, 129, 0)
        vector = [3, -1, 7, 2]
        offsets, cols, values, expected = [0], [], [], []
        for size in lengths:
            row = [(i % 7 - 3, i % len(vector)) for i in range(size)]
            cols.extend(c for _, c in row)
            values.extend(v for v, _ in row)
            offsets.append(len(cols))
            expected.append(sum(v * vector[c] for v, c in row))
        out = [None] * len(expected)
        partial_block = len(out) + 1
        launch(plain, "csr_spmv", [offsets, cols, values, vector, out, len(out)],
               (1, 1), (partial_block, 1))
        self.assertEqual(out, expected)

    def test_near_misses(self):
        changes = (("histogram", "1u", "2u"), ("histogram", "1u", "values[i]"),
                   ("histogram", "atomicAdd", "atomicOr"), ("histogram", "< size", "<= size"),
                   ("block_scan", "offset *= 2", "offset += 2"),
                   ("block_scan", "__syncthreads();", ""),
                   ("block_scan", "lane - offset", "lane + offset"),
                   ("softmax", "float sum = 0.0f", "float sum = 1.0f"),
                   ("transpose", "x * height", "y * height"), ("softmax", "/ sum", "* sum"),
                   ("csr_spmv", "columns[k]", "columns[row]"), ("csr_spmv", "k < end", "k <= end"),
                   ("csr_spmv", "sum += ", "sum -= "), ("csr_spmv", "y[row] = sum;", "y[row] = sum; y[0] = sum;"))
        for stem, old, new in changes:
            with self.subTest(stem=stem, old=old):
                text = (ROOT / (stem + ".cu")).read_text()
                self.assertIn(old, text)
                self.assertEqual(lowered(text.replace(old, new)), "ret;")

    def test_opt_in_and_fallback(self):
        for name in ("histogram", "csr_spmv", "softmax", "block_scan", "transpose"):
            kernels = parse((ROOT / (name + ".cu")).read_text())
            ir = compile_ir(tuple(kernels))
            plain = translate(ir, kernels, "sm_89")
            chosen = {}
            optimized = translate(ir, kernels, "sm_89", cooperative=True, schedules=chosen)
            self.assertEqual(list(chosen), [name])
            self.assertNotIn("ftlc_scalar:", plain)
            self.assertEqual(optimized.count("ftlc_scalar:"), 1)
            self.assertEqual(plain.count(".entry"), optimized.count(".entry"))
            fallback = optimized.split("ftlc_scalar:", 1)[1].strip()
            self.assertTrue(plain.strip().endswith(fallback))

    def test_new_schedules_and_original_fallback(self):
        expected = {
            "matrix": {"matvec": "matvec", "matmul": "matmul"},
            "extra/distances": {k: k for k in ("row_dot", "row_distance2", "row_l1", "row_max_abs")},
            "extra/statistics": {k: k for k in (
                "row_l1_distance", "row_linf_distance", "row_abs_dot", "row_relu_sum", "row_relu_norm2",
                "row_moment3", "row_moment4", "row_weighted_norm2", "row_sum_min", "row_sum_max")},
            "rows": {"row_max": "row_max", "row_norm2": "row_norm"},
            "block_reverse": {"block_reverse": "reverse_tile"},
            "grid_stride": {"partial_sums": "strided_sum"},
        }
        columns = ("column_norm2", *[key.replace("row_", "column_")
                                    for source in ("extra/distances", "extra/statistics")
                                    for key in expected[source]])
        expected["extra/columns"] = {k: k for k in columns}
        for name, rules in expected.items():
            kernels = tuple(parse((ROOT / (name + ".cu")).read_text()))
            ir = compile_ir(kernels)
            selected = {}
            fast = translate(ir, kernels, "sm_89", cooperative=True, schedules=selected)
            plain = translate(ir, kernels, "sm_89")
            self.assertEqual(selected, rules)
            self.assertNotIn("ftlc_scalar:", plain)
            for entry in rules:
                head = f".visible .entry {entry}("
                fallback = fast.split(head)[1].split("}")[0].split("ftlc_scalar:")[1].strip()
                self.assertTrue(plain.split(head)[1].split("}")[0].strip().endswith(fallback))

    def test_columns_require_both_strides_and_the_original_transform(self):
        source = (ROOT / "extra/columns.cu").read_text()
        for old, new, bad in (("k * columns", "k * rows", "column_norm2"),
                              ("x[i] * y[i]", "x[i] + y[i]", "column_dot"),
                              ("y[i]", "y[column]", "column_sum_min")):
            self.assertIn(old, source)
            kernels = tuple(parse(source.replace(old, new)))
            chosen = {}
            translate(compile_ir(kernels), kernels, "sm_89", cooperative=True, schedules=chosen)
            self.assertNotIn(bad, chosen)

    def test_statistics_reject_changed_graphs(self):
        source = (ROOT / "extra/statistics.cu").read_text()
        for old, new, rejected in (
                ("x[i] - y[i]", "x[i] + y[i]", ("row_l1_distance", "row_linf_distance")),
                ("y[i]", "y[row]", ("row_sum_min", "row_sum_max", "row_abs_dot", "row_weighted_norm2")),
                ("x[i], 0.0f", "x[i], 1.0f", ("row_relu_sum", "row_relu_norm2")),
                ("square * square", "square + square", ("row_moment4",)),
                ("x[i] * x[i] * x[i]", "x[i] * x[i] + x[i]", ("row_moment3",))):
            self.assertIn(old, source)
            kernels = tuple(parse(source.replace(old, new)))
            chosen = {}
            translate(compile_ir(kernels), kernels, "sm_89", cooperative=True, schedules=chosen)
            self.assertTrue(set(rejected).isdisjoint(chosen), chosen)

    def test_streaming_output(self):
        kernels = tuple(parse((ROOT / "elementwise.cu").read_text()))
        ir = compile_ir(kernels)
        self.assertNotIn("cache_hint", translate(ir, kernels, "sm_89"))
        fast = translate(ir, kernels, "sm_89", cooperative=True)
        self.assertIn("st.global.L2::cache_hint", fast.split(".entry mix(")[1].split("}")[0])
        self.assertNotIn("cache_hint", fast.split(".entry relu(")[1].split("}")[0])

    def test_new_near_misses(self):
        variants = (("grid_stride", "i += stride", "i += 1", set()),
                    ("block_reverse", "255 - threadIdx.x", "threadIdx.x", set()),
                    ("rows", "sum += v * v", "sum += v", {"row_max"}),
                    ("rows", "fmaxf", "fminf", {"row_norm2"}),
                    ("matrix", "x[k]", "x[row]", {"matmul"}),
                    ("matrix", "b[k * n + col]", "b[col * n + k]", {"matvec"}))
        for name, old, new, expected in variants:
            text = (ROOT / (name + ".cu")).read_text()
            self.assertIn(old, text)
            kernels = tuple(parse(text.replace(old, new)))
            chosen = {}
            translate(compile_ir(kernels), kernels, "sm_89", cooperative=True, schedules=chosen)
            self.assertEqual(set(chosen), expected)

    def test_pair_cleanup_keeps_a_scalar_back_edge(self):
        kernels = tuple(parse((ROOT / "matrix.cu").read_text()))
        ir = compile_ir(kernels)
        plain = translate(ir, kernels, "sm_89", unroll=32)
        for kernel in kernels:
            body = plain.split(".entry " + kernel.name + "(")[1].split("}")[0]
            # Only the paired main loop gets a binary peel.
            self.assertEqual(body.count("sub.u32 %remaining,"), 1)
            self.assertIn("shr.u32 %remaining, %remaining, 1;", body)

    def test_automatic_width_and_explicit_override(self):
        for name in ("rows", "softmax", "matrix", "csr_spmv", "extra/distances", "extra/statistics"):
            kernels = tuple(parse((ROOT / (name + ".cu")).read_text()))
            ir = compile_ir(kernels)
            for arch in ("sm_89", "sm_86"):
                auto = translate(ir, kernels, arch, cooperative=True, unroll=None)
                width = 4 if arch == "sm_89" and name != "matrix" else 32
                self.assertEqual(auto, translate(ir, kernels, arch, cooperative=True, unroll=width))
                plain = translate(ir, kernels, arch, unroll=width)
                for k in kernels:
                    head = f".visible .entry {k.name}("
                    fallback = auto.split(head)[1].split("}")[0].split("ftlc_scalar:")[1].strip()
                    self.assertTrue(plain.split(head)[1].split("}")[0].strip().endswith(fallback))

    def test_distance_rejections(self):
        text = (ROOT / "extra/distances.cu").read_text()
        for old, changed, dropped in (
                ("x[i] * y[i]", "x[i] * y[row]", {"row_dot"}),
                ("x[i] - y[i]", "x[i] + y[i]", {"row_distance2"}),
                ("-x[i]", "-x[row]", {"row_l1", "row_max_abs"}),
                ("sum = fmaxf(sum,", "sum = fminf(sum,", {"row_max_abs"})):
            self.assertIn(old, text)
            kernels = tuple(parse(text.replace(old, changed)))
            selected = {}
            translate(compile_ir(kernels), kernels, "sm_89", cooperative=True, schedules=selected)
            self.assertEqual(set(selected), {k.name for k in kernels} - dropped)

    def test_other_kernels_keep_their_code(self):
        matrix = (ROOT / "matrix.cu").read_text().split('extern "C" __global__ void matvec')[0]
        self.assertIn("ftlc_scalar:", lowered(matrix))
        self.assertEqual(lowered(matrix.replace("row * n + col", "col * n + row")), "ret;")
        for name in ("saxpy", "stencil", "warp_sum"):
            self.assertEqual(lowered((ROOT / (name + ".cu")).read_text()), "ret;")
