"""Set FTLC to a pinned executable to execute these CPU-only integration tests."""

from itertools import product
import os
from pathlib import Path
import tempfile
import unittest

from ftlc_cuda.backend import translate
from ftlc_cuda.cli import frontend
from ftlc_cuda.loops import UNROLL_WIDTHS
from ftlc_cuda.source import parse
from .ptx_model import launch

ROOT = Path(__file__).resolve().parents[1]
THREADS = 32  # One complete warp per block.
LENGTHS = (0, 1, 31, 32, 33, 95, 128, 129)  # Before, on and after warp boundaries.


@unittest.skipUnless(os.environ.get("FTLC"), "set FTLC to enable real compiler tests")
class Examples(unittest.TestCase):
    def modules(self, name, specializations=()):
        kernels = parse((ROOT / "examples" / (name + ".cu")).read_text())
        with tempfile.TemporaryDirectory() as temp:
            ir = frontend(kernels, os.environ["FTLC"], Path(temp))
        for optimize in (False, True):
            yield translate(ir, kernels, "sm_89", optimize, specializations)

    def test_saxpy(self):
        for ptx, n in product(self.modules("saxpy"), LENGTHS):
            x = list(range(n))
            y = [-3] * n
            launch(ptx, "saxpy", [x, y, 1.5, n], (5, 1), (THREADS, 1))
            self.assertEqual(y, [1.5 * i - 3 for i in range(n)])

    def test_partial_sums(self):
        for ptx, n in product(self.modules("grid_stride"), LENGTHS):
            x = list(range(n))
            y = [None] * (2 * THREADS)
            launch(ptx, "partial_sums", [x, y, n], (2, 1), (THREADS, 1))
            self.assertEqual(y, [sum(x[i::len(y)]) for i in range(len(y))])

    def test_warp_reduction(self):
        for ptx, n in product(self.modules("warp_sum"), LENGTHS):
            x = list(range(n))
            y = [None] * 5
            launch(ptx, "warp_sum", [x, y, n], (5, 1), (THREADS, 1))
            self.assertEqual(y, [sum(x[i:i+THREADS]) for i in range(0, len(y)*THREADS, THREADS)])

    def test_transpose(self):
        for ptx, w, h in product(self.modules("transpose"), (1, 5, 16), (2, 11)):
            x = list(range(w*h))
            y = [None] * len(x)
            launch(ptx, "transpose", [x, y, w, h], (2, 3), (8, 4))
            self.assertEqual(y, [x[j*w+i] for i in range(w) for j in range(h)])

    def test_histogram(self):
        for ptx in self.modules("histogram"):
            x = [0, 3, 2, 0, 9, 8, 4, 4] * 11
            bins = [-1] * 8
            launch(ptx, "clear_bins", [bins, len(bins)], (1, 1), (THREADS, 1))
            self.assertEqual(bins, [0] * len(bins))
            launch(ptx, "histogram", [x, len(x), bins, len(bins)], (3, 1), (THREADS, 1))
            self.assertEqual(bins, [x.count(i) for i in range(len(bins))])

    def test_sparse_rows(self):
        lengths = (0, 1, 31, 32, 33, 127, 128, 129, 256, 0)
        x = [i - 9 for i in range(23)]
        values, cols, offsets, expected = [], [], [0], []
        for row, length in enumerate(lengths):
            weights = [i % 5 - 2 for i in range(length)]
            indices = [(row + 3 * i) % len(x) for i in range(length)]
            expected.append(sum(w * x[i] for w, i in zip(weights, indices, strict=True)))
            values.extend(weights)
            cols.extend(indices)
            offsets.append(len(cols))
        for ptx in self.modules("csr_spmv"):
            y = [None] * len(expected)
            launch(ptx, "csr_spmv", [offsets, cols, values, x, y, len(y)], (1, 1), (THREADS, 1))
            self.assertEqual(y, expected)

    def test_loop_remainders(self):
        # All remainders at the largest width, plus an exact full chunk and empty rows.
        width = max(UNROLL_WIDTHS)
        sizes = [0, *range(width, 2 * width), 2 * width, 0]
        offsets = [0]
        for size in sizes:
            offsets.append(offsets[-1] + size)
        columns = [i % width for i in range(offsets[-1])]
        values = [float((i % 5) - 2) for i in range(offsets[-1])]
        vector = list(range(width))
        expected = [sum(values[i] * vector[columns[i]] for i in range(a, b))
                    for a, b in zip(offsets, offsets[1:])]
        kernels = parse((ROOT / "examples/csr_spmv.cu").read_text())
        with tempfile.TemporaryDirectory() as temp:
            ir = frontend(kernels, os.environ["FTLC"], Path(temp))
        for factor in UNROLL_WIDTHS:
            ptx = translate(ir, kernels, "sm_89", unroll=factor)
            self.assertEqual("%remaining" in ptx, factor > 1)
            out = [None] * len(sizes)
            launch(ptx, "csr_spmv", [offsets, columns, values, vector, out, len(out)], (2, 1), (THREADS, 1))
            self.assertEqual(out, expected, factor)

    def test_dense_remainders(self):
        rows = 2  # Exercise both a zero and a nonzero row offset.
        for ptx in self.modules("rows"):
            for width in range(1, 2 * max(UNROLL_WIDTHS) + 2):
                data = [float((i * 3) % 17 - 8) for i in range(rows * width)]
                matrix = [data[i:i+width] for i in range(0, len(data), width)]
                for name, expected in (("row_max", [max(row) for row in matrix]),
                                       ("row_norm2", [sum(v*v for v in row) for row in matrix])):
                    out = [None] * rows
                    launch(ptx, name, [data, out, rows, width], (1, 1), (THREADS, 1))
                    self.assertEqual(out, expected, (name, width))

    def test_versioning(self):
        for keys in ((), ("affine.bias", "affine.clamp")):
            for ptx, biased, clamp in product(self.modules("optional_bias", keys), (False, True), (0, 1)):
                x = list(range(-17, 18))
                y = [None] * len(x)
                bias = [1.25] * len(x) if biased else 0
                launch(ptx, "affine", [x, y, bias, 2.0, clamp, len(x)], (2, 1), (THREADS, 1))
                expected = [2 * i + (1.25 if biased else 0) for i in x]
                self.assertEqual(y, [max(v, 0) if clamp else v for v in expected])
