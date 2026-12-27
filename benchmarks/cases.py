"""Deterministic launch arguments and independent, exactly representable CPU oracles."""

from dataclasses import dataclass
from itertools import product

import numpy as np

WARP = 32
THREADS = 256  # Eight warps keeps the 1-D launch geometry identical in all arms.
TILE = 16  # A square 256-thread launch for the transpose.
BINS = 1024  # Include hot bins and out-of-range inputs in one histogram.
STRIDE_BLOCKS = 64  # Exercise several iterations per thread at the regular size.
LENGTHS = (0, 1, 7, 31, 32, 33, 127, 128, 129, 160, 161, 255, 256, 257)
SCALE = 1.5  # Binary fractions keep repeated SAXPY updates exact.
SIZES = {"edge": 1025, "small": 65537, "large": 4194317}  # Deliberately incomplete final blocks.


def ceildiv(n, d):
    return (n + d - 1) // d


@dataclass
class Case:
    name: str
    source: str
    entry: str
    args: tuple
    out: int
    expected: np.ndarray
    grid: tuple
    block: tuple = (THREADS, 1, 1)
    additive: bool = False

    def result(self, launches):
        if launches <= 0:
            raise ValueError("expected a positive launch count")
        if self.additive:
            return self.args[self.out] + self.expected * launches
        return self.expected

    def verify_softmax(self, result):
        # Approximate exponential, FP32 accumulation and division. Check every probability and row.
        rtol = 2e-6  # Covers rounding over the fixed 33-value row and the fast exponential.
        width = self.args[-1]
        if not np.isfinite(result).all() or np.any(result < 0) or np.any(result > 1):
            raise ValueError("invalid probabilities")
        np.testing.assert_allclose(result, self.expected, rtol=rtol, atol=0)
        np.testing.assert_allclose(result.reshape(-1, width).sum(1, dtype=np.float64), 1, rtol=rtol, atol=0)

    def variants(self, reference, nvcc_guard):
        if self.source == "optional_bias":
            return (reference, "ftlc", "nvguard" if nvcc_guard else "guarded")
        return (reference, "ftlc")


def cases(size, seed):
    n = SIZES[size]
    rng = np.random.default_rng(seed)

    def floats(count):
        # Small dyadic values allow exact independent references even if the device fuses operations.
        return rng.integers(-16, 17, count, dtype=np.int32).astype(np.float32) / np.float32(8)

    def output(count):
        # Sentinels expose unwritten lanes even when the reference is zero.
        return np.full(count, -9999.0, dtype=np.float32)

    grid = (ceildiv(n, THREADS), 1, 1)
    x, y = floats(n), floats(n)
    yield Case("saxpy", "saxpy", "saxpy", (x, y, SCALE, n), 1, x * SCALE, grid, additive=True)

    width = int(np.sqrt(n)) + 1
    height = ceildiv(n, width)
    matrix = floats(width * height)
    yield Case("transpose", "transpose", "transpose", (matrix, output(matrix.size), width, height),
               1, matrix.reshape(height, width).T.copy().ravel(),
               (ceildiv(width, TILE), ceildiv(height, TILE), 1), (TILE, TILE, 1))

    total = grid[0] * THREADS
    padded = np.pad(x, (0, total - n))
    sums = padded.reshape(-1, WARP).sum(axis=1, dtype=np.float64).astype(np.float32)
    yield Case("warp_sum", "warp_sum", "warp_sum", (x, output(len(sums)), n), 1, sums, grid)

    stride = STRIDE_BLOCKS * THREADS
    padded = np.pad(x, (0, (-n) % stride))
    sums = padded.reshape(-1, stride).sum(axis=0, dtype=np.float64).astype(np.float32)
    yield Case("grid_stride", "grid_stride", "partial_sums", (x, output(stride), n), 1,
               sums, (STRIDE_BLOCKS, 1, 1))

    yield Case("clear_bins", "histogram", "clear_bins", (rng.integers(1, BINS, n, dtype=np.uint32), n),
               0, np.zeros(n, dtype=np.uint32), grid)
    ids = rng.integers(0, BINS + 3, n, dtype=np.uint32)
    counts = np.bincount(ids, minlength=BINS)[:BINS].astype(np.uint32)
    yield Case("histogram", "histogram", "histogram", (ids, n, np.zeros(BINS, np.uint32), BINS),
               2, counts, grid, additive=True)

    bias = floats(n)
    for use_bias, clamp in product((False, True), repeat=2):
        result = x * SCALE
        if use_bias:
            result += bias
        if clamp:
            result = np.maximum(0, result)
        yield Case(f"affine_b{int(use_bias)}c{int(clamp)}", "optional_bias", "affine",
                   (x, output(n), bias if use_bias else None, SCALE, int(clamp), n), 1, result, grid)

    lengths = np.tile(np.array(LENGTHS, dtype=np.uint32), ceildiv(n, sum(LENGTHS)))
    offsets = np.concatenate((np.zeros(1, np.uint32), np.cumsum(lengths, dtype=np.uint32)))
    cols = rng.integers(0, n, size=int(offsets[-1]), dtype=np.uint32)
    values = floats(len(cols))
    # Differences of prefix sums handle empty rows without special treatment.
    prefix = np.concatenate(([0.0], np.cumsum(values * x[cols], dtype=np.float64)))
    result = np.diff(prefix[offsets]).astype(np.float32)
    rows = len(lengths)
    yield Case("csr_spmv", "csr_spmv", "csr_spmv", (offsets, cols, values, x, output(rows), rows),
               4, result, (ceildiv(rows, THREADS), 1, 1))
    del prefix, offsets, cols, values, lengths
    from .extended import extended
    yield from extended(size, x, y, floats, output, rng)
