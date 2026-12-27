"""Additional row reductions, scored separately from the original corpus."""

import numpy as np

from .cases import Case, SIZES, THREADS, cases, ceildiv
from .extended import ROW_WIDTH

SENTINEL = -9999.0  # Outside the range of every reference, including the partial grids.
RADIUS = 8  # Quarter units keep the longest dot product exactly representable in FP32.
SCALE = 4


def row_cases(rng, rows, width, launches):
    x, y = rng.integers(-RADIUS, RADIUS + 1, size=(2, rows, width)).astype(np.float32) / SCALE
    expected = (("row_dot", (x, y), (x * y).sum(1)),
                ("row_distance2", (x, y), ((x - y) ** 2).sum(1)),
                ("row_l1", (x,), np.abs(x).sum(1)),
                ("row_max_abs", (x,), np.abs(x).max(1)))
    for entry, inputs, result in expected:
        for threads, blocks in launches:
            actual = np.full(rows, SENTINEL, np.float32)
            reference = result.copy()
            reference[threads * blocks:] = SENTINEL
            args = (*(a.ravel() for a in inputs), actual, rows, width)
            yield Case(entry, "extra/distances", entry, args, len(inputs), reference,
                       (blocks, 1, 1), (threads, 1, 1))


def distances(size, seed):
    rows = ceildiv(SIZES[size], ROW_WIDTH)
    launch = (THREADS, ceildiv(rows, THREADS))
    yield from row_cases(np.random.default_rng(seed), rows, ROW_WIDTH, (launch,))


SUITES = {"original": cases, "distances": distances}
