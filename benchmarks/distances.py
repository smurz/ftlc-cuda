"""Additional row reductions, scored separately from the original corpus."""

import numpy as np

from .cases import Case, SIZES, THREADS, cases, ceildiv
from .extended import ROW_WIDTH

SENTINEL = -9999.0  # Outside the range of every reference, including the partial grids.
RADIUS = 8  # Quarter units keep the longest dot product exactly representable in FP32.
SCALE = 4


def distances_ref(rng, rows, width):
    x, y = rng.integers(-RADIUS, RADIUS + 1, size=(2, rows, width)).astype(np.float32) / SCALE
    expected = (("row_dot", (x, y), (x * y).sum(1)),
                ("row_distance2", (x, y), ((x - y) ** 2).sum(1)),
                ("row_l1", (x,), np.abs(x).sum(1)),
                ("row_max_abs", (x,), np.abs(x).max(1)))
    return expected


def statistics_ref(rng, rows, width):
    x, y = rng.integers(-RADIUS, RADIUS + 1, size=(2, rows, width)).astype(np.float32) / SCALE
    positive = np.maximum(x, 0)
    expected = (("row_l1_distance", (x, y), np.abs(x - y).sum(1)),
                ("row_linf_distance", (x, y), np.abs(x - y).max(1, initial=0)),
                ("row_abs_dot", (x, y), (np.abs(x) * np.abs(y)).sum(1)),
                ("row_relu_sum", (x,), positive.sum(1)),
                ("row_relu_norm2", (x,), np.square(positive).sum(1)),
                ("row_moment3", (x,), (x * np.square(x)).sum(1)),
                ("row_moment4", (x,), np.square(np.square(x)).sum(1)),
                ("row_weighted_norm2", (x, y), (np.square(x) * y).sum(1)),
                ("row_sum_min", (x, y), np.minimum(x, y).sum(1)),
                ("row_sum_max", (x, y), np.maximum(x, y).sum(1)))
    return expected


def row_cases(rng, rows, width, launches):
    yield from launches_for("extra/distances", rows, width, launches, distances_ref(rng, rows, width))


def statistics_cases(rng, rows, width, launches):
    yield from launches_for("extra/statistics", rows, width, launches, statistics_ref(rng, rows, width))


def column_cases(rng, columns, rows, launches):
    # Compute the reference along contiguous rows before interleaving the device inputs.
    distances = distances_ref(rng, columns, rows)
    x = distances[0][1][0]
    norm = ("row_norm2", (x,), np.square(x).sum(1))
    entries = (norm, *distances, *statistics_ref(rng, columns, rows))
    transposed = ((key.replace("row_", "column_"), tuple(v.T for v in inputs), result)
                  for key, inputs, result in entries)
    yield from launches_for("extra/columns", columns, rows, launches, transposed)


def launches_for(source, rows, width, launches, expected):
    for entry, inputs, result in expected:
        for threads, blocks in launches:
            actual = np.full(rows, SENTINEL, np.float32)
            reference = result.copy()
            reference[threads * blocks:] = SENTINEL
            args = (*(a.ravel() for a in inputs), actual, rows, width)
            yield Case(entry, source, entry, args, len(inputs), reference,
                       (blocks, 1, 1), (threads, 1, 1))


def distances(size, seed):
    rows = ceildiv(SIZES[size], ROW_WIDTH)
    launch = (THREADS, ceildiv(rows, THREADS))
    yield from row_cases(np.random.default_rng(seed), rows, ROW_WIDTH, (launch,))


def statistics(size, seed):
    rows = ceildiv(SIZES[size], ROW_WIDTH)
    launch = (THREADS, ceildiv(rows, THREADS))
    yield from statistics_cases(np.random.default_rng(seed), rows, ROW_WIDTH, (launch,))


def columns(size, seed):
    count = ceildiv(SIZES[size], ROW_WIDTH)
    launch = (THREADS, ceildiv(count, THREADS))
    yield from column_cases(np.random.default_rng(seed), count, ROW_WIDTH, (launch,))


SUITES = {"columns": columns, "original": cases, "distances": distances, "statistics": statistics}
