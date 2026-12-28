"""Independent GPU edge checks for cooperative lowering. No timing results."""

import argparse
from contextlib import ExitStack
import json
from itertools import chain
from pathlib import Path

import numpy as np

from .buffers import Buffers
from .cases import Case, ceildiv
from .distances import column_cases, row_cases, statistics_cases
from .driver import Driver
from .run import image

FILL = -9999.0  # Distinguish skipped writes from valid zero outputs.
SEED = 0xADA  # Reproducible fixtures separate from timed runs.
THREADS = 256  # Maximum supported by the scan example.
EXTRA_WIDTHS = (47, 48, 49)  # Cross the softmax dispatch boundary.
PARTIAL_WIDTH = 33  # Leave several final rows outside the grid.
# Check the one-thread tree path just below, on and above each width boundary.
TREE_WIDTHS = (31, 32, 33, 39, 40, 41)
TREE_ROWS = 513  # Include an incomplete third block.
PIPELINE = 16  # Test the streaming loop at a full chunk and both neighboring counts.


def fixtures():
    rng = np.random.default_rng(SEED)

    def floats(n):
        return rng.integers(-8, 9, n).astype(np.float32) / 4

    def blank(n):
        return np.full(n, FILL, np.float32)

    # Include partial launched grids. The untouched suffix must retain the sentinel.
    for width, height, tx, ty in ((1, 19, 8, 8), (45, 7, 16, 16), (65, 63, 32, 32),
                                  (83, 37, 8, 4), (71, 29, 7, 7)):
        x = floats(width * height)
        yield Case("transpose", "transpose", "transpose", (x, blank(len(x)), width, height), 1,
                   x.reshape(height, width).T.copy().ravel(),
                   (ceildiv(width, tx), ceildiv(height, ty), 1), (tx, ty, 1))

    for threads in (17, 32, 64, 96, 128, THREADS):
        x = floats(threads * 3 - 1)
        expected = np.pad(x, (0, 1)).reshape(-1, threads).cumsum(1).ravel()[:-1]
        yield Case("block_scan", "block_scan", "block_scan", (x, blank(len(x)), len(x)),
                   1, expected, (3, 1, 1), (threads, 1, 1))

    for width in (1, 3, 16, 31, 32, 33, 45, 63, 64, 65, 97, *EXTRA_WIDTHS):
        rows = 137
        # Isolate extra widths so the original fixtures keep their exact inputs.
        source = np.random.default_rng(SEED + width) if width in EXTRA_WIDTHS else rng
        x = source.uniform(-5, 5, (rows, width)).astype(np.float32)
        exp = np.exp(x.astype(np.float64))
        expected = (exp / exp.sum(1, keepdims=True)).astype(np.float32)
        yield Case("softmax", "softmax", "softmax", (x.ravel(), blank(x.size), rows, width), 1,
                   expected.ravel(), (ceildiv(rows, THREADS), 1, 1))

    lengths = (0, 1, 31, 32, 127, 128, 129, 255, 256, 257, 511, 512, 513, 4097)
    offsets = np.cumsum([0, *lengths], dtype=np.uint32)
    x = floats(513)
    weights = floats(offsets[-1])
    cols = rng.integers(len(x), size=len(weights), dtype=np.uint32)
    expected = np.array([np.dot(weights[i:j], x[cols[i:j]]) for i, j in zip(offsets, offsets[1:])])
    for threads in (7, 17, 32, THREADS):
        ref = expected.copy()
        ref[threads:] = FILL
        yield Case("csr_spmv", "csr_spmv", "csr_spmv",
                   (offsets, cols, weights, x, blank(len(ref)), len(ref)), 4, ref,
                   (1, 1, 1), (threads, 1, 1))

    # Both tables and partial inputs cross the guarded schedule limits.
    for count, size, threads in ((8191, 9, 128), (8192, 1, 64), (8193, 2048, 128),
                                 (9001, 2049, 256), (262145, 513, 96), (40007, 253, 63)):
        keys = rng.integers(size + 5, size=count, dtype=np.uint32)
        blocks = ceildiv(count, threads) if threads != 63 else count // threads
        totals = np.bincount(keys[:blocks*threads], minlength=size)[:size].astype(np.uint32)
        start = np.full(size, np.iinfo(np.uint32).max - 1, dtype=np.uint32)
        yield Case("histogram", "histogram", "histogram", (keys, count, start, size), 2,
                   totals, (blocks, 1, 1), (threads, 1, 1), additive=True)

    yield from reduction_fixtures(floats, blank)

    # Half-block cutoff, full tiles, incomplete warps, partial and multiple blocks.
    shapes = ((16, 32, 1), (17, 32, 1), (31, 32, 1), (32, 32, 1), (33, 64, 1),
              (63, 63, 1), (64, 96, 1), (128, THREADS, 1), (129, THREADS, 1),
              (255, THREADS, 1), (256, THREADS, 1), (257, THREADS, 1), (257, THREADS, 2))
    for n, threads, blocks in shapes:
        matrix = floats(n * n).reshape(n, n)
        vector = floats(n)
        expected = (matrix.astype(np.float64) @ vector).astype(np.float32)
        expected[threads * blocks:] = FILL
        yield Case("matvec", "matrix", "matvec", (matrix.ravel(), vector, blank(n), n), 2,
                   expected, (blocks, 1, 1), (threads, 1, 1))


def reduction_fixtures(floats, blank):
    # Empty lanes and incomplete final chunks on both sides of the unroll boundary.
    threads, blocks = 61, 3
    stride = threads * blocks
    chunk = PIPELINE * stride
    for n in (1, stride - 1, stride, stride + 1, chunk - stride, chunk, chunk + stride + 1):
        x = floats(n)
        padded = np.pad(x, (0, (-n) % stride))
        expected = padded.reshape(-1, stride).sum(axis=0, dtype=np.float64).astype(np.float32)
        yield Case("grid_stride", "grid_stride", "partial_sums", (x, blank(stride), n), 1,
                   expected, (blocks, 1, 1), (threads, 1, 1))

    for n in (1, THREADS - 1, THREADS, THREADS + 1, 3 * THREADS - 1):
        x = floats(n)
        padded = np.pad(x, (0, (-n) % THREADS))
        expected = padded.reshape(-1, THREADS)[:, ::-1].flatten()[:n]
        yield Case("block_reverse", "block_reverse", "block_reverse",
                   (x, blank(n), n), 1, expected, (ceildiv(n, THREADS), 1, 1))

    # Vary both sides of the short-row cutoff and check an unlaunched suffix.
    for width, rows, threads in ((3, 1, 32), (33, 31, THREADS), (64, 32, THREADS),
                                 (1, 4096, 64), (7, 4095, 64), (16, 4097, 96),
                                 (31, 4201, 63), (32, 4201, 128), (33, 4567, 64),
                                 (63, 4321, 32), (64, 4321, 32), (65, 4321, 32),
                                 *((w, TREE_ROWS, THREADS) for w in TREE_WIDTHS)):
        x = floats(rows * width).reshape(rows, width)
        blocks = rows // threads if width == PARTIAL_WIDTH and rows > threads else ceildiv(rows, threads)
        norm = (x * x).sum(axis=1, dtype=np.float64).astype(np.float32)
        for name, expected in (("row_norm2", norm), ("row_max", x.max(axis=1))):
            expected[threads * blocks:] = FILL
            yield Case(name, "rows", name, (x.ravel(), blank(rows), rows, width),
                       1, expected, (blocks, 1, 1), (threads, 1, 1))


def extra_fixtures():
    # A separate RNG leaves the original validation and timing inputs intact.
    rng = np.random.default_rng(SEED)
    widths = (1, 7, 8, 9, 31, 32, 33, 63, 64, 65, 129)
    rows = 137  # Last block contains nine rows at a 128-thread launch.
    for width in widths:
        yield from row_cases(rng, rows, width, ((128, 2), (63, 3), (64, 2)))

    # Full tiles, partial tiles, unlaunched suffixes and scalar fallback.
    for n, tile, grid in ((95, 16, 6), (96, 16, 6), (97, 16, 7), (127, 16, 7),
                          (128, 16, 8), (129, 8, 17), (193, 16, 13), (256, 16, 16)):
        a, b = rng.integers(-8, 9, size=(2, n, n)).astype(np.float32) / 4
        product = (a.astype(np.float64) @ b).astype(np.float32)
        product[grid * tile:, :] = FILL
        product[:, grid * tile:] = FILL
        args = (a.ravel(), b.ravel(), np.full(product.size, FILL, np.float32), n)
        yield Case("matmul", "matrix", "matmul", args, 2, product.ravel(), (grid, grid, 1), (tile, tile, 1))

    # Exercise both ends of the prefetch interval and the grouped dispatch boundary.
    for width in TREE_WIDTHS:
        yield from row_cases(rng, TREE_ROWS, width, ((THREADS, ceildiv(TREE_ROWS, THREADS)),))
    boundary = 4096  # First full grid using the large-row schedule.
    for count in (boundary - 1, boundary, boundary + 1):
        yield from row_cases(rng, count, PARTIAL_WIDTH, ((THREADS, ceildiv(count, THREADS)),))


def statistics_fixtures():
    rng = np.random.default_rng(SEED)
    # Span grouped, tree and fallback paths. Include an unlaunched suffix.
    widths = (1, 7, 8, 9, *TREE_WIDTHS, 63, 64, 65, 129)
    rows = 137
    for width in widths:
        yield from statistics_cases(rng, rows, width, ((128, 2), (63, 3), (64, 2)))
    for count in (17, 4095, 4096, 4097):
        for width in (PARTIAL_WIDTH, 64):
            yield from statistics_cases(rng, count, width, ((THREADS, ceildiv(count, THREADS)),))


def column_fixtures():
    rng = np.random.default_rng(SEED)
    # Partial grids, odd blocks, tiny and multiple tiles, masked last tile.
    columns = 137
    launches = ((128, 2), (63, 3), (64, 2))
    for rows in (1, 7, 8, 9, 31, 32, 33, 64, 65, 129):
        yield from column_cases(rng, columns, rows, launches)


def check(driver, case, build):
    with ExitStack() as stack:
        buffers = Buffers(driver, stack, case)
        for arm in ("stock", "ftlc"):
            binary, record = image(build, driver.arch, case.source, arm)
            if arm == "ftlc" and "--cooperative" not in record["options"]:
                raise ValueError("expected a cooperative build")
            function = driver.function(stack, binary, case.entry)
            buffers.reset()
            driver.launch(function, case, buffers.params)
            driver.call("cuStreamSynchronize", driver.stream)
            buffers.verify(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", required=True, action="store_true")
    parser.add_argument("--build", required=True, type=Path)
    args = parser.parse_args()
    tested = 0
    with Driver() as driver:
        for case in chain(fixtures(), extra_fixtures(), statistics_fixtures(), column_fixtures()):
            print(json.dumps(dict(kernel=case.entry, grid=case.grid, block=case.block,
                                  scalars=[arg for arg in case.args if isinstance(arg, int)])), flush=True)
            check(driver, case, args.build)
            tested += 1
    if not tested:
        raise ValueError("empty fixture set")
    print("Verified", tested, "edge cases")


if __name__ == "__main__":
    main()
