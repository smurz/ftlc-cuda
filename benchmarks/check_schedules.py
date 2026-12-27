"""Independent GPU edge checks for cooperative lowering. No timing results."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np

from .buffers import Buffers
from .cases import Case, ceildiv
from .driver import Driver
from .run import image

FILL = -9999.0  # Distinguish skipped writes from valid zero outputs.
SEED = 0xADA  # Reproducible fixtures separate from timed runs.
THREADS = 256  # Maximum supported by the scan example.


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

    for width in (1, 3, 16, 31, 32, 33, 45, 63, 64, 65, 97):
        rows = 137
        x = rng.uniform(-5, 5, (rows, width)).astype(np.float32)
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
        for case in fixtures():
            print(json.dumps(dict(kernel=case.entry, grid=case.grid, block=case.block,
                                  scalars=[arg for arg in case.args if isinstance(arg, int)])), flush=True)
            check(driver, case, args.build)
            tested += 1
    if not tested:
        raise ValueError("empty fixture set")
    print("Verified", tested, "edge cases")


if __name__ == "__main__":
    main()
