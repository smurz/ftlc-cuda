"""Independent references for the additional CUDA features."""

import numpy as np

# Nonmultiples of the tile side, bounded to keep cubic work manageable.
MATRIX_SIDE = {"edge": 17, "small": 65, "large": 193}
ROW_WIDTH = 33  # Include one more element than a warp.
MIX_WEIGHT = 0.25  # Representable in binary without rounding.
HALF_BITS = 16  # BF16 is the rounded upper half of FP32.
STORAGE_SENTINEL = 0x7FFF  # Outside the finite conversion outputs.


def storage_cases(case, x, grid, output, rng):
    n = x.size
    # Exercise both sides of rounding boundaries and exact ties.
    source = rng.uniform(-8, 8, n).astype(np.float32)
    ties = [0, -0.0, 1 + 2**-8, 1 + 3 * 2**-8, 1 + 2**-11, 1 + 3 * 2**-11, 2**-22]
    source[:len(ties)] = ties
    half = source.astype(np.float16)
    bits = source.view(np.uint32)
    upper = bits >> HALF_BITS
    lower = bits & ((1 << HALF_BITS) - 1)
    midpoint = 1 << (HALF_BITS - 1)
    round_up = (lower > midpoint) | ((lower == midpoint) & ((upper & 1) != 0))
    bfloat = (upper + round_up).astype(np.uint16)
    expanded = (bfloat.astype(np.uint32) << HALF_BITS).view(np.float32)
    for fmt, packed, decoded in (("half", half.view(np.uint16), half.astype(np.float32)),
                                 ("bfloat", bfloat, expanded)):
        name = "pack_" + fmt
        dest = np.full(n, STORAGE_SENTINEL, np.uint16)
        yield case(name, "conversions", name, (source, dest, n), 1, packed, grid)
        name = "unpack_" + fmt
        yield case(name, "conversions", name, (packed, output(n), n), 1, decoded, grid)


def extended(size, x, y, floats, output, rng):
    from .cases import Case, THREADS, TILE, ceildiv

    n = len(x)
    grid = (ceildiv(n, THREADS), 1, 1)

    def vector(name, source, expected, *args):
        return Case(name, source, name, (*args, output(n), n), len(args), expected, grid)

    blocks = np.pad(x, (0, (-n) % THREADS)).reshape(-1, THREADS)
    yield vector("block_reverse", "block_reverse", blocks[:, ::-1].flatten()[:n], x)
    yield vector("block_scan", "block_scan", blocks.cumsum(1, dtype=np.float64).astype(np.float32).ravel()[:n], x)
    points = np.column_stack((x, y)).ravel()
    yield vector("lengths2", "record_math", x*x + y*y, points)
    yield vector("project", "record_math", 2*x - y, points)
    yield vector("relu", "elementwise", np.maximum(0, x), x)
    yield vector("relu_backward", "elementwise", np.where(x > 0, y, 0), x, y)
    yield vector("clamp_unit", "elementwise", np.clip(x, -1, 1), x)
    yield vector("squared_error", "elementwise", (x-y)**2, x, y)
    yield Case("mix", "elementwise", "mix", (x, y, output(n), MIX_WEIGHT, n), 2,
               y + MIX_WEIGHT * (x-y), grid)
    yield vector("laplacian", "stencil", np.diff(np.pad(x, 1), n=2), x)

    perm = rng.permutation(n).astype(np.uint32)
    yield vector("gather", "indexed", x[perm], x, perm)
    scattered = np.empty_like(x)
    scattered[perm] = x
    yield vector("scatter", "indexed", scattered, x, perm)
    distance = np.bitwise_count(perm ^ np.arange(n, dtype=np.uint32)).astype(np.uint32)
    yield Case("hamming", "indexed", "hamming",
               (perm, np.arange(n, dtype=np.uint32), np.full(n, n, np.uint32), n), 2, distance, grid)

    side = MATRIX_SIDE[size]
    a = floats(side * side).reshape(side, side)
    b = floats(side * side).reshape(side, side)
    mat = (a.astype(np.float64) @ b).astype(np.float32)
    tiles = ceildiv(side, TILE)
    yield Case("matmul", "matrix", "matmul", (a.ravel(), b.ravel(), output(mat.size), side),
               2, mat.ravel(), (tiles, tiles, 1), (TILE, TILE, 1))
    mv = (a.astype(np.float64) @ b[0]).astype(np.float32)
    yield Case("matvec", "matrix", "matvec", (a.ravel(), b[0], output(side), side), 2,
               mv, (ceildiv(side, THREADS), 1, 1))

    rows = ceildiv(n, ROW_WIDTH)
    data = floats(rows * ROW_WIDTH).reshape(rows, ROW_WIDTH)
    row_grid = (ceildiv(rows, THREADS), 1, 1)
    norm = np.sum(data**2, axis=1, dtype=np.float64).astype(np.float32)
    for name, ref in (("row_norm2", norm), ("row_max", data.max(axis=1))):
        yield Case(name, "rows", name, (data.ravel(), output(rows), rows, ROW_WIDTH), 1, ref, row_grid)
    exp = np.exp(data.astype(np.float64))
    probabilities = (exp / exp.sum(axis=1, keepdims=True)).astype(np.float32)
    yield Case("softmax", "softmax", "softmax", (data.ravel(), output(data.size), rows, ROW_WIDTH),
               1, probabilities.ravel(), row_grid)
    yield from storage_cases(Case, x, grid, output, rng)
