"""A shared launch ABI and bounded host-side checks for every arm."""

import ctypes as ct

import numpy as np

from .driver import PTR, U64

GUARD_BYTES = 256  # Preserve the 256-byte alignment of CUDA allocations.
CANARY = 0xA5  # Distinct from the sentinel and all expected outputs.


class Buffers:
    def __init__(self, driver, stack, case):
        self.driver = driver
        self.case = case
        self.arrays = {}
        self.values = [self.argument(stack, i, arg) for i, arg in enumerate(case.args)]
        self.params = (PTR * len(self.values))(*(ct.addressof(v) for v in self.values))

    def argument(self, stack, index, arg):
        if arg is None:
            return U64(0)
        if isinstance(arg, float):
            return ct.c_float(arg)
        if isinstance(arg, int) and 0 <= arg <= np.iinfo(np.uint32).max:
            return ct.c_uint32(arg)
        if not isinstance(arg, np.ndarray) or arg.dtype not in (np.float32, np.uint32, np.uint16):
            raise TypeError(f"unhandled argument {index}")
        if arg.ndim != 1 or not arg.size or not arg.flags.c_contiguous:
            raise ValueError(f"invalid buffer {index}")
        initial = np.full(arg.nbytes + 2 * GUARD_BYTES, CANARY, dtype=np.uint8)
        initial[GUARD_BYTES:-GUARD_BYTES] = arg.view(np.uint8)
        ptr = self.driver.malloc(stack, initial.nbytes)
        self.driver.upload(ptr, initial)
        self.arrays[index] = ptr, initial
        return U64(ptr.value + GUARD_BYTES)

    def reset(self):
        self.driver.upload(*self.arrays[self.case.out])

    def verify(self, count, *, intermediates=None):
        for index, (ptr, initial) in self.arrays.items():
            actual = np.empty_like(initial)
            self.driver.download(ptr, actual)
            if (np.any(actual[:GUARD_BYTES] != CANARY) or np.any(actual[-GUARD_BYTES:] != CANARY)):
                raise ValueError(f"damaged guard on argument {index}")
            if index == self.case.out:
                expected = self.case.result(count)
            elif intermediates is not None and index in intermediates:
                expected = intermediates[index]
            else:
                if not np.array_equal(actual, initial):
                    raise ValueError(f"modified input {index}")
                continue
            result = actual[GUARD_BYTES:-GUARD_BYTES].view(self.case.args[index].dtype)
            if expected.shape != result.shape or expected.dtype != result.dtype:
                raise ValueError("oracle shape or dtype mismatch")
            if index == self.case.out and self.case.entry == "softmax":
                self.case.verify_softmax(result)
                continue
            if not np.isfinite(result).all() or not np.array_equal(result, expected):
                i = int(np.flatnonzero((result != expected) | ~np.isfinite(result))[0])
                raise ValueError(f"{self.case.name}[{i}] after {count}: {result[i]} vs {expected[i]}")
