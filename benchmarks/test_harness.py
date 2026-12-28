"""CPU fault injection for benchmark readers and the launch ABI."""

from contextlib import ExitStack
from copy import deepcopy
import unittest

try:
    import numpy as np
except ImportError:
    np = None

if np is not None:
    from .confirm import statistics
    from .buffers import Buffers, GUARD_BYTES
    from .cases import cases
    from .distances import SUITES
    from .driver import U64
    from .report import validate
    from .run import orders


class Memory:
    def __init__(self):
        self.memory = {}

    def malloc(self, stack, size):
        return U64(len(self.memory) + 1)

    def upload(self, ptr, data):
        self.memory[ptr.value] = data.copy()

    def download(self, ptr, data):
        data[:] = self.memory[ptr.value]


@unittest.skipIf(np is None, "install numpy>=2 to run the benchmark tests")
class Fixtures(unittest.TestCase):
    def test_buffers(self):
        for case in cases("edge", 0):
            with self.subTest(case=case.name), ExitStack() as stack:
                fake = Memory()
                buffers = Buffers(fake, stack, case)
                ptr = buffers.arrays[case.out][0].value
                actual = fake.memory[ptr]
                result = actual[GUARD_BYTES:-GUARD_BYTES].view(case.expected.dtype)
                result[:] = case.result(2)
                buffers.verify(2)
                actual[-1] ^= 1
                with self.assertRaisesRegex(ValueError, "guard"):
                    buffers.verify(2)
                actual[-1] ^= 1
                result[0] = result[0] + 1
                with self.assertRaises((ValueError, AssertionError)):
                    buffers.verify(2)
                buffers.reset()
                for i, (ptr, _) in buffers.arrays.items():
                    if i != case.out and i < case.out:
                        fake.memory[ptr.value][GUARD_BYTES] ^= 1
                        with self.assertRaisesRegex(ValueError, "input"):
                            buffers.verify(2)
                        break

    def test_separate_suites(self):
        original = list(SUITES["original"]("edge", 0))
        extra = list(SUITES["distances"]("edge", 0))
        statistics = list(SUITES["statistics"]("edge", 0))
        self.assertEqual(len(original), 33)
        self.assertEqual(len({c.entry for c in statistics}), 10)
        self.assertTrue({c.name for c in original + extra}.isdisjoint(c.name for c in statistics))
        for case in statistics:
            self.assertEqual(case.source, "extra/statistics")
            self.assertTrue(np.isfinite(case.expected).all())
        self.assertEqual({case.entry for case in extra},
                         {"row_dot", "row_distance2", "row_l1", "row_max_abs"})
        self.assertTrue({case.name for case in original}.isdisjoint(case.name for case in extra))
        for case in extra:
            self.assertTrue(np.all(case.args[case.out] != case.expected))
            self.assertEqual(case.args[-1], 33)
            self.assertEqual(case.grid, (1, 1, 1))

    def test_balance(self):
        for arms in [("a", "b"), ("a", "b", "c")]:
            rows = list(orders(arms, 12))
            for column in zip(*rows):
                self.assertEqual({column.count(a) for a in arms}, {len(rows)//len(arms)})
            self.assertTrue(all(a == b[::-1] for a, b in zip(rows[::2], rows[1::2])))

    def test_confirmation_orders(self):
        arms = ("stock", "ftlc", "guarded")
        samples = [{"stock": 2 if seq.index("stock") < seq.index("ftlc") else 1,
                    "ftlc": 1, "guarded": 7} for seq in orders(arms, 12)]
        # The diagnostic follows relative arm order even in the three-arm permutation.
        report = statistics([(size + "/affine", "affine", samples)
                             for size in ("edge", "small", "large")])
        self.assertAlmostEqual(report["stock_first"], 2)
        self.assertAlmostEqual(report["ftlc_first"], 1)
        self.assertAlmostEqual(report["min_leave_one_cycle_out"], 1.5)

    def test_incomplete_series(self):
        arms = ["stock", "ftlc"]
        key = "edge/saxpy"
        rows = [dict(event="start", keys=[key], seed=0, pairs=6, reference=arms[0], arch="sm_89",
                     check_only=False, batch=4, time=1),
                dict(event="case", key=key, arms=arms, entry="saxpy", source="saxpy",
                     outputs=1025, grid=[5, 1, 1], block=[256, 1, 1])]
        for arm in arms:
            build = dict(tool=arm, kernel_file="saxpy.cu", arch="sm_89", seconds=1, sha256="0"*64)
            rows.extend([dict(event="load", arm=arm, build=build), dict(event="direct", arm=arm)])
        rows.extend(dict(event="warm", arm=a) for a in arms)
        for i, order in enumerate(orders(arms, 6)):
            rows.append(dict(event="pair", order=order, index=i, us={"stock": 2, "ftlc": 1}))
        rows.extend([dict(event="verified", key=key), dict(event="complete", count=1, time=2)])
        self.assertEqual(len(validate(rows)[1]), 1)
        with self.assertRaisesRegex(ValueError, "unknown case"):
            validate([dict(rows[0], suite="distances"), *rows[1:]])
        for invalid in ([], rows[:-1], rows[1:], rows + [{"event": "FAIL"}], rows[:-3]+rows[-2:]):
            with self.assertRaises(ValueError):
                validate(invalid)
        for bad in (0, -1, float("nan")):
            invalid = deepcopy(rows)
            invalid[-3]["us"]["ftlc"] = bad
            with self.assertRaises(ValueError):
                validate(invalid)
