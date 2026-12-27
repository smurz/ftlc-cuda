"""Standalone graph checks. No compiler, CUDA toolkit or device required."""

from dataclasses import replace
from pathlib import Path
import re
import unittest

from ftlc_cuda.backend import translate
from ftlc_cuda.ir import KernelBody, parse_blocks
from ftlc_cuda.patterns import HISTOGRAM
from ftlc_cuda.source import parse

SOURCE = (Path(__file__).resolve().parents[1] / "examples/histogram.cu").read_text()
KERNEL = parse(SOURCE)[-1]

# Deliberately non-canonical SSA order, inverted guard and split exit.
GRAPH = """
b42:
 %3:i64 = Arg #2
 %4:i32 = Arg #3
 %1:i64 = Arg #0
 %2:i32 = Arg #1
 %5:i32 = Arg #4
 %6:i32 = Arg #5
 %7:i32 = Arg #6
 %8:i32 = Mul %6, %5
 %9:i32 = Add %7, %8
 %10:i32 = Uge %9, %2
 CondBr %10, b55, b21
b21:
 Br b22
b22:
 %11:i64 = ZExt %9
 %12:i64 = Shl %11, 2
 %13:i64 = Add %12, %1
 %14:i32 = Load.i32 %13
 %15:i32 = Ugt %4, %14
 CondBr %15, b24, b29
b24:
 %16:i64 = ZExt %14
 %17:i64 = Shl %16, 2
 %18:i64 = Add %3, %17
 %19:i32 = Call @atomicAdd %18, 1
 Br b29
b29:
 Ret
b55:
 Ret
"""


def bind(graph, kernel=KERNEL):
    return HISTOGRAM.bind(KernelBody(parse_blocks(graph), kernel.inputs))


class MatchTests(unittest.TestCase):
    def test_graph_identity(self):
        expected = dict(src="p0", count="p1", bins="p2", size="p3")
        self.assertEqual(bind(GRAPH), expected)
        renamed = re.sub(r"([%b])(\d+)", lambda m: m[1] + str(100 + int(m[2])), GRAPH)
        self.assertEqual(bind(renamed), expected)
        # There is no source-text shortcut in either direction.
        kernel = replace(KERNEL, body="")
        ir = "func " + kernel.signature + " {\n" + GRAPH + "}\n"
        self.assertIn("red.shared.add", translate(ir, [kernel], "sm_89", cooperative=True))
        changed = ir.replace("@atomicAdd %18, 1", "@atomicAdd %18, 2")
        self.assertEqual(translate(changed, [KERNEL], "sm_89", cooperative=True),
                         translate(changed, [KERNEL], "sm_89"))

    def test_abi_types_and_order(self):
        changed = parse(SOURCE.replace("unsigned *bins", "int *bins"))[-1]
        self.assertIsNone(bind(GRAPH, changed))
        switched = GRAPH.replace("Arg #0", "Arg #2").replace("%3:i64 = Arg #2", "%3:i64 = Arg #0")
        self.assertEqual(bind(switched), dict(src="p2", bins="p0", count="p1", size="p3"))

    def test_reject_changed_graph(self):
        cases = (
            ("Uge", "Sge"), ("Ugt", "Uge"), ("%9, %2", "%9, %4"),
            ("b55, b21", "b21, b55"), ("b24, b29", "b24, b55\nb99:\n Ret"),
            ("Br b22", "Br b21"), ("Add %3", "Add %1"), ("Shl %11, 2", "Shl %11, 3"),
            ("ZExt %14", "SExt %14"), ("@atomicAdd", "@atomicMin"), ("%18, 1", "%18, 0"),
            ("Br b29", "Store.i32 %18, 1\n Br b29"),
            ("Br b29", "%25:i32 = Call @atomicAdd %18, 1\n Br b29"),
            ("Br b29", "%25:i32 = Load.i32 %18\n Br b29"),
            ("Br b29", "%25:i32 = Unexpected %18\n Br b29"),
            ("b55:\n Ret", "b55:\n Store.i32 %3, 1\n Ret"),
        )
        for before, after in cases:
            with self.subTest(change=after):
                self.assertIn(before, GRAPH)
                self.assertIsNone(bind(GRAPH.replace(before, after)))
