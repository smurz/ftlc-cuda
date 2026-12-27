"""Typed reduction loops, including FTLC's two-way peel and scalar cleanup."""

from .matching import Block, Pattern
from .patterns import INDEX, LANE, NEXT, THREADS, add, address, below, mul, read, write

STRIDE = mul("nctaid.x", THREADS)
STEP = add("k", STRIDE)
TOTAL = ("f32", "FAdd", "sum", "item")
STRIDED_SUM = Pattern(
    dict(src="float*", dst="float*", count="unsigned"),
    dict(
        entry=Block(below(INDEX, "count", ("sum", "0", INDEX), ("emit", "0"))),
        sum=Block(below(STEP, "count", ("sum", TOTAL, STEP), ("emit", TOTAL)),
                  phis=(("f32", "sum"), ("i32", "k")), effects=(read("item", "src", "k"),)),
        emit=Block(phis=(("f32", "result"),), effects=(write("dst", INDEX, "result"),)),
    ))

# A block reversal may read the original disjoint input directly.
REVERSE_SIZE = 256  # Static tile size of the complete reversal rule.
REVERSED = ("i32", "Sub", str(REVERSE_SIZE - 1), LANE)
REVERSE = Pattern(
    dict(src="float*", dst="float*", count="unsigned"),
    dict(
        entry=Block(below(INDEX, "count", ("load",), ("publish", "0"))),
        load=Block(("publish", "item"), effects=(read("item", "src", INDEX),)),
        publish=Block(below(INDEX, "count", ("copy",)), phis=(("f32", "value"),),
                      effects=((None, ("i64", "Syscall", "0", address("shared", LANE), "value")),
                               (None, ("i32", "Call", "@ftlc_barrier", "0")))),
        copy=Block(effects=(("peer", ("f32", "Syscall", "0", address("shared", REVERSED))),
                            write("dst", INDEX, "peer"))),
    ), shared=True)

ROW_START = mul(INDEX, "width")
MAX = ("f32", "Call", "@ftlc_max_f32", "previous", "item")
ROW_ARGUMENTS = dict(src="float*", dst="float*", rows="unsigned", width="unsigned")
ROW_MAX = Pattern(
    ROW_ARGUMENTS,
    dict(
        entry=Block(below(INDEX, "rows", ("first",))),
        first=Block(below("1", "width", ("maximum", "initial", "1"), ("emit", "initial")),
                    effects=(read("initial", "src", ROW_START),)),
        maximum=Block(below(NEXT, "width", ("maximum", "max", NEXT), ("emit", "max")),
                      phis=(("f32", "previous"), ("i32", "k")),
                      effects=(read("item", "src", add(ROW_START, "k")), ("max", MAX))),
        emit=Block(phis=(("f32", "result"),), effects=(write("dst", INDEX, "result"),)),
    ))


def dense_products(vector):
    # FTLC unrolls two products per iteration and leaves a scalar cleanup.
    width = "rows" if vector else "width"
    args = dict(src="float*", vec="float*", dst="float*", rows="unsigned") if vector else ROW_ARGUMENTS

    def operands(item, index):
        reads = (read(item, "src", add(mul(INDEX, width), index)),)
        return reads + (read(item + "_v", "vec", index),) if vector else reads

    def product(total, item):
        rhs = item + "_v" if vector else item
        return "f32", "FAdd", total, ("f32", "FMul", item, rhs)

    pair = product(product("sum", "x"), "y")
    tail = product("partial", "z")
    step = add("k", "2")
    last = add("j", "1")
    return Pattern(args, dict(
        entry=Block(below(INDEX, "rows", ("nonempty",))),
        nonempty=Block(below("0", width, ("check",), ("emit", "0"))),
        check=Block(below(width, "2", ("tail", "0", "0"), ("pairs", "0", "0"))),
        pairs=Block(below(step, add(width, "-1"), ("pairs", pair, step), ("remainder",)),
                    phis=(("f32", "sum"), ("i32", "k")),
                    effects=operands("x", "k") + operands("y", NEXT)),
        remainder=Block(below(step, width, ("tail", pair, step), ("emit", pair))),
        tail=Block(below(last, width, ("tail", tail, last), ("emit", tail)),
                   phis=(("f32", "partial"), ("i32", "j")), effects=operands("z", "j")),
        emit=Block(phis=(("f32", "result"),), effects=(write("dst", INDEX, "result"),)),
    ))


ROW_NORM = dense_products(vector=False)
MATVEC = dense_products(vector=True)
