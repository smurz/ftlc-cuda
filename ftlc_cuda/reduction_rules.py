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


def paired_sum(args, bounds, width, output, operands, term):
    # FTLC emits a two-term loop with a separate scalar cleanup.
    def product(total, item):
        return "f32", "FAdd", total, term(item)

    pair = product(product("sum", "x"), "y")
    tail = product("partial", "z")
    step = add("k", "2")
    last = add("j", "1")
    return Pattern(args, dict(
        **bounds,
        nonempty=Block(below("0", width, ("check",), ("emit", "0"))),
        check=Block(below(width, "2", ("tail", "0", "0"), ("pairs", "0", "0"))),
        pairs=Block(below(step, add(width, "-1"), ("pairs", pair, step), ("remainder",)),
                    phis=(("f32", "sum"), ("i32", "k")),
                    effects=operands("x", "k") + operands("y", NEXT)),
        remainder=Block(below(step, width, ("tail", pair, step), ("emit", pair))),
        tail=Block(below(last, width, ("tail", tail, last), ("emit", tail)),
                   phis=(("f32", "partial"), ("i32", "j")), effects=operands("z", "j")),
        emit=Block(phis=(("f32", "result"),), effects=(write("dst", output, "result"),)),
    ))


ROW_GUARD = dict(entry=Block(below(INDEX, "rows", ("nonempty",))))


def dense_products(*, vector=False, paired=False, distance=False):
    width = "rows" if vector else "width"
    args = ROW_ARGUMENTS.copy()
    if vector:
        del args["width"]
    if vector or paired:
        args["vec"] = "float*"

    def operands(item, index):
        offset = add(mul(INDEX, width), index)
        reads = (read(item, "src", offset),)
        if vector or paired:
            reads += (read(item + "_v", "vec", index if vector else offset),)
        return reads

    def term(item):
        rhs = item + "_v" if vector or paired else item
        if distance:
            item = rhs = ("f32", "FSub", item, rhs)
        return "f32", "FMul", item, rhs

    return paired_sum(args, ROW_GUARD, width, INDEX, operands, term)


def absolute(maximum):
    effects = (read("x", "src", add(ROW_START, "k")),
               ("negative", ("f32", "FNeg", "x")),
               ("value", ("f32", "Call", "@ftlc_max_f32", "x", "negative")))
    if maximum:
        effects += (("peak", ("f32", "Call", "@ftlc_max_f32", "sum", "value")),)
    total = "peak" if maximum else ("f32", "FAdd", "sum", "value")
    return Pattern(ROW_ARGUMENTS, dict(
        **ROW_GUARD,
        nonempty=Block(below("0", "width", ("loop", "0", "0"), ("emit", "0"))),
        loop=Block(below(NEXT, "width", ("loop", total, NEXT), ("emit", total)),
                   phis=(("f32", "sum"), ("i32", "k")), effects=effects),
        emit=Block(phis=(("f32", "result"),), effects=(write("dst", INDEX, "result"),)),
    ))


ROW_NORM = dense_products()
MATVEC = dense_products(vector=True)
ROW_DOT = dense_products(paired=True)
ROW_DISTANCE = dense_products(paired=True, distance=True)
ROW_L1 = absolute(False)
ROW_MAX_ABS = absolute(True)
