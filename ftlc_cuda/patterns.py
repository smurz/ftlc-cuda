"""Complete IR rules for the five guarded cooperative schedules.

An edge is a destination followed by its incoming phi values. An empty edge
returns. Tuples in expressions encode (result type, opcode, operands...).
"""

from .matching import Block, Branch, Pattern

# All five schedules operate on four-byte elements.
WORD_SHIFT = "2"
LANE = "tid.x"
THREADS = "ntid.x"


def add(x, y, kind="i32"):
    return kind, "Add", x, y


def mul(x, y, kind="i32"):
    return kind, "Mul", x, y


def address(base, index, wide=False):
    offset = index if wide else ("i64", "ZExt", index)
    return add(base, ("i64", "Shl", offset, WORD_SHIFT), "i64")


def read(name, base, index, wide=False):
    return name, ("f32", "Load.sf32", address(base, index, wide))


def write(base, index, value, wide=False):
    return None, ("", "Store.f32", address(base, index, wide), value)


def below(x, y, yes, no=()):
    return Branch(("Ult", x, y), yes, no)


INDEX = add(mul("ctaid.x", THREADS), LANE)
HISTOGRAM = Pattern(
    dict(src="unsigned*", count="unsigned", bins="unsigned*", size="unsigned"),
    dict(
        entry=Block(below(INDEX, "count", ("lookup",))),
        lookup=Block(below("key", "size", ("increment",)),
                     effects=(("key", ("i32", "Load.i32", address("src", INDEX))),)),
        increment=Block(effects=(
            (None, ("i32", "Call", "@atomicAdd", address("bins", "key"), "1")),)),
    ))


def matrix(base, row, stride, col):
    return address(base, add(mul(row, stride, "i64"), col, "i64"), wide=True)


X = ("i64", "SExt", INDEX)
Y = ("i64", "SExt", add(mul("ctaid.y", "ntid.y"), "tid.y"))
WIDTH = ("i64", "SExt", "width")
HEIGHT = ("i64", "SExt", "height")
TRANSPOSE = Pattern(
    dict(src="float*", dst="float*", width="int", height="int"),
    dict(
        entry=Block(Branch(("Slt", X, WIDTH), ("check_y",), ())),
        check_y=Block(Branch(("Slt", Y, HEIGHT), ("copy",), ())),
        copy=Block(effects=(
            ("element", ("f32", "Load.sf32", matrix("src", Y, WIDTH, X))),
            (None, ("", "Store.f32", matrix("dst", X, HEIGHT, Y), "element")))),
    ))

NEXT = add("k", "1")
DOT = ("f32", "FAdd", "sum", ("f32", "FMul", "weight", "element"))
SPARSE_DOT = Pattern(
    dict(offsets="unsigned*", columns="unsigned*", weights="float*", vector="float*",
         dst="float*", rows="unsigned"),
    dict(
        entry=Block(below(INDEX, "rows", ("bounds",))),
        bounds=Block(below("start", "end", ("dot", "0", "start"), ("emit", "0")),
                     effects=(("end", ("i32", "Load.i32", address("offsets", add(INDEX, "1")))),
                              ("start", ("i32", "Load.i32", address("offsets", INDEX))))),
        dot=Block(below(NEXT, "end", ("dot", DOT, NEXT), ("emit", DOT)),
                  phis=(("f32", "sum"), ("i32", "k")),
                  effects=(read("weight", "weights", "k"),
                           ("column", ("i64", "Load.i32", address("columns", "k"))),
                           read("element", "vector", "column", wide=True))),
        emit=Block(phis=(("f32", "result"),), effects=(write("dst", INDEX, "result"),)),
    ))


def exponent(result, index, item):
    return (read(item, "input", add(START, index)),
            (result, ("f32", "Call", "@ftlc_exp_f32", ("f32", "FSub", item, "high"))))


START = mul(INDEX, "width")
SUM = ("f32", "FAdd", "sum", "exp")
SUM_NEXT = add("sum_k", "1")
OUT_NEXT = add("out_k", "1")
NORMALIZE_EXP = Pattern(
    dict(input="float*", output="float*", rows="unsigned", width="unsigned"),
    dict(
        entry=Block(below(INDEX, "rows", ("first",))),
        first=Block(below("1", "width", ("maximum", "initial", "1"), ("check", "initial")),
                    effects=(read("initial", "input", START),)),
        maximum=Block(below(NEXT, "width", ("maximum", "max", NEXT), ("check", "max")),
                      phis=(("f32", "previous"), ("i32", "k")),
                      effects=(read("item", "input", add(START, "k")),
                               ("max", ("f32", "Call", "@ftlc_max_f32", "previous", "item")))),
        check=Block(below("0", "width", ("total", "0", "0")), phis=(("f32", "high"),)),
        total=Block(below(SUM_NEXT, "width", ("total", SUM, SUM_NEXT), ("finish", SUM)),
                    phis=(("f32", "sum"), ("i32", "sum_k")), effects=exponent("exp", "sum_k", "sum_item")),
        finish=Block(("normalize", "0"), phis=(("f32", "divisor"),)),
        normalize=Block(below(OUT_NEXT, "width", ("normalize", OUT_NEXT)),
                        phis=(("i32", "out_k"),),
                        effects=(*exponent("numerator", "out_k", "out_item"),
                                 write("output", add(START, "out_k"),
                                       ("f32", "FDiv", "numerator", "divisor")))),
    ))

BARRIER = (None, ("i32", "Call", "@ftlc_barrier", "0"))
DOUBLE = ("i32", "Shl", "offset", "1")
NEIGHBOR = address("shared", ("i32", "Sub", LANE, "offset"))
INCLUSIVE_SCAN = Pattern(
    dict(src="float*", dst="float*", count="unsigned"),
    dict(
        entry=Block(below(INDEX, "count", ("load",), ("init", "0"))),
        load=Block(("init", "item"), effects=(read("item", "src", INDEX),)),
        init=Block(below("1", THREADS, ("publish", "initial", "1"), ("check", "initial")),
                   phis=(("f32", "initial"),)),
        publish=Block(below(LANE, "offset", ("sync", "sum"), ("accumulate",)),
                      phis=(("f32", "sum"), ("i32", "offset")),
                      effects=((None, ("i64", "Syscall", "0", address("shared", LANE), "sum")),
                               BARRIER)),
        accumulate=Block(("sync", ("f32", "FAdd", "sum", "left")),
                         effects=(("left", ("f32", "Syscall", "0", NEIGHBOR)),)),
        sync=Block(below(DOUBLE, THREADS, ("publish", "updated", DOUBLE), ("check", "updated")),
                   phis=(("f32", "updated"),), effects=(BARRIER,)),
        check=Block(below(INDEX, "count", ("emit",)), phis=(("f32", "result"),)),
        emit=Block(effects=(write("dst", INDEX, "result"),)),
    ), shared=True)
