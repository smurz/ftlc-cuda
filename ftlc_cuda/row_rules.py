"""Typed map/reduce rules for finite, contiguous FP32 rows."""

from .matching import Block, Pattern
from .patterns import INDEX, NEXT, add, below, read, write
from .reduction_rules import ROW_ARGUMENTS, ROW_GUARD, ROW_START, paired_sum


def inputs(paired):
    return dict(ROW_ARGUMENTS, vec="float*") if paired else ROW_ARGUMENTS


def loads(item, index, paired):
    offset = add(ROW_START, index)
    result = (read(item, "src", offset),)
    if paired:
        result += (read(item + "_y", "vec", offset),)
    return result


def multiply(left, right):
    return "f32", "FMul", left, right


def moment(factor, *, paired=False):
    # Pure arithmetic is peeled two elements at a time in FTLC 0.4.26.
    def operands(item, index):
        return loads(item, index, paired)

    def term(item):
        square = multiply(item, item)
        return multiply(square, factor(item, square))

    return paired_sum(inputs(paired), ROW_GUARD, "width", INDEX, operands, term)


def call(left, right, *, minimum=False):
    return "f32", "Call", "@ftlc_min_f32" if minimum else "@ftlc_max_f32", left, right


def mapped_sum(effects, *, paired=True, squared=False, peak=False):
    # Opaque calls remain ordered effects, including the negation for absolute values.
    events = loads("x", "k", paired) + effects
    term = multiply("value", "value") if squared else "value"
    total = "f32", "FAdd", "sum", term
    if peak:
        events += (("peak", call("sum", term)),)
        total = "peak"
    return Pattern(inputs(paired), dict(
        **ROW_GUARD,
        nonempty=Block(below("0", "width", ("loop", "0", "0"), ("emit", "0"))),
        loop=Block(below(NEXT, "width", ("loop", total, NEXT), ("emit", total)),
                   phis=(("f32", "sum"), ("i32", "k")), effects=events),
        emit=Block(phis=(("f32", "result"),), effects=(write("dst", INDEX, "result"),)),
    ))


def magnitude(value):
    return (("negative", ("f32", "FNeg", value)), ("value", call(value, "negative")))


DISTANCE = magnitude(("f32", "FSub", "x", "x_y"))
POSITIVE = (("value", call("x", "0")),)
STATISTICS = {
    "row_l1_distance": mapped_sum(DISTANCE),
    "row_linf_distance": mapped_sum(DISTANCE, peak=True),
    "row_abs_dot": mapped_sum(magnitude(multiply("x", "x_y"))),
    "row_relu_sum": mapped_sum(POSITIVE, paired=False),
    "row_relu_norm2": mapped_sum(POSITIVE, paired=False, squared=True),
    "row_moment3": moment(lambda item, square: item),
    "row_moment4": moment(lambda item, square: square),
    "row_weighted_norm2": moment(lambda item, square: item + "_y", paired=True),
    "row_sum_min": mapped_sum((("value", call("x", "x_y", minimum=True)),)),
    "row_sum_max": mapped_sum((("value", call("x", "x_y")),)),
}
