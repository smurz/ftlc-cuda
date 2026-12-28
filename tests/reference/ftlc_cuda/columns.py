"""Coalesce across adjacent columns. Each lane accumulates one column."""

from .patterns import INDEX, add, mul
from .reduction_rules import ROW_DISTANCE, ROW_DOT, ROW_L1, ROW_MAX_ABS, ROW_NORM, ROW_START
from .reductions import paired_inputs, transform
from .row_rules import STATISTICS

DEPTH = 8  # Overlap independent transactions without keeping a full matrix tile live.
# The logical output count is still "rows" and reduction length is still "width"
# in the shared rule vocabulary. Only the input address expression changes.


def column_rule(rule):
    def rewrite(expr):
        if not isinstance(expr, tuple):
            return expr
        if len(expr) == 4 and expr[:3] == ("i32", "Add", ROW_START):
            return add(mul(expr[-1], "rows"), INDEX)
        return tuple(map(rewrite, expr))

    blocks = {key: block._replace(effects=rewrite(block.effects)) for key, block in rule.blocks.items()}
    return rule._replace(blocks=blocks)


COLUMNS = {
    "column_norm2": (column_rule(ROW_NORM), "norm"),
    "column_dot": (column_rule(ROW_DOT), "dot"),
    "column_distance2": (column_rule(ROW_DISTANCE), "distance"),
    "column_l1": (column_rule(ROW_L1), "abs_sum"),
    "column_max_abs": (column_rule(ROW_MAX_ABS), "abs_max"),
    **{key.replace("row_", "column_"): (column_rule(pattern), key) for key, pattern in STATISTICS.items()},
}


def column(operation):
    # Test the remaining length before advancing so even the last tile cannot wrap.
    yield """
        mad.lo.u32 %u_col, %u_block, %u_threads, %u_thread;
        setp.ge.u32 %p_exit, %u_col, %u_rows;
        @%p_exit ret;
        mov.f32 %f_total, 0f00000000;
        mov.u32 %u_base, %u_col;
        mov.u32 %u_left, %u_width;
    column_loop:
    """
    sources = [("src", "x")]
    if paired_inputs(operation):
        sources.append(("vec", "y"))
    for i in range(DEPTH):
        yield f"mad.lo.u32 %u_idx{i}, %u_rows, {i}, %u_base;"
        yield f"setp.gt.u32 %p_valid{i}, %u_left, {i};"
        for base, reg in sources:
            yield f"mad.wide.u32 %a_addr, %u_idx{i}, 4, %a_{base};"
            # Each supported map sends all-zero inputs to the reduction identity.
            yield f"mov.f32 %f_{reg}{i}, 0f00000000;"
            yield f"@%p_valid{i} ld.global.f32 %f_{reg}{i}, [%a_addr];"
    for i in range(DEPTH):
        yield from transform(operation, f"%f_x{i}", f"%f_y{i}")
    op = "max.f32" if operation in ("abs_max", "row_linf_distance") else "add.rn.f32"
    step = 1
    while step < DEPTH:
        for i in range(0, DEPTH, step * 2):
            yield f"{op} %f_x{i}, %f_x{i}, %f_x{i+step};"
        step *= 2
    yield f"""
        {op} %f_total, %f_total, %f_x0;
        setp.gt.u32 %p_more, %u_left, {DEPTH};
        sub.u32 %u_left, %u_left, {DEPTH};
        mad.lo.u32 %u_base, %u_rows, {DEPTH}, %u_base;
        @%p_more bra.uni column_loop;
        mad.wide.u32 %a_out, %u_col, 4, %a_dst;
        st.global.f32 [%a_out], %f_total;
        ret;
    """
