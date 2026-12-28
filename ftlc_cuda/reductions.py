"""Guarded PTX for streaming sums, dense row reductions and tile reversal."""

from .intrinsics import f32
from .reduction_rules import REVERSE_SIZE
from .row_rules import STATISTICS
from .warp import DENSE_GROUP, DENSE_LIMIT, WARP, advance, reduce_warp, row_grid

# Pipeline independent reads without exceeding the register budget.
STREAM_DEPTH = 16
TAIL_DEPTH = 8  # Keep predicated loads within a small register window.
INDEX_LIMIT = (1 << 31) - 1  # Reserve the upper half for the final speculative index.
MIN_DENSE_ROWS = 4096  # Avoid serializing several rows per group on small grids.
PREFETCH_WIDTH = WARP + DENSE_GROUP  # One full warp of values plus a short predicated tail.


def reverse_tile():
    # Disjoint inputs let a lane read its reflected partner without a barrier.
    yield f"""
        setp.ne.u32 %p_bad, %u_threads, {REVERSE_SIZE};
        @%p_bad bra.uni ftlc_scalar;
        mad.lo.u32 %u_i, %u_block, %u_threads, %u_thread;
        setp.ge.u32 %p_out, %u_i, %u_count;
        @%p_out ret;
        xor.b32 %u_j, %u_i, {REVERSE_SIZE-1};
        setp.lt.u32 %p_live, %u_j, %u_count;
        mad.wide.u32 %a_in, %u_j, 4, %a_src;
        mov.b32 %u_val, 0;
        @%p_live ld.global.b32 %u_val, [%a_in];
        mad.wide.u32 %a_out, %u_i, 4, %a_dst;
        st.global.b32 [%a_out], %u_val;
        ret;
    """


def strided_sum():
    # Keep the source's addition order. Bound the lookahead before 32-bit indexing.
    yield f"""
        mul.hi.u32 %u_high, %u_blocks, %u_threads;
        setp.ne.u32 %p_bad, %u_high, 0;
        @%p_bad bra.uni ftlc_scalar;
        mul.lo.u32 %u_stride, %u_blocks, %u_threads;
        setp.gt.u32 %p_bad, %u_stride, {INDEX_LIMIT // STREAM_DEPTH};
        @%p_bad bra.uni ftlc_scalar;
        setp.gt.u32 %p_bad, %u_count, {INDEX_LIMIT};
        @%p_bad bra.uni ftlc_scalar;
        mul.lo.u32 %u_step, %u_stride, {STREAM_DEPTH};
        mad.lo.u32 %u_i, %u_block, %u_threads, %u_thread;
        mad.wide.u32 %a_out, %u_i, 4, %a_dst;
        mov.f32 %f_total, 0f00000000;
        setp.gt.u32 %p_many, %u_count, %u_stride;
        @%p_many bra.uni stream_loop;
        setp.lt.u32 %p_first, %u_i, %u_count;
        mad.wide.u32 %a_first, %u_i, 4, %a_src;
        @%p_first ld.global.f32 %f_total, [%a_first];
        st.global.f32 [%a_out], %f_total;
        ret;
    stream_loop:
        add.u32 %u_next, %u_i, %u_step;
        sub.u32 %u_last, %u_next, %u_stride;
        setp.ge.u32 %p_tail, %u_last, %u_count;
        @%p_tail bra stream_tail;
    """
    yield from stream_chunk(STREAM_DEPTH, False)
    yield """
        mov.u32 %u_i, %u_next;
        bra stream_loop;
    stream_tail:
        setp.ge.u32 %p_empty, %u_i, %u_count;
        @%p_empty bra stream_done;
    """
    yield from stream_chunk(TAIL_DEPTH, True)
    yield f"""
        mad.lo.u32 %u_i, %u_stride, {TAIL_DEPTH}, %u_i;
        bra stream_tail;
    stream_done:
        st.global.f32 [%a_out], %f_total;
        ret;
    """


def stream_chunk(depth, tail):
    # Check the last index once for a full group. Predicate individual tail reads.
    for i in range(depth):
        yield f"mad.lo.u32 %u_idx{i}, %u_stride, {i}, %u_i;"
        if tail:
            yield f"setp.lt.u32 %p_live{i}, %u_idx{i}, %u_count;"
        yield f"mad.wide.u32 %a_at{i}, %u_idx{i}, 4, %a_src;"
        guard = f"@%p_live{i} " if tail else ""
        yield f"{guard}ld.global.f32 %f_x{i}, [%a_at{i}];"
    for i in range(depth):
        guard = f"@%p_live{i} " if tail else ""
        yield f"{guard}add.rn.f32 %f_total, %f_total, %f_x{i};"


def row_norm():
    yield from dense_row("norm")


def row_max():
    yield from dense_row("max")


def paired_inputs(operation):
    if operation in STATISTICS:
        return "vec" in STATISTICS[operation].parameters
    return operation in ("dot", "distance")


def transform(operation, value, peer):
    if operation in ("row_l1_distance", "row_linf_distance", "row_abs_dot"):
        opcode = "mul" if operation == "row_abs_dot" else "sub"
        yield f"{opcode}.rn.f32 {value}, {value}, {peer};"
        yield f"abs.f32 {value}, {value};"
    elif operation in ("row_sum_min", "row_sum_max"):
        opcode = "min" if operation == "row_sum_min" else "max"
        yield f"{opcode}.f32 {value}, {value}, {peer};"
    elif operation in ("row_relu_sum", "row_relu_norm2"):
        yield f"max.f32 {value}, {value}, 0f00000000;"
    elif operation in ("row_moment3", "row_moment4", "row_weighted_norm2"):
        yield f"mul.rn.f32 %f_square, {value}, {value};"
        factor = {"row_moment3": value, "row_moment4": "%f_square", "row_weighted_norm2": peer}
        yield f"mul.rn.f32 {value}, %f_square, {factor[operation]};"
    elif operation == "distance":
        yield f"sub.rn.f32 {value}, {value}, {peer};"
    if operation in ("norm", "distance", "row_relu_norm2"):
        yield f"mul.rn.f32 {value}, {value}, {value};"
    elif operation == "dot":
        yield f"mul.rn.f32 {value}, {value}, {peer};"
    elif operation in ("abs_sum", "abs_max"):
        yield f"abs.f32 {value}, {value};"


def prefetched_row(operation, neutral, op):
    # Medium grids favor one row per thread. Overlap reads, then reduce as a tree.
    yield f"""
        setp.lt.u32 %p_short, %u_width, {WARP};
        @%p_short bra.uni ftlc_scalar;
        setp.gt.u32 %p_wide, %u_width, {PREFETCH_WIDTH};
        @%p_wide bra.uni ftlc_scalar;
        mad.lo.u32 %u_row, %u_block, %u_threads, %u_thread;
        setp.ge.u32 %p_exit, %u_row, %u_rows;
        @%p_exit ret;
        mul.lo.u32 %u_base, %u_row, %u_width;
    """
    paired = paired_inputs(operation)
    for i in range(PREFETCH_WIDTH):
        guard = ""
        if i >= WARP:
            yield f"mov.f32 %f_v{i}, {neutral};"
            yield f"setp.gt.u32 %p_live, %u_width, {i};"
            guard = "@%p_live "
        yield f"add.u32 %u_k, %u_base, {i};"
        yield "mad.wide.u32 %a_in, %u_k, 4, %a_src;"
        yield f"{guard}ld.global.f32 %f_v{i}, [%a_in];"
        if paired:
            if guard:
                yield f"mov.f32 %f_y{i}, {neutral};"
            yield "mad.wide.u32 %a_rhs, %u_k, 4, %a_vec;"
            yield f"{guard}ld.global.f32 %f_y{i}, [%a_rhs];"
    for i in range(PREFETCH_WIDTH):
        yield from transform(operation, f"%f_v{i}", f"%f_y{i}")
    step = 1
    while step < PREFETCH_WIDTH:
        for i in range(0, PREFETCH_WIDTH - step, step * 2):
            yield f"{op} %f_v{i}, %f_v{i}, %f_v{i+step};"
        step *= 2
    yield """
        mad.wide.u32 %a_out, %u_row, 4, %a_dst;
        st.global.f32 [%a_out], %f_v0;
        ret;
    """


def row_l1():
    yield from dense_row("abs_sum")


def row_max_abs():
    yield from dense_row("abs_max")


def row_dot():
    yield from dense_row("dot")


def row_distance2():
    yield from dense_row("distance")


def dense_row(operation):
    neutral = f32("-inf") if operation == "max" else f32("0")
    op = "max.f32" if operation in ("max", "abs_max", "row_linf_distance") else "add.rn.f32"
    yield f"""
        shr.u32 %u_groups, %u_threads, {DENSE_GROUP.bit_length()-1};
        setp.gt.u32 %p_multi, %u_rows, %u_groups;
        setp.lt.and.u32 %p_bad, %u_rows, {MIN_DENSE_ROWS}, %p_multi;
        @!%p_bad bra.uni grouped_row;
    """
    yield from prefetched_row(operation, neutral, op)
    yield "grouped_row:"
    yield from grouped(operation, neutral, op)


def grouped(operation, neutral, op):
    paired = paired_inputs(operation)
    yield f"""
        setp.gt.u32 %p_bad, %u_width, {DENSE_LIMIT};
        @%p_bad bra.uni ftlc_scalar;
        setp.eq.u32 %p_bad, %u_width, 0;
        @%p_bad bra.uni ftlc_scalar;
    """
    yield from row_grid(DENSE_GROUP)
    yield f"mov.f32 %f_total, {neutral};"
    for i in range(DENSE_LIMIT // DENSE_GROUP):
        yield f"""
        add.u32 %u_col{i}, %u_lane, {i * DENSE_GROUP};
        setp.lt.u32 %p_live{i}, %u_col{i}, %u_width;
        mad.lo.u32 %u_idx{i}, %u_row, %u_width, %u_col{i};
        mad.wide.u32 %a_in{i}, %u_idx{i}, 4, %a_src;
        mov.f32 %f_x{i}, {neutral};
        @%p_live{i} ld.global.f32 %f_x{i}, [%a_in{i}];
        """
        if paired:
            yield f"""
            mad.wide.u32 %a_rhs{i}, %u_idx{i}, 4, %a_vec;
            mov.f32 %f_y{i}, {neutral};
            @%p_live{i} ld.global.f32 %f_y{i}, [%a_rhs{i}];
            """
    for i in range(DENSE_LIMIT // DENSE_GROUP):
        yield from transform(operation, f"%f_x{i}", f"%f_y{i}")
        yield f"{op} %f_total, %f_total, %f_x{i};"
    yield from reduce_warp(op, "%f_total", DENSE_GROUP)
    yield """
        setp.eq.u32 %p_writer, %u_lane, 0;
        mad.wide.u32 %a_out, %u_row, 4, %a_dst;
        @%p_writer st.global.f32 [%a_out], %f_total;
    """
    yield advance()
