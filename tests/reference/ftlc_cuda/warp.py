"""Strip-mine independent rows over full warps in the original grid."""

import math

from .intrinsics import FULL_MASK, f32

WARP = 32
DENSE_GROUP = 8  # Share a row among a power-of-two subset of a warp.
NARROW_LIMIT = 48  # Use six fragments per lane before switching to the wider path.
SCAN_THREADS = 256  # Eight partial sums cover the supported scan tile.
DENSE_LIMIT = 64  # Bound the number of live fragments per lane.
SPARSE_GROUP = 16  # Two rows per warp overlap independent sparse gathers.
PREFETCH = 8  # Keep 128 elements per group iteration while halving the group size.


def row_grid(group=WARP, cache_offsets=False):
    shift = group.bit_length() - 1
    yield f"""
        and.b32 %u_tail, %u_threads, {WARP - 1};
        setp.ne.u32 %p_bad, %u_tail, 0;
        @%p_bad bra.uni ftlc_scalar;
        mul.hi.u32 %u_high, %u_threads, %u_blocks;
        setp.ne.u32 %p_bad, %u_high, 0;
        @%p_bad bra.uni ftlc_scalar;
        mul.lo.u32 %u_bound, %u_threads, %u_blocks;
        min.u32 %u_rows, %u_rows, %u_bound;
        setp.gt.u32 %p_bad, %u_rows, 0x7fffffff;
        @%p_bad bra.uni ftlc_scalar;
        shr.u32 %u_warps, %u_bound, {shift};
        mad.lo.u32 %u_i, %u_block, %u_threads, %u_thread;
        shr.u32 %u_row, %u_i, {shift};
        and.b32 %u_lane, %u_thread, {group - 1};
    """
    if cache_offsets:
        # The original grid assigns at most one output to each lane.
        # Index shuffles select lanes by their absolute position in the warp.
        yield f"""
        mad.lo.u32 %u_owned, %u_lane, %u_warps, %u_row;
        setp.lt.u32 %p_have, %u_owned, %u_rows;
        mad.wide.u32 %a_at, %u_owned, 4, %a_offsets;
        mov.u32 %u_lo, 0;
        mov.u32 %u_hi, 0;
        @%p_have ld.global.u32 %u_lo, [%a_at];
        @%p_have ld.global.u32 %u_hi, [%a_at+4];
        and.b32 %u_owner, %u_thread, {WARP-group};
        """
    yield """
    next_row:
        setp.ge.u32 %p_done, %u_row, %u_rows;
        @%p_done ret;
    """


def advance():
    return """
        add.u32 %u_row, %u_row, %u_warps;
        bra next_row;
    """


def reduce_warp(op, reg, group=WARP):
    # Butterfly distances smaller than the group never cross a row boundary.
    distance = group // 2
    while distance:
        yield f"shfl.sync.bfly.b32 %f_peer, {reg}, {distance}, {WARP-1}, {FULL_MASK};"
        yield f"{op} {reg}, {reg}, %f_peer;"
        distance //= 2


def scan_warp(reg, size=WARP):
    offset = 1
    while offset < size:
        yield f"shfl.sync.up.b32 %f_peer|%p_add, {reg}, {offset}, 0, {FULL_MASK};"
        yield f"@%p_add add.rn.f32 {reg}, {reg}, %f_peer;"
        offset *= 2


def inclusive_scan():
    # One partial sum per full warp. Each warp scans the same table after the barrier.
    yield f".shared .align 4 .f32 ftlc_totals[{SCAN_THREADS // WARP}];"
    yield f"""
        setp.gt.u32 %p_bad, %u_threads, {SCAN_THREADS};
        @%p_bad bra.uni ftlc_scalar;
        and.b32 %u_tail, %u_threads, {WARP-1};
        setp.ne.u32 %p_bad, %u_tail, 0;
        @%p_bad bra.uni ftlc_scalar;
        mad.lo.u32 %u_i, %u_block, %u_threads, %u_thread;
        and.b32 %u_lane, %u_thread, {WARP-1};
        shr.u32 %u_warp, %u_thread, 5;
        shr.u32 %u_warps, %u_threads, 5;
        setp.lt.u32 %p_live, %u_i, %u_count;
        mad.wide.u32 %a_in, %u_i, 4, %a_src;
        mov.f32 %f_sum, 0f00000000;
        @%p_live ld.global.f32 %f_sum, [%a_in];
    """
    yield from scan_warp("%f_sum")
    yield f"""
        setp.eq.u32 %p_last, %u_lane, {WARP-1};
        mov.u32 %u_base, ftlc_totals;
        mad.lo.u32 %u_at, %u_warp, 4, %u_base;
        @%p_last st.shared.f32 [%u_at], %f_sum;
        bar.sync 0;
        setp.lt.u32 %p_valid, %u_lane, %u_warps;
        mad.lo.u32 %u_at, %u_lane, 4, %u_base;
        mov.f32 %f_prefix, 0f00000000;
        @%p_valid ld.shared.f32 %f_prefix, [%u_at];
    """
    yield from scan_warp("%f_prefix", SCAN_THREADS // WARP)
    yield f"""
        sub.u32 %u_previous, %u_warp, 1;
        shfl.sync.idx.b32 %f_prior, %f_prefix, %u_previous, {WARP-1}, {FULL_MASK};
        setp.ne.u32 %p_add, %u_warp, 0;
        @%p_add add.rn.f32 %f_sum, %f_sum, %f_prior;
        mad.wide.u32 %a_out, %u_i, 4, %a_dst;
        @%p_live st.global.f32 [%a_out], %f_sum;
        ret;
    """


def sparse_dot(group=SPARSE_GROUP, depth=PREFETCH):
    yield from row_grid(group, cache_offsets=True)
    yield f"""
        shfl.sync.idx.b32 %u_start, %u_lo, %u_owner, {WARP-1}, {FULL_MASK};
        shfl.sync.idx.b32 %u_end, %u_hi, %u_owner, {WARP-1}, {FULL_MASK};
        add.u32 %u_owner, %u_owner, 1;
        mov.f32 %f_sum, 0f00000000;
        max.u32 %u_end, %u_end, %u_start;
        sub.u32 %u_length, %u_end, %u_start;
    dot_chunk:
    """
    for i in range(depth):
        yield f"""
        add.u32 %u_k{i}, %u_lane, {group*i};
        setp.lt.u32 %p_live{i}, %u_k{i}, %u_length;
        add.u32 %u_at{i}, %u_start, %u_k{i};
        mad.wide.u32 %a_col{i}, %u_at{i}, 4, %a_columns;
        mad.wide.u32 %a_weight{i}, %u_at{i}, 4, %a_weights;
        @%p_live{i} ld.global.u32 %u_col{i}, [%a_col{i}];
        @%p_live{i} ld.global.f32 %f_weight{i}, [%a_weight{i}];
        """
    for i in range(depth):
        yield f"""
        @%p_live{i} mad.wide.u32 %a_x{i}, %u_col{i}, 4, %a_vector;
        @%p_live{i} ld.global.f32 %f_x{i}, [%a_x{i}];
        @%p_live{i} fma.rn.f32 %f_sum, %f_weight{i}, %f_x{i}, %f_sum;
        """
    chunk = group * depth
    yield f"""
        setp.gt.u32 %p_more, %u_length, {chunk};
        add.u32 %u_start, %u_start, {chunk};
        sub.u32 %u_length, %u_length, {chunk};
        @%p_more bra dot_chunk;
    """
    yield from reduce_warp("add.rn.f32", "%f_sum", group)
    yield """
        setp.eq.u32 %p_writer, %u_lane, 0;
        mad.wide.u32 %a_out, %u_row, 4, %a_dst;
        @%p_writer st.global.f32 [%a_out], %f_sum;
    """
    yield advance()


def normalize_exp(group=DENSE_GROUP, mapper=None):
    yield f"""
        setp.gt.u32 %p_bad, %u_width, {DENSE_LIMIT};
        @%p_bad bra.uni ftlc_scalar;
        setp.eq.u32 %p_bad, %u_width, 0;
        @%p_bad bra.uni ftlc_scalar;
    """
    yield from row_grid(group)
    yield f"setp.gt.u32 %p_wide, %u_width, {NARROW_LIMIT};"
    yield "@%p_wide bra.uni wide_row;"
    yield from probabilities(NARROW_LIMIT // group, group, mapper)
    yield "wide_row:"
    yield from probabilities(DENSE_LIMIT // group, group, mapper)


def probabilities(fragments, group, mapper):
    yield "mov.f32 %f_max, 0fFF800000;"
    for i in range(fragments):
        yield f"""
        add.u32 %u_col{i}, %u_lane, {group*i};
        setp.lt.u32 %p_live{i}, %u_col{i}, %u_width;
        mad.lo.u32 %u_k{i}, %u_row, %u_width, %u_col{i};
        mov.f32 %f_val{i}, 0fFF800000;
        """
        if mapper:
            yield from mapper(f"%u_k{i}", f"%f_val{i}", f"@%p_live{i} ")
        else:
            yield f"mad.wide.u32 %a_in{i}, %u_k{i}, 4, %a_input;"
            yield f"@%p_live{i} ld.global.f32 %f_val{i}, [%a_in{i}];"
        yield f"max.f32 %f_max, %f_max, %f_val{i};"
    yield from reduce_warp("max.f32", "%f_max", group)
    yield "mov.f32 %f_sum, 0f00000000;"
    for i in range(fragments):
        yield f"""
        sub.rn.f32 %f_diff{i}, %f_val{i}, %f_max;
        mul.rn.f32 %f_log{i}, %f_diff{i}, {f32(math.log2(math.e))};
        ex2.approx.ftz.f32 %f_exp{i}, %f_log{i};
        add.rn.f32 %f_sum, %f_sum, %f_exp{i};
        """
    yield from reduce_warp("add.rn.f32", "%f_sum", group)
    yield "rcp.rn.f32 %f_inverse, %f_sum;"
    for i in range(fragments):
        yield f"""
        mul.rn.f32 %f_prob{i}, %f_exp{i}, %f_inverse;
        mad.wide.u32 %a_out{i}, %u_k{i}, 4, %a_output;
        @%p_live{i} st.global.f32 [%a_out{i}], %f_prob{i};
        """
    yield advance()
