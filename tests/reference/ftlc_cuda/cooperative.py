"""Guarded CTA schedules for typed, independent CUDA operations."""

import re

from .columns import COLUMNS, column
from .matvec import matvec
from .patterns import HISTOGRAM, INCLUSIVE_SCAN, NORMALIZE_EXP, SPARSE_DOT, TRANSPOSE
from .reduction_rules import (MATVEC, REVERSE, ROW_DISTANCE, ROW_DOT, ROW_L1, ROW_MAX,
                              ROW_MAX_ABS, ROW_NORM, STRIDED_SUM)
from .row_rules import STATISTICS
from .reductions import (dense_row, reverse_tile, row_distance2, row_dot, row_l1, row_max,
                         row_max_abs, row_norm, strided_sum)
from .matrix import MATMUL, matmul
from .warp import inclusive_scan, normalize_exp, sparse_dot

# Each CTA can own a private, zero-initialized counter table in 8 KiB.
TABLE_CAPACITY = 2048
MIN_SAMPLES = 8192  # At small counts direct global updates avoid the merge overhead.
SHORT_GROUP = 8  # Amortize one table over multiple input elements per lane.
LONG_GROUP = 128  # Coarsen further when many CTAs can still run concurrently.
GROUP_THRESHOLD = 1 << 18  # Samples at which to switch to the higher amortization.
GATHER = 8  # Interleave independent input loads before hitting the shared table.
TILE_LIMIT = 32  # One warp wide. The extra column breaks shared-memory bank conflicts.
KINDS = dict(a="u64", u="u32", p="pred", f="f32")
REGISTERS = re.compile(r"%([aufp])_(\w+)")


def histogram():
    yield f".shared .align 4 .u32 ftlc_bins[{TABLE_CAPACITY}];"
    yield f"""
        setp.gt.u32 %p_bad, %u_size, {TABLE_CAPACITY};
        @%p_bad bra.uni ftlc_scalar;
        setp.lt.u32 %p_bad, %u_count, {MIN_SAMPLES};
        @%p_bad bra.uni ftlc_scalar;
        setp.gt.u32 %p_bad, %u_count, 0x7fffffff;
        @%p_bad bra.uni ftlc_scalar;
        mul.hi.u32 %u_high, %u_blocks, %u_threads;
        setp.ne.u32 %p_bad, %u_high, 0;
        @%p_bad bra.uni ftlc_scalar;
        mul.lo.u32 %u_bound, %u_blocks, %u_threads;
        min.u32 %u_count, %u_bound, %u_count;
        setp.gt.u32 %p_big, %u_count, {GROUP_THRESHOLD};
        selp.u32 %u_items, {LONG_GROUP}, {SHORT_GROUP}, %p_big;
        mul.lo.u32 %u_chunk, %u_items, %u_threads;
        mul.wide.u32 %a_first, %u_chunk, %u_block;
        cvt.u64.u32 %a_count, %u_count;
        setp.ge.u64 %p_exit, %a_first, %a_count;
        @%p_exit ret;
        cvt.u32.u64 %u_first, %a_first;
        add.u32 %u_stop, %u_first, %u_chunk;
        min.u32 %u_stop, %u_count, %u_stop;
        mov.u32 %u_table, ftlc_bins;
        mov.u32 %u_bin, %u_thread;
    clear_table:
        setp.ge.u32 %p_ready, %u_bin, %u_size;
        @%p_ready bra table_ready;
        mad.lo.u32 %u_addr, %u_bin, 4, %u_table;
        st.shared.u32 [%u_addr], 0;
        add.u32 %u_bin, %u_bin, %u_threads;
        bra clear_table;
    table_ready:
        bar.sync 0;
        add.u32 %u_i, %u_first, %u_thread;
        mul.lo.u32 %u_span, %u_threads, {GATHER};
    count_loop:
        setp.ge.u32 %p_done, %u_i, %u_stop;
        @%p_done bra merge_table;
        add.u32 %u_end, %u_i, %u_span;
        sub.u32 %u_last, %u_end, %u_threads;
        setp.ge.u32 %p_tail, %u_last, %u_stop;
        @%p_tail bra count_tail;
    """
    for i in range(GATHER):
        yield f"""
        mad.lo.u32 %u_index{i}, %u_threads, {i}, %u_i;
        mad.wide.u32 %a_at{i}, %u_index{i}, 4, %a_src;
        ld.global.u32 %u_key{i}, [%a_at{i}];
        """
    for i in range(GATHER):
        yield f"""
        setp.lt.u32 %p_valid, %u_key{i}, %u_size;
        mad.lo.u32 %u_addr, %u_key{i}, 4, %u_table;
        @%p_valid red.shared.add.u32 [%u_addr], 1;
        """
    yield """
        mov.u32 %u_i, %u_end;
        bra count_loop;
    count_tail:
        mad.wide.u32 %a_at, %u_i, 4, %a_src;
        ld.global.u32 %u_key, [%a_at];
        setp.lt.u32 %p_valid, %u_key, %u_size;
        mad.lo.u32 %u_addr, %u_key, 4, %u_table;
        @%p_valid red.shared.add.u32 [%u_addr], 1;
        add.u32 %u_i, %u_i, %u_threads;
        setp.lt.u32 %p_live, %u_i, %u_stop;
        @%p_live bra count_tail;
    merge_table:
        bar.sync 0;
        mov.u32 %u_bin, %u_thread;
    merge_loop:
        setp.ge.u32 %p_done, %u_bin, %u_size;
        @%p_done ret;
        mad.lo.u32 %u_addr, %u_bin, 4, %u_table;
        ld.shared.u32 %u_total, [%u_addr];
        mad.wide.u32 %a_at, %u_bin, 4, %a_bins;
        setp.ne.u32 %p_nonempty, %u_total, 0;
        @%p_nonempty red.global.add.u32 [%a_at], %u_total;
        add.u32 %u_bin, %u_bin, %u_threads;
        bra merge_loop;
    """


def transpose():
    yield f".shared .align 4 .b32 ftlc_tile[{TILE_LIMIT * (TILE_LIMIT + 1)}];"
    yield f"""
        mov.u32 %u_height_block, %ntid.y;
        setp.ne.u32 %p_bad, %u_threads, %u_height_block;
        @%p_bad bra.uni ftlc_scalar;
        setp.gt.u32 %p_bad, %u_threads, {TILE_LIMIT};
        @%p_bad bra.uni ftlc_scalar;
        mov.u32 %u_block_y, %ctaid.y;
        mov.u32 %u_y, %tid.y;
        mov.u32 %u_tile, ftlc_tile;
        add.u32 %u_pitch, %u_threads, 1;
        mad.lo.u32 %u_x0, %u_block, %u_threads, %u_thread;
        mad.lo.u32 %u_y0, %u_block_y, %u_threads, %u_y;
        setp.lt.s32 %p_valid, %u_x0, %u_width;
        setp.lt.and.s32 %p_valid, %u_y0, %u_height, %p_valid;
        mad.lo.u32 %u_index, %u_y0, %u_width, %u_x0;
        mad.wide.u32 %a_addr, %u_index, 4, %a_src;
        mad.lo.u32 %u_pos, %u_y, %u_pitch, %u_thread;
        mad.lo.u32 %u_at, %u_pos, 4, %u_tile;
        @%p_valid ld.global.b32 %u_element, [%a_addr];
        @%p_valid st.shared.b32 [%u_at], %u_element;
        bar.sync 0;
        mad.lo.u32 %u_x0, %u_block, %u_threads, %u_y;
        mad.lo.u32 %u_y0, %u_block_y, %u_threads, %u_thread;
        setp.lt.s32 %p_valid, %u_x0, %u_width;
        setp.lt.and.s32 %p_valid, %u_y0, %u_height, %p_valid;
        @!%p_valid ret;
        mad.lo.u32 %u_pos, %u_thread, %u_pitch, %u_y;
        mad.lo.u32 %u_at, %u_pos, 4, %u_tile;
        ld.shared.b32 %u_element, [%u_at];
        mad.lo.u32 %u_index, %u_x0, %u_height, %u_y0;
        mad.wide.u32 %a_addr, %u_index, 4, %a_dst;
        st.global.b32 [%a_addr], %u_element;
        ret;
    """


def schedule(body, code, tuning=None):
    for pattern, emit in ((HISTOGRAM, histogram), (SPARSE_DOT, sparse_dot),
                          (NORMALIZE_EXP, normalize_exp), (TRANSPOSE, transpose),
                          (INCLUSIVE_SCAN, inclusive_scan), (REVERSE, reverse_tile),
                          (STRIDED_SUM, strided_sum), (ROW_NORM, row_norm), (ROW_MAX, row_max),
                          (MATVEC, matvec), (MATMUL, matmul),
                          (ROW_DOT, row_dot), (ROW_DISTANCE, row_distance2),
                          (ROW_L1, row_l1), (ROW_MAX_ABS, row_max_abs)):
        args = pattern.bind(body)
        if args:
            settings = (tuning or {}).get(emit.__name__, {})
            options = {k: v for k, v in settings.items() if k != "unroll"}
            return version(pattern, args, lambda: emit(**options), code), emit.__name__
    for name, pattern in STATISTICS.items():
        args = pattern.bind(body)
        if args:
            return version(pattern, args, lambda: dense_row(name), code), name
    for name, (pattern, operation) in COLUMNS.items():
        args = pattern.bind(body)
        if args:
            return version(pattern, args, lambda: column(operation), code), name
    return code, None


def version(pattern, args, emit, code):
    parts = list(emit())
    instructions = []
    if parts[0].startswith(".shared"):
        instructions.append(parts.pop(0))
    for key, param in args.items():
        dst = f"a_{key}" if pattern.parameters[key].endswith("*") else f"u_{key}"
        instructions.append(f"ld.param.{KINDS[dst[0]]} %{dst}, [{param}];")
    # A partial grid may cover only a prefix. Preserve its logical extent.
    axes = ("z",) if pattern is TRANSPOSE or pattern is MATMUL else ("y", "z")
    for axis in axes:
        for dim in ("ntid", "nctaid"):
            instructions.extend([f"mov.u32 %u_axis, %{dim}.{axis};",
                                 "setp.ne.u32 %p_bad, %u_axis, 1;",
                                 "@%p_bad bra.uni ftlc_scalar;"])
    instructions.extend(["mov.u32 %u_block, %ctaid.x;", "mov.u32 %u_blocks, %nctaid.x;",
                         "mov.u32 %u_threads, %ntid.x;", "mov.u32 %u_thread, %tid.x;"])
    instructions.extend(line.strip() for part in parts for line in part.splitlines() if line.strip())
    return declare_registers([*instructions, "ftlc_scalar:", *code])


def declare_registers(instructions):
    regs = sorted(set(REGISTERS.findall("\n".join(instructions))))
    declarations = [f".reg .{KINDS[kind]} %{kind}_{key};" for kind, key in regs]
    return [*declarations, *instructions]
