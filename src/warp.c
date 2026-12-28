#include "schedules.h"

void row_grid(List *out, int group, bool cache_offsets) {
    int shift = log_group(group);
    line(out, "and.b32 %%u_tail, %%u_threads, %d;", WARP - 1);
    push(out, "setp.ne.u32 %p_bad, %u_tail, 0;");
    push(out, "@%p_bad bra.uni ftlc_scalar;");
    push(out, "mul.hi.u32 %u_high, %u_threads, %u_blocks;");
    push(out, "setp.ne.u32 %p_bad, %u_high, 0;");
    push(out, "@%p_bad bra.uni ftlc_scalar;");
    push(out, "mul.lo.u32 %u_bound, %u_threads, %u_blocks;");
    push(out, "min.u32 %u_rows, %u_rows, %u_bound;");
    push(out, "setp.gt.u32 %p_bad, %u_rows, 0x7fffffff;");
    push(out, "@%p_bad bra.uni ftlc_scalar;");
    line(out, "shr.u32 %%u_warps, %%u_bound, %d;", shift);
    push(out, "mad.lo.u32 %u_i, %u_block, %u_threads, %u_thread;");
    line(out, "shr.u32 %%u_row, %%u_i, %d;", shift);
    line(out, "and.b32 %%u_lane, %%u_thread, %d;", group - 1);
    if (cache_offsets) {
        push(out, "mad.lo.u32 %u_owned, %u_lane, %u_warps, %u_row;");
        push(out, "setp.lt.u32 %p_have, %u_owned, %u_rows;");
        push(out, "mad.wide.u32 %a_at, %u_owned, 4, %a_offsets;");
        push(out, "mov.u32 %u_lo, 0;");
        push(out, "mov.u32 %u_hi, 0;");
        push(out, "@%p_have ld.global.u32 %u_lo, [%a_at];");
        push(out, "@%p_have ld.global.u32 %u_hi, [%a_at+4];");
        line(out, "and.b32 %%u_owner, %%u_thread, %d;", WARP - group);
    }
    push(out, "next_row:");
    push(out, "setp.ge.u32 %p_done, %u_row, %u_rows;");
    push(out, "@%p_done ret;");
}

void advance(List *out) {
    push(out, "add.u32 %u_row, %u_row, %u_warps;");
    push(out, "bra next_row;");
}

void reduce_warp(List *out, Str op, Str reg, int group) {
    int distance = group / 2;
    while (distance) {
        line(out, "shfl.sync.bfly.b32 %%f_peer, %s, %d, %d, %s;", reg, distance, WARP - 1, "0xffffffff");
        line(out, "%s %s, %s, %%f_peer;", op, reg, reg);
        distance /= 2;
    }
}

void scan_warp(List *out, Str reg, int size) {
    int offset = 1;
    while (offset < size) {
        line(out, "shfl.sync.up.b32 %%f_peer|%%p_add, %s, %d, 0, %s;", reg, offset, "0xffffffff");
        line(out, "@%%p_add add.rn.f32 %s, %s, %%f_peer;", reg, reg);
        offset *= 2;
    }
}

void inclusive_scan(List *out) {
    line(out, ".shared .align 4 .f32 ftlc_totals[%d];", SCAN_THREADS / WARP);
    line(out, "setp.gt.u32 %%p_bad, %%u_threads, %d;", SCAN_THREADS);
    push(out, "@%p_bad bra.uni ftlc_scalar;");
    line(out, "and.b32 %%u_tail, %%u_threads, %d;", WARP - 1);
    push(out, "setp.ne.u32 %p_bad, %u_tail, 0;");
    push(out, "@%p_bad bra.uni ftlc_scalar;");
    push(out, "mad.lo.u32 %u_i, %u_block, %u_threads, %u_thread;");
    line(out, "and.b32 %%u_lane, %%u_thread, %d;", WARP - 1);
    push(out, "shr.u32 %u_warp, %u_thread, 5;");
    push(out, "shr.u32 %u_warps, %u_threads, 5;");
    push(out, "setp.lt.u32 %p_live, %u_i, %u_count;");
    push(out, "mad.wide.u32 %a_in, %u_i, 4, %a_src;");
    push(out, "mov.f32 %f_sum, 0f00000000;");
    push(out, "@%p_live ld.global.f32 %f_sum, [%a_in];");
    scan_warp(out, "%f_sum", WARP);
    line(out, "setp.eq.u32 %%p_last, %%u_lane, %d;", WARP - 1);
    push(out, "mov.u32 %u_base, ftlc_totals;");
    push(out, "mad.lo.u32 %u_at, %u_warp, 4, %u_base;");
    push(out, "@%p_last st.shared.f32 [%u_at], %f_sum;");
    push(out, "bar.sync 0;");
    push(out, "setp.lt.u32 %p_valid, %u_lane, %u_warps;");
    push(out, "mad.lo.u32 %u_at, %u_lane, 4, %u_base;");
    push(out, "mov.f32 %f_prefix, 0f00000000;");
    push(out, "@%p_valid ld.shared.f32 %f_prefix, [%u_at];");
    scan_warp(out, "%f_prefix", SCAN_THREADS / WARP);
    push(out, "sub.u32 %u_previous, %u_warp, 1;");
    line(out, "shfl.sync.idx.b32 %%f_prior, %%f_prefix, %%u_previous, %d, %s;", WARP - 1, "0xffffffff");
    push(out, "setp.ne.u32 %p_add, %u_warp, 0;");
    push(out, "@%p_add add.rn.f32 %f_sum, %f_sum, %f_prior;");
    push(out, "mad.wide.u32 %a_out, %u_i, 4, %a_dst;");
    push(out, "@%p_live st.global.f32 [%a_out], %f_sum;");
    push(out, "ret;");
}

void sparse_dot(List *out, int group, int depth) {
    row_grid(out, group, true);
    line(out, "shfl.sync.idx.b32 %%u_start, %%u_lo, %%u_owner, %d, %s;", WARP - 1, "0xffffffff");
    line(out, "shfl.sync.idx.b32 %%u_end, %%u_hi, %%u_owner, %d, %s;", WARP - 1, "0xffffffff");
    push(out, "add.u32 %u_owner, %u_owner, 1;");
    push(out, "mov.f32 %f_sum, 0f00000000;");
    push(out, "max.u32 %u_end, %u_end, %u_start;");
    push(out, "sub.u32 %u_length, %u_end, %u_start;");
    push(out, "dot_chunk:");
    for (int i = 0; i < depth; i += 1) {
        line(out, "add.u32 %%u_k%d, %%u_lane, %d;", i, group * i);
        line(out, "setp.lt.u32 %%p_live%d, %%u_k%d, %%u_length;", i, i);
        line(out, "add.u32 %%u_at%d, %%u_start, %%u_k%d;", i, i);
        line(out, "mad.wide.u32 %%a_col%d, %%u_at%d, 4, %%a_columns;", i, i);
        line(out, "mad.wide.u32 %%a_weight%d, %%u_at%d, 4, %%a_weights;", i, i);
        line(out, "@%%p_live%d ld.global.u32 %%u_col%d, [%%a_col%d];", i, i, i);
        line(out, "@%%p_live%d ld.global.f32 %%f_weight%d, [%%a_weight%d];", i, i, i);
    }
    for (int i = 0; i < depth; i += 1) {
        line(out, "@%%p_live%d mad.wide.u32 %%a_x%d, %%u_col%d, 4, %%a_vector;", i, i, i);
        line(out, "@%%p_live%d ld.global.f32 %%f_x%d, [%%a_x%d];", i, i, i);
        line(out, "@%%p_live%d fma.rn.f32 %%f_sum, %%f_weight%d, %%f_x%d, %%f_sum;", i, i, i);
    }
    int chunk = group * depth;
    line(out, "setp.gt.u32 %%p_more, %%u_length, %d;", chunk);
    line(out, "add.u32 %%u_start, %%u_start, %d;", chunk);
    line(out, "sub.u32 %%u_length, %%u_length, %d;", chunk);
    push(out, "@%p_more bra dot_chunk;");
    reduce_warp(out, "add.rn.f32", "%f_sum", group);
    push(out, "setp.eq.u32 %p_writer, %u_lane, 0;");
    push(out, "mad.wide.u32 %a_out, %u_row, 4, %a_dst;");
    push(out, "@%p_writer st.global.f32 [%a_out], %f_sum;");
    advance(out);
}

void normalize_exp(List *out, int group, MapCode *mapper) {
    line(out, "setp.gt.u32 %%p_bad, %%u_width, %d;", DENSE_LIMIT);
    push(out, "@%p_bad bra.uni ftlc_scalar;");
    push(out, "setp.eq.u32 %p_bad, %u_width, 0;");
    push(out, "@%p_bad bra.uni ftlc_scalar;");
    row_grid(out, group, false);
    line(out, "setp.gt.u32 %%p_wide, %%u_width, %d;", NARROW_LIMIT);
    push(out, "@%p_wide bra.uni wide_row;");
    probabilities(out, NARROW_LIMIT / group, group, mapper);
    push(out, "wide_row:");
    probabilities(out, DENSE_LIMIT / group, group, mapper);
}

void probabilities(List *out, int fragments, int group, MapCode *mapper) {
    push(out, "mov.f32 %f_max, 0fFF800000;");
    for (int i = 0; i < fragments; i += 1) {
        line(out, "add.u32 %%u_col%d, %%u_lane, %d;", i, group * i);
        line(out, "setp.lt.u32 %%p_live%d, %%u_col%d, %%u_width;", i, i);
        line(out, "mad.lo.u32 %%u_k%d, %%u_row, %%u_width, %%u_col%d;", i, i);
        line(out, "mov.f32 %%f_val%d, 0fFF800000;", i);
        if (mapper) {
            evaluate_map(out, mapper, fmt("%%u_k%d", i), fmt("%%f_val%d", i), fmt("@%%p_live%d ", i));
        } else {
            line(out, "mad.wide.u32 %%a_in%d, %%u_k%d, 4, %%a_input;", i, i);
            line(out, "@%%p_live%d ld.global.f32 %%f_val%d, [%%a_in%d];", i, i, i);
        }
        line(out, "max.f32 %%f_max, %%f_max, %%f_val%d;", i);
    }
    reduce_warp(out, "max.f32", "%f_max", group);
    push(out, "mov.f32 %f_sum, 0f00000000;");
    for (int i = 0; i < fragments; i += 1) {
        line(out, "sub.rn.f32 %%f_diff%d, %%f_val%d, %%f_max;", i, i);
        line(out, "mul.rn.f32 %%f_log%d, %%f_diff%d, %s;", i, i, "0f3fb8aa3b");
        line(out, "ex2.approx.ftz.f32 %%f_exp%d, %%f_log%d;", i, i);
        line(out, "add.rn.f32 %%f_sum, %%f_sum, %%f_exp%d;", i);
    }
    reduce_warp(out, "add.rn.f32", "%f_sum", group);
    push(out, "rcp.rn.f32 %f_inverse, %f_sum;");
    for (int i = 0; i < fragments; i += 1) {
        line(out, "mul.rn.f32 %%f_prob%d, %%f_exp%d, %%f_inverse;", i, i);
        line(out, "mad.wide.u32 %%a_out%d, %%u_k%d, 4, %%a_output;", i, i);
        line(out, "@%%p_live%d st.global.f32 [%%a_out%d], %%f_prob%d;", i, i, i);
    }
    advance(out);
}
