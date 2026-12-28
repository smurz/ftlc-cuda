#include "schedules.h"

void reverse_tile(List *out) {
    line(out, "setp.ne.u32 %%p_bad, %%u_threads, %d;", REVERSE_SIZE);
    push(out, "@%p_bad bra.uni ftlc_scalar;");
    push(out, "mad.lo.u32 %u_i, %u_block, %u_threads, %u_thread;");
    push(out, "setp.ge.u32 %p_out, %u_i, %u_count;");
    push(out, "@%p_out ret;");
    line(out, "xor.b32 %%u_j, %%u_i, %d;", REVERSE_SIZE - 1);
    push(out, "setp.lt.u32 %p_live, %u_j, %u_count;");
    push(out, "mad.wide.u32 %a_in, %u_j, 4, %a_src;");
    push(out, "mov.b32 %u_val, 0;");
    push(out, "@%p_live ld.global.b32 %u_val, [%a_in];");
    push(out, "mad.wide.u32 %a_out, %u_i, 4, %a_dst;");
    push(out, "st.global.b32 [%a_out], %u_val;");
    push(out, "ret;");
}

void strided_sum(List *out, int depth) {
    push(out, "mul.hi.u32 %u_high, %u_blocks, %u_threads;");
    push(out, "setp.ne.u32 %p_bad, %u_high, 0;");
    push(out, "@%p_bad bra.uni ftlc_scalar;");
    push(out, "mul.lo.u32 %u_stride, %u_blocks, %u_threads;");
    line(out, "setp.gt.u32 %%p_bad, %%u_stride, %d;", INDEX_LIMIT / depth);
    push(out, "@%p_bad bra.uni ftlc_scalar;");
    line(out, "setp.gt.u32 %%p_bad, %%u_count, %d;", INDEX_LIMIT);
    push(out, "@%p_bad bra.uni ftlc_scalar;");
    line(out, "mul.lo.u32 %%u_step, %%u_stride, %d;", depth);
    push(out, "mad.lo.u32 %u_i, %u_block, %u_threads, %u_thread;");
    push(out, "mad.wide.u32 %a_out, %u_i, 4, %a_dst;");
    push(out, "mov.f32 %f_total, 0f00000000;");
    push(out, "setp.gt.u32 %p_many, %u_count, %u_stride;");
    push(out, "@%p_many bra.uni stream_loop;");
    push(out, "setp.lt.u32 %p_first, %u_i, %u_count;");
    push(out, "mad.wide.u32 %a_first, %u_i, 4, %a_src;");
    push(out, "@%p_first ld.global.f32 %f_total, [%a_first];");
    push(out, "st.global.f32 [%a_out], %f_total;");
    push(out, "ret;");
    push(out, "stream_loop:");
    push(out, "add.u32 %u_next, %u_i, %u_step;");
    push(out, "sub.u32 %u_last, %u_next, %u_stride;");
    push(out, "setp.ge.u32 %p_tail, %u_last, %u_count;");
    push(out, "@%p_tail bra stream_tail;");
    stream_chunk(out, depth, false);
    push(out, "mov.u32 %u_i, %u_next;");
    push(out, "bra stream_loop;");
    push(out, "stream_tail:");
    push(out, "setp.ge.u32 %p_empty, %u_i, %u_count;");
    push(out, "@%p_empty bra stream_done;");
    stream_chunk(out, TAIL_DEPTH, true);
    line(out, "mad.lo.u32 %%u_i, %%u_stride, %d, %%u_i;", TAIL_DEPTH);
    push(out, "bra stream_tail;");
    push(out, "stream_done:");
    push(out, "st.global.f32 [%a_out], %f_total;");
    push(out, "ret;");
}

void stream_chunk(List *out, int depth, bool tail) {
    for (int i = 0; i < depth; i += 1) {
        line(out, "mad.lo.u32 %%u_idx%d, %%u_stride, %d, %%u_i;", i, i);
        if (tail) {
            line(out, "setp.lt.u32 %%p_live%d, %%u_idx%d, %%u_count;", i, i);
        }
        line(out, "mad.wide.u32 %%a_at%d, %%u_idx%d, 4, %%a_src;", i, i);
        Str guard = tail ? fmt("@%%p_live%d ", i) : "";
        line(out, "%sld.global.f32 %%f_x%d, [%%a_at%d];", guard, i, i);
    }
    for (int i = 0; i < depth; i += 1) {
        Str guard = tail ? fmt("@%%p_live%d ", i) : "";
        line(out, "%sadd.rn.f32 %%f_total, %%f_total, %%f_x%d;", guard, i);
    }
}

void transform(List *out, Str operation, Str value, Str peer) {
    if (among(operation, "row_l1_distance row_linf_distance row_abs_dot")) {
        Str opcode = eq(operation, "row_abs_dot") ? "mul" : "sub";
        line(out, "%s.rn.f32 %s, %s, %s;", opcode, value, value, peer);
        line(out, "abs.f32 %s, %s;", value, value);
    } else {
        if (among(operation, "row_sum_min row_sum_max")) {
            Str opcode = eq(operation, "row_sum_min") ? "min" : "max";
            line(out, "%s.f32 %s, %s, %s;", opcode, value, value, peer);
        } else {
            if (among(operation, "row_relu_sum row_relu_norm2")) {
                line(out, "max.f32 %s, %s, 0f00000000;", value, value);
            } else {
                if (among(operation, "row_moment3 row_moment4 row_weighted_norm2")) {
                    line(out, "mul.rn.f32 %%f_square, %s, %s;", value, value);
                    Str factor = eq(operation, "row_moment3")   ? value
                                 : eq(operation, "row_moment4") ? "%f_square"
                                                                : peer;
                    line(out, "mul.rn.f32 %s, %%f_square, %s;", value, factor);
                } else {
                    if (eq(operation, "distance")) {
                        line(out, "sub.rn.f32 %s, %s, %s;", value, value, peer);
                    }
                }
            }
        }
    }
    if (among(operation, "norm distance row_relu_norm2")) {
        line(out, "mul.rn.f32 %s, %s, %s;", value, value, value);
    } else {
        if (eq(operation, "dot")) {
            line(out, "mul.rn.f32 %s, %s, %s;", value, value, peer);
        } else {
            if (among(operation, "abs_sum abs_max")) {
                line(out, "abs.f32 %s, %s;", value, value);
            }
        }
    }
}

void prefetched_row(List *out, Str operation, Str neutral, Str op) {
    line(out, "setp.lt.u32 %%p_short, %%u_width, %d;", WARP);
    push(out, "@%p_short bra.uni ftlc_scalar;");
    line(out, "setp.gt.u32 %%p_wide, %%u_width, %d;", PREFETCH_WIDTH);
    push(out, "@%p_wide bra.uni ftlc_scalar;");
    push(out, "mad.lo.u32 %u_row, %u_block, %u_threads, %u_thread;");
    push(out, "setp.ge.u32 %p_exit, %u_row, %u_rows;");
    push(out, "@%p_exit ret;");
    push(out, "mul.lo.u32 %u_base, %u_row, %u_width;");
    bool paired = paired_inputs(operation);
    for (int i = 0; i < PREFETCH_WIDTH; i += 1) {
        Str guard = "";
        if (i >= WARP) {
            line(out, "mov.f32 %%f_v%d, %s;", i, neutral);
            line(out, "setp.gt.u32 %%p_live, %%u_width, %d;", i);
            guard = "@%p_live ";
        }
        line(out, "add.u32 %%u_k, %%u_base, %d;", i);
        push(out, "mad.wide.u32 %a_in, %u_k, 4, %a_src;");
        line(out, "%sld.global.f32 %%f_v%d, [%%a_in];", guard, i);
        if (paired) {
            if (*guard) {
                line(out, "mov.f32 %%f_y%d, %s;", i, neutral);
            }
            push(out, "mad.wide.u32 %a_rhs, %u_k, 4, %a_vec;");
            line(out, "%sld.global.f32 %%f_y%d, [%%a_rhs];", guard, i);
        }
    }
    for (int i = 0; i < PREFETCH_WIDTH; i += 1) {
        transform(out, operation, fmt("%%f_v%d", i), fmt("%%f_y%d", i));
    }
    int step = 1;
    while (step < PREFETCH_WIDTH) {
        for (int i = 0; i < PREFETCH_WIDTH - step; i += step * 2) {
            line(out, "%s %%f_v%d, %%f_v%d, %%f_v%d;", op, i, i, i + step);
        }
        step *= 2;
    }
    push(out, "mad.wide.u32 %a_out, %u_row, 4, %a_dst;");
    push(out, "st.global.f32 [%a_out], %f_v0;");
    push(out, "ret;");
}

void dense_row(List *out, Str operation) {
    Str neutral = eq(operation, "max") ? "0fff800000" : "0f00000000";
    Str op = among(operation, "max abs_max row_linf_distance") ? "max.f32" : "add.rn.f32";
    line(out, "shr.u32 %%u_groups, %%u_threads, %d;", log_group(DENSE_GROUP));
    push(out, "setp.gt.u32 %p_multi, %u_rows, %u_groups;");
    line(out, "setp.lt.and.u32 %%p_bad, %%u_rows, %d, %%p_multi;", MIN_DENSE_ROWS);
    push(out, "@!%p_bad bra.uni grouped_row;");
    prefetched_row(out, operation, neutral, op);
    push(out, "grouped_row:");
    grouped(out, operation, neutral, op);
}

void grouped(List *out, Str operation, Str neutral, Str op) {
    bool paired = paired_inputs(operation);
    line(out, "setp.gt.u32 %%p_bad, %%u_width, %d;", DENSE_LIMIT);
    push(out, "@%p_bad bra.uni ftlc_scalar;");
    push(out, "setp.eq.u32 %p_bad, %u_width, 0;");
    push(out, "@%p_bad bra.uni ftlc_scalar;");
    row_grid(out, DENSE_GROUP, false);
    line(out, "mov.f32 %%f_total, %s;", neutral);
    for (int i = 0; i < DENSE_LIMIT / DENSE_GROUP; i += 1) {
        line(out, "add.u32 %%u_col%d, %%u_lane, %d;", i, i * DENSE_GROUP);
        line(out, "setp.lt.u32 %%p_live%d, %%u_col%d, %%u_width;", i, i);
        line(out, "mad.lo.u32 %%u_idx%d, %%u_row, %%u_width, %%u_col%d;", i, i);
        line(out, "mad.wide.u32 %%a_in%d, %%u_idx%d, 4, %%a_src;", i, i);
        line(out, "mov.f32 %%f_x%d, %s;", i, neutral);
        line(out, "@%%p_live%d ld.global.f32 %%f_x%d, [%%a_in%d];", i, i, i);
        if (paired) {
            line(out, "mad.wide.u32 %%a_rhs%d, %%u_idx%d, 4, %%a_vec;", i, i);
            line(out, "mov.f32 %%f_y%d, %s;", i, neutral);
            line(out, "@%%p_live%d ld.global.f32 %%f_y%d, [%%a_rhs%d];", i, i, i);
        }
    }
    for (int i = 0; i < DENSE_LIMIT / DENSE_GROUP; i += 1) {
        transform(out, operation, fmt("%%f_x%d", i), fmt("%%f_y%d", i));
        line(out, "%s %%f_total, %%f_total, %%f_x%d;", op, i);
    }
    reduce_warp(out, op, "%f_total", DENSE_GROUP);
    push(out, "setp.eq.u32 %p_writer, %u_lane, 0;");
    push(out, "mad.wide.u32 %a_out, %u_row, 4, %a_dst;");
    push(out, "@%p_writer st.global.f32 [%a_out], %f_total;");
    advance(out);
}
