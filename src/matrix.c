#include "schedules.h"

void matmul(List *out, int depth) {
    push(out, "mov.u32 %u_height, %ntid.y;");
    line(out, "setp.ne.u32 %%p_bad, %%u_height, %d;", SIDE);
    line(out, "setp.ne.or.u32 %%p_bad, %%u_threads, %d, %%p_bad;", SIDE);
    line(out, "setp.lt.or.u32 %%p_bad, %%u_n, %d, %%p_bad;", MIN_SIDE);
    line(out, "setp.gt.or.u32 %%p_bad, %%u_n, %d, %%p_bad;", MAX_SIDE);
    push(out, "@%p_bad bra.uni ftlc_scalar;");
    push(out, "mov.u32 %u_by, %ctaid.y;");
    push(out, "mov.u32 %u_ty, %tid.y;");
    line(out, "mad.lo.u32 %%u_lane, %%u_ty, %d, %%u_thread;", SIDE);
    line(out, "setp.ge.u32 %%p_out, %%u_lane, %d;", SIDE * SIDE / (ROWS * COLS));
    push(out, "@%p_out ret;");
    line(out, "shr.u32 %%u_iy, %%u_lane, %d;", log_group(SIDE / COLS));
    line(out, "and.b32 %%u_ix, %%u_lane, %d;", SIDE / COLS - 1);
    line(out, "mad.lo.u32 %%u_y, %%u_by, %d, %%u_iy;", SIDE);
    line(out, "mad.lo.u32 %%u_x, %%u_block, %d, %%u_ix;", SIDE);
    push(out, "setp.ge.u32 %p_out, %u_y, %u_n;");
    push(out, "setp.ge.or.u32 %p_out, %u_x, %u_n, %p_out;");
    push(out, "@%p_out ret;");
    for (int i = 0; i < ROWS; i += 1) {
        line(out, "add.u32 %%u_row%d, %%u_y, %d;", i, i * SIDE / ROWS);
        line(out, "setp.lt.u32 %%p_row%d, %%u_row%d, %%u_n;", i, i);
        line(out, "mul.lo.u32 %%u_base%d, %%u_row%d, %%u_n;", i, i);
        line(out, "selp.u32 %%u_start%d, %%u_base%d, 0, %%p_row%d;", i, i, i);
        for (int j = 0; j < COLS; j += 1) {
            line(out, "mov.f32 %%f_acc%d_%d, 0f00000000;", i, j);
        }
    }
    for (int j = 0; j < COLS; j += 1) {
        line(out, "add.u32 %%u_col%d, %%u_x, %d;", j, j * SIDE / COLS);
        line(out, "setp.lt.u32 %%p_col%d, %%u_col%d, %%u_n;", j, j);
        line(out, "selp.u32 %%u_begin%d, %%u_col%d, 0, %%p_col%d;", j, j, j);
    }
    push(out, "mov.u32 %u_k, 0;");
    line(out, "sub.u32 %%u_stop, %%u_n, %d;", depth - 1);
    push(out, "product_loop:");
    tile(out, depth);
    line(out, "add.u32 %%u_k, %%u_k, %d;", depth);
    push(out, "setp.lt.u32 %p_more, %u_k, %u_stop;");
    push(out, "@%p_more bra.uni product_loop;");
    push(out, "setp.eq.u32 %p_end, %u_k, %u_n;");
    push(out, "@%p_end bra.uni store_tile;");
    push(out, "product_tail:");
    tile(out, 1);
    push(out, "add.u32 %u_k, %u_k, 1;");
    push(out, "setp.lt.u32 %p_more, %u_k, %u_n;");
    push(out, "@%p_more bra.uni product_tail;");
    push(out, "store_tile:");
    for (int i = 0; i < ROWS; i += 1) {
        for (int j = 0; j < COLS; j += 1) {
            line(out, "and.pred %%p_store, %%p_row%d, %%p_col%d;", i, j);
            line(out, "add.u32 %%u_at, %%u_base%d, %%u_col%d;", i, j);
            push(out, "mad.wide.u32 %a_out, %u_at, 4, %a_dst;");
            line(out, "@%%p_store st.global.f32 [%%a_out], %%f_acc%d_%d;", i, j);
        }
    }
    push(out, "ret;");
}

void tile(List *out, int depth) {
    for (int k = 0; k < depth; k += 1) {
        line(out, "add.u32 %%u_l%d, %%u_k, %d;", k, k);
        for (int i = 0; i < ROWS; i += 1) {
            line(out, "add.u32 %%u_at, %%u_start%d, %%u_l%d;", i, k);
            push(out, "mad.wide.u32 %a_src, %u_at, 4, %a_a;");
            line(out, "ld.global.f32 %%f_a%d_%d, [%%a_src];", i, k);
        }
        for (int j = 0; j < COLS; j += 1) {
            line(out, "mad.lo.u32 %%u_at, %%u_l%d, %%u_n, %%u_begin%d;", k, j);
            push(out, "mad.wide.u32 %a_src, %u_at, 4, %a_b;");
            line(out, "ld.global.f32 %%f_b%d_%d, [%%a_src];", j, k);
        }
    }
    for (int k = 0; k < depth; k += 1) {
        for (int i = 0; i < ROWS; i += 1) {
            for (int j = 0; j < COLS; j += 1) {
                line(out, "fma.rn.f32 %%f_acc%d_%d, %%f_a%d_%d, %%f_b%d_%d, %%f_acc%d_%d;", i, j, i, k, j, k, i, j);
            }
        }
    }
}
