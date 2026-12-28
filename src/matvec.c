#include "schedules.h"

void matvec(List *out, int fragments) {
    push(out, "shr.u32 %u_half, %u_threads, 1;");
    push(out, "setp.le.u32 %p_bad, %u_rows, %u_half;");
    push(out, "@%p_bad bra.uni ftlc_scalar;");
    push(out, "setp.gt.u32 %p_bad, %u_rows, %u_threads;");
    push(out, "@%p_bad bra.uni ftlc_scalar;");
    push(out, "setp.ne.u32 %p_bad, %u_blocks, 1;");
    push(out, "@%p_bad bra.uni ftlc_scalar;");
    row_grid(out, MV_GROUP, false);
    for (int t = 0; t < MV_GROUP; t += 1) {
        line(out, "mad.lo.u32 %%u_row%d, %%u_warps, %d, %%u_row;", t, t);
        line(out, "setp.lt.u32 %%p_active%d, %%u_row%d, %%u_rows;", t, t);
        line(out, "mul.lo.u32 %%u_base%d, %%u_row%d, %%u_rows;", t, t);
        line(out, "mov.f32 %%f_sum%d, 0f00000000;", t);
    }
    push(out, "mov.u32 %u_k, %u_lane;");
    push(out, "mv_loop:");
    column_tile(out, fragments);
    line(out, "add.u32 %%u_k, %%u_k, %d;", MV_GROUP * fragments);
    push(out, "setp.lt.u32 %p_more, %u_k, %u_rows;");
    push(out, "@%p_more bra mv_loop;");
    push(out, "setp.eq.u32 %p_head, %u_lane, 0;");
    for (int t = 0; t < MV_GROUP; t += 1) {
        reduce_warp(out, "add.rn.f32", fmt("%%f_sum%d", t), MV_GROUP);
        line(out, "mad.wide.u32 %%a_out, %%u_row%d, 4, %%a_dst;", t);
        line(out, "and.pred %%p_writer, %%p_head, %%p_active%d;", t);
        line(out, "@%%p_writer st.global.f32 [%%a_out], %%f_sum%d;", t);
    }
    push(out, "ret;");
}

void column_tile(List *out, int fragments) {
    for (int i = 0; i < fragments; i += 1) {
        line(out, "add.u32 %%u_col%d, %%u_k, %d;", i, i * MV_GROUP);
        line(out, "setp.lt.u32 %%p_live%d, %%u_col%d, %%u_rows;", i, i);
        line(out, "mad.wide.u32 %%a_vec%d, %%u_col%d, 4, %%a_vec;", i, i);
        line(out, "mov.f32 %%f_v%d, 0f00000000;", i);
        line(out, "@%%p_live%d ld.global.f32 %%f_v%d, [%%a_vec%d];", i, i, i);
    }
    for (int t = 0; t < MV_GROUP; t += 1) {
        for (int i = 0; i < fragments; i += 1) {
            line(out, "and.pred %%p_read, %%p_live%d, %%p_active%d;", i, t);
            line(out, "add.u32 %%u_idx, %%u_base%d, %%u_col%d;", t, i);
            push(out, "mad.wide.u32 %a_val, %u_idx, 4, %a_src;");
            line(out, "mov.f32 %%f_a%d_%d, 0f00000000;", t, i);
            line(out, "@%%p_read ld.global.f32 %%f_a%d_%d, [%%a_val];", t, i);
        }
    }
    for (int t = 0; t < MV_GROUP; t += 1) {
        for (int i = 0; i < fragments; i += 1) {
            line(out, "mul.rn.f32 %%f_value, %%f_a%d_%d, %%f_v%d;", t, i, i);
            line(out, "add.rn.f32 %%f_sum%d, %%f_sum%d, %%f_value;", t, t);
        }
    }
}
