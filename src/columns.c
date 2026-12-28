#include "schedules.h"

void column(List *out, Str operation) {
    push(out, "mad.lo.u32 %u_col, %u_block, %u_threads, %u_thread;");
    push(out, "setp.ge.u32 %p_exit, %u_col, %u_rows;");
    push(out, "@%p_exit ret;");
    push(out, "mov.f32 %f_total, 0f00000000;");
    push(out, "mov.u32 %u_base, %u_col;");
    push(out, "mov.u32 %u_left, %u_width;");
    push(out, "column_loop:");
    int streams = 1;
    if (paired_inputs(operation)) {
        streams++;
    }
    for (int i = 0; i < COLUMN_DEPTH; i += 1) {
        line(out, "mad.lo.u32 %%u_idx%d, %%u_rows, %d, %%u_base;", i, i);
        line(out, "setp.gt.u32 %%p_valid%d, %%u_left, %d;", i, i);
        for (int stream = 0; stream < streams; stream++) {
            Str base = stream ? "vec" : "src";
            Str reg = stream ? "y" : "x";
            line(out, "mad.wide.u32 %%a_addr, %%u_idx%d, 4, %%a_%s;", i, base);
            line(out, "mov.f32 %%f_%s%d, 0f00000000;", reg, i);
            line(out, "@%%p_valid%d ld.global.f32 %%f_%s%d, [%%a_addr];", i, reg, i);
        }
    }
    for (int i = 0; i < COLUMN_DEPTH; i += 1) {
        transform(out, operation, fmt("%%f_x%d", i), fmt("%%f_y%d", i));
    }
    Str op = among(operation, "abs_max row_linf_distance") ? "max.f32" : "add.rn.f32";
    int step = 1;
    while (step < COLUMN_DEPTH) {
        for (int i = 0; i < COLUMN_DEPTH; i += step * 2) {
            line(out, "%s %%f_x%d, %%f_x%d, %%f_x%d;", op, i, i, i + step);
        }
        step *= 2;
    }
    line(out, "%s %%f_total, %%f_total, %%f_x0;", op);
    line(out, "setp.gt.u32 %%p_more, %%u_left, %d;", COLUMN_DEPTH);
    line(out, "sub.u32 %%u_left, %%u_left, %d;", COLUMN_DEPTH);
    line(out, "mad.lo.u32 %%u_base, %%u_rows, %d, %%u_base;", COLUMN_DEPTH);
    push(out, "@%p_more bra.uni column_loop;");
    push(out, "mad.wide.u32 %a_out, %u_col, 4, %a_dst;");
    push(out, "st.global.f32 [%a_out], %f_total;");
    push(out, "ret;");
}
