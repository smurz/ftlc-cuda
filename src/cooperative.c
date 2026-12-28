#include "schedules.h"

void histogram(List *out) {
    line(out, ".shared .align 4 .u32 ftlc_bins[%d];", TABLE_CAPACITY);
    line(out, "setp.gt.u32 %%p_bad, %%u_size, %d;", TABLE_CAPACITY);
    push(out, "@%p_bad bra.uni ftlc_scalar;");
    line(out, "setp.lt.u32 %%p_bad, %%u_count, %d;", MIN_SAMPLES);
    push(out, "@%p_bad bra.uni ftlc_scalar;");
    push(out, "setp.gt.u32 %p_bad, %u_count, 0x7fffffff;");
    push(out, "@%p_bad bra.uni ftlc_scalar;");
    push(out, "mul.hi.u32 %u_high, %u_blocks, %u_threads;");
    push(out, "setp.ne.u32 %p_bad, %u_high, 0;");
    push(out, "@%p_bad bra.uni ftlc_scalar;");
    push(out, "mul.lo.u32 %u_bound, %u_blocks, %u_threads;");
    push(out, "min.u32 %u_count, %u_bound, %u_count;");
    line(out, "setp.gt.u32 %%p_big, %%u_count, %d;", GROUP_THRESHOLD);
    line(out, "selp.u32 %%u_items, %d, %d, %%p_big;", LONG_GROUP, SHORT_GROUP);
    push(out, "mul.lo.u32 %u_chunk, %u_items, %u_threads;");
    push(out, "mul.wide.u32 %a_first, %u_chunk, %u_block;");
    push(out, "cvt.u64.u32 %a_count, %u_count;");
    push(out, "setp.ge.u64 %p_exit, %a_first, %a_count;");
    push(out, "@%p_exit ret;");
    push(out, "cvt.u32.u64 %u_first, %a_first;");
    push(out, "add.u32 %u_stop, %u_first, %u_chunk;");
    push(out, "min.u32 %u_stop, %u_count, %u_stop;");
    push(out, "mov.u32 %u_table, ftlc_bins;");
    push(out, "mov.u32 %u_bin, %u_thread;");
    push(out, "clear_table:");
    push(out, "setp.ge.u32 %p_ready, %u_bin, %u_size;");
    push(out, "@%p_ready bra table_ready;");
    push(out, "mad.lo.u32 %u_addr, %u_bin, 4, %u_table;");
    push(out, "st.shared.u32 [%u_addr], 0;");
    push(out, "add.u32 %u_bin, %u_bin, %u_threads;");
    push(out, "bra clear_table;");
    push(out, "table_ready:");
    push(out, "bar.sync 0;");
    push(out, "add.u32 %u_i, %u_first, %u_thread;");
    line(out, "mul.lo.u32 %%u_span, %%u_threads, %d;", GATHER);
    push(out, "count_loop:");
    push(out, "setp.ge.u32 %p_done, %u_i, %u_stop;");
    push(out, "@%p_done bra merge_table;");
    push(out, "add.u32 %u_end, %u_i, %u_span;");
    push(out, "sub.u32 %u_last, %u_end, %u_threads;");
    push(out, "setp.ge.u32 %p_tail, %u_last, %u_stop;");
    push(out, "@%p_tail bra count_tail;");
    for (int i = 0; i < GATHER; i += 1) {
        line(out, "mad.lo.u32 %%u_index%d, %%u_threads, %d, %%u_i;", i, i);
        line(out, "mad.wide.u32 %%a_at%d, %%u_index%d, 4, %%a_src;", i, i);
        line(out, "ld.global.u32 %%u_key%d, [%%a_at%d];", i, i);
    }
    for (int i = 0; i < GATHER; i += 1) {
        line(out, "setp.lt.u32 %%p_valid, %%u_key%d, %%u_size;", i);
        line(out, "mad.lo.u32 %%u_addr, %%u_key%d, 4, %%u_table;", i);
        push(out, "@%p_valid red.shared.add.u32 [%u_addr], 1;");
    }
    push(out, "mov.u32 %u_i, %u_end;");
    push(out, "bra count_loop;");
    push(out, "count_tail:");
    push(out, "mad.wide.u32 %a_at, %u_i, 4, %a_src;");
    push(out, "ld.global.u32 %u_key, [%a_at];");
    push(out, "setp.lt.u32 %p_valid, %u_key, %u_size;");
    push(out, "mad.lo.u32 %u_addr, %u_key, 4, %u_table;");
    push(out, "@%p_valid red.shared.add.u32 [%u_addr], 1;");
    push(out, "add.u32 %u_i, %u_i, %u_threads;");
    push(out, "setp.lt.u32 %p_live, %u_i, %u_stop;");
    push(out, "@%p_live bra count_tail;");
    push(out, "merge_table:");
    push(out, "bar.sync 0;");
    push(out, "mov.u32 %u_bin, %u_thread;");
    push(out, "merge_loop:");
    push(out, "setp.ge.u32 %p_done, %u_bin, %u_size;");
    push(out, "@%p_done ret;");
    push(out, "mad.lo.u32 %u_addr, %u_bin, 4, %u_table;");
    push(out, "ld.shared.u32 %u_total, [%u_addr];");
    push(out, "mad.wide.u32 %a_at, %u_bin, 4, %a_bins;");
    push(out, "setp.ne.u32 %p_nonempty, %u_total, 0;");
    push(out, "@%p_nonempty red.global.add.u32 [%a_at], %u_total;");
    push(out, "add.u32 %u_bin, %u_bin, %u_threads;");
    push(out, "bra merge_loop;");
}

void transpose(List *out) {
    line(out, ".shared .align 4 .b32 ftlc_tile[%d];", TILE_LIMIT * (TILE_LIMIT + 1));
    push(out, "mov.u32 %u_height_block, %ntid.y;");
    push(out, "setp.ne.u32 %p_bad, %u_threads, %u_height_block;");
    push(out, "@%p_bad bra.uni ftlc_scalar;");
    line(out, "setp.gt.u32 %%p_bad, %%u_threads, %d;", TILE_LIMIT);
    push(out, "@%p_bad bra.uni ftlc_scalar;");
    push(out, "mov.u32 %u_block_y, %ctaid.y;");
    push(out, "mov.u32 %u_y, %tid.y;");
    push(out, "mov.u32 %u_tile, ftlc_tile;");
    push(out, "add.u32 %u_pitch, %u_threads, 1;");
    push(out, "mad.lo.u32 %u_x0, %u_block, %u_threads, %u_thread;");
    push(out, "mad.lo.u32 %u_y0, %u_block_y, %u_threads, %u_y;");
    push(out, "setp.lt.s32 %p_valid, %u_x0, %u_width;");
    push(out, "setp.lt.and.s32 %p_valid, %u_y0, %u_height, %p_valid;");
    push(out, "mad.lo.u32 %u_index, %u_y0, %u_width, %u_x0;");
    push(out, "mad.wide.u32 %a_addr, %u_index, 4, %a_src;");
    push(out, "mad.lo.u32 %u_pos, %u_y, %u_pitch, %u_thread;");
    push(out, "mad.lo.u32 %u_at, %u_pos, 4, %u_tile;");
    push(out, "@%p_valid ld.global.b32 %u_element, [%a_addr];");
    push(out, "@%p_valid st.shared.b32 [%u_at], %u_element;");
    push(out, "bar.sync 0;");
    push(out, "mad.lo.u32 %u_x0, %u_block, %u_threads, %u_y;");
    push(out, "mad.lo.u32 %u_y0, %u_block_y, %u_threads, %u_thread;");
    push(out, "setp.lt.s32 %p_valid, %u_x0, %u_width;");
    push(out, "setp.lt.and.s32 %p_valid, %u_y0, %u_height, %p_valid;");
    push(out, "@!%p_valid ret;");
    push(out, "mad.lo.u32 %u_pos, %u_thread, %u_pitch, %u_y;");
    push(out, "mad.lo.u32 %u_at, %u_pos, 4, %u_tile;");
    push(out, "ld.shared.b32 %u_element, [%u_at];");
    push(out, "mad.lo.u32 %u_index, %u_x0, %u_height, %u_y0;");
    push(out, "mad.wide.u32 %a_addr, %u_index, 4, %a_dst;");
    push(out, "st.global.b32 [%a_addr], %u_element;");
    push(out, "ret;");
}
