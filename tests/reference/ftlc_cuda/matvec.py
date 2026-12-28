"""Register blocking for a dense square matrix and one shared vector."""

from .warp import reduce_warp, row_grid

MV_GROUP = 8  # Each subgroup keeps eight output rows in flight.
MV_FRAGMENTS = 3  # A 24-column tile reduced register use in the Ada trial.


def matvec(fragments=MV_FRAGMENTS):
    # One full-warp CTA with more than half its rows live amortizes vector reuse.
    yield """
        shr.u32 %u_half, %u_threads, 1;
        setp.le.u32 %p_bad, %u_rows, %u_half;
        @%p_bad bra.uni ftlc_scalar;
        setp.gt.u32 %p_bad, %u_rows, %u_threads;
        @%p_bad bra.uni ftlc_scalar;
        setp.ne.u32 %p_bad, %u_blocks, 1;
        @%p_bad bra.uni ftlc_scalar;
    """
    yield from row_grid(MV_GROUP)
    for t in range(MV_GROUP):
        yield f"""
        mad.lo.u32 %u_row{t}, %u_warps, {t}, %u_row;
        setp.lt.u32 %p_active{t}, %u_row{t}, %u_rows;
        mul.lo.u32 %u_base{t}, %u_row{t}, %u_rows;
        mov.f32 %f_sum{t}, 0f00000000;
        """
    yield """
        mov.u32 %u_k, %u_lane;
    mv_loop:
    """
    yield from column_tile(fragments)
    yield f"""
        add.u32 %u_k, %u_k, {MV_GROUP * fragments};
        setp.lt.u32 %p_more, %u_k, %u_rows;
        @%p_more bra mv_loop;
        setp.eq.u32 %p_head, %u_lane, 0;
    """
    for t in range(MV_GROUP):
        yield from reduce_warp("add.rn.f32", f"%f_sum{t}", MV_GROUP)
        yield f"""
        mad.wide.u32 %a_out, %u_row{t}, 4, %a_dst;
        and.pred %p_writer, %p_head, %p_active{t};
        @%p_writer st.global.f32 [%a_out], %f_sum{t};
        """
    yield "ret;"


def column_tile(fragments):
    # The vector fragment is loaded once for every group of matrix rows.
    for i in range(fragments):
        yield f"""
        add.u32 %u_col{i}, %u_k, {i*MV_GROUP};
        setp.lt.u32 %p_live{i}, %u_col{i}, %u_rows;
        mad.wide.u32 %a_vec{i}, %u_col{i}, 4, %a_vec;
        mov.f32 %f_v{i}, 0f00000000;
        @%p_live{i} ld.global.f32 %f_v{i}, [%a_vec{i}];
        """
    for t in range(MV_GROUP):
        for i in range(fragments):
            yield f"""
            and.pred %p_read, %p_live{i}, %p_active{t};
            add.u32 %u_idx, %u_base{t}, %u_col{i};
            mad.wide.u32 %a_val, %u_idx, 4, %a_src;
            mov.f32 %f_a{t}_{i}, 0f00000000;
            @%p_read ld.global.f32 %f_a{t}_{i}, [%a_val];
            """
    for t in range(MV_GROUP):
        for i in range(fragments):
            yield f"mul.rn.f32 %f_value, %f_a{t}_{i}, %f_v{i};"
            yield f"add.rn.f32 %f_sum{t}, %f_sum{t}, %f_value;"
