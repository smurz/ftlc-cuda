"""Register tiles for square matrix products."""
from .matching import Block
from .patterns import INDEX, add, below, mul, read
from .reduction_rules import paired_sum

ROW = add(mul("ctaid.y", "ntid.y"), "tid.y")
BASE = mul(ROW, "n")
SIDE = 16  # One square CUDA tile with eight warps.
MIN_SIDE = 6 * SIDE  # Small grids benefit from one thread per output.
MAX_SIDE = (1 << 16) - 1  # Squaring a larger side can overflow 32-bit addresses.
DEPTH = 8  # Bound simultaneous operand loads and keep the remainder short.
ROWS = 2  # Reuse each right-hand coefficient across two independent rows.
COLS = 1  # A full 16-column span keeps adjacent accesses coalesced.


def matrix_rule():
    def operands(item, index):
        return (read(item, "a", add(BASE, index)),
                read(item + "_b", "b", add(mul(index, "n"), INDEX)))

    args = dict(a="float*", b="float*", dst="float*", n="unsigned")
    bounds = dict(entry=Block(below(ROW, "n", ("column",))),
                  column=Block(below(INDEX, "n", ("nonempty",))))
    return paired_sum(args, bounds, "n", add(BASE, INDEX), operands,
                      lambda item: ("f32", "FMul", item, item + "_b"))


MATMUL = matrix_rule()


def matmul(depth=DEPTH):
    yield f"""
        mov.u32 %u_height, %ntid.y;
        setp.ne.u32 %p_bad, %u_height, {SIDE};
        setp.ne.or.u32 %p_bad, %u_threads, {SIDE}, %p_bad;
        setp.lt.or.u32 %p_bad, %u_n, {MIN_SIDE}, %p_bad;
        setp.gt.or.u32 %p_bad, %u_n, {MAX_SIDE}, %p_bad;
        @%p_bad bra.uni ftlc_scalar;
        mov.u32 %u_by, %ctaid.y;
        mov.u32 %u_ty, %tid.y;
        mad.lo.u32 %u_lane, %u_ty, {SIDE}, %u_thread;
        setp.ge.u32 %p_out, %u_lane, {SIDE * SIDE // (ROWS * COLS)};
        @%p_out ret;
        shr.u32 %u_iy, %u_lane, {(SIDE // COLS).bit_length()-1};
        and.b32 %u_ix, %u_lane, {SIDE // COLS - 1};
        mad.lo.u32 %u_y, %u_by, {SIDE}, %u_iy;
        mad.lo.u32 %u_x, %u_block, {SIDE}, %u_ix;
        setp.ge.u32 %p_out, %u_y, %u_n;
        setp.ge.or.u32 %p_out, %u_x, %u_n, %p_out;
        @%p_out ret;
    """
    # A partial tile maps unused reads to row or column zero. Mask its stores.
    for i in range(ROWS):
        yield f"add.u32 %u_row{i}, %u_y, {i * SIDE // ROWS};"
        yield f"setp.lt.u32 %p_row{i}, %u_row{i}, %u_n;"
        yield f"mul.lo.u32 %u_base{i}, %u_row{i}, %u_n;"
        yield f"selp.u32 %u_start{i}, %u_base{i}, 0, %p_row{i};"
        for j in range(COLS):
            yield f"mov.f32 %f_acc{i}_{j}, 0f00000000;"
    for j in range(COLS):
        yield f"add.u32 %u_col{j}, %u_x, {j * SIDE // COLS};"
        yield f"setp.lt.u32 %p_col{j}, %u_col{j}, %u_n;"
        yield f"selp.u32 %u_begin{j}, %u_col{j}, 0, %p_col{j};"
    yield "mov.u32 %u_k, 0;"
    yield f"sub.u32 %u_stop, %u_n, {depth-1};"
    yield "product_loop:"
    yield from tile(depth)
    yield f"add.u32 %u_k, %u_k, {depth};"
    yield "setp.lt.u32 %p_more, %u_k, %u_stop;"
    yield "@%p_more bra.uni product_loop;"
    yield "setp.eq.u32 %p_end, %u_k, %u_n;"
    yield "@%p_end bra.uni store_tile;"
    yield "product_tail:"
    yield from tile(1)
    yield "add.u32 %u_k, %u_k, 1;"
    yield "setp.lt.u32 %p_more, %u_k, %u_n;"
    yield "@%p_more bra.uni product_tail;"
    yield "store_tile:"
    for i in range(ROWS):
        for j in range(COLS):
            yield f"and.pred %p_store, %p_row{i}, %p_col{j};"
            yield f"add.u32 %u_at, %u_base{i}, %u_col{j};"
            yield "mad.wide.u32 %a_out, %u_at, 4, %a_dst;"
            yield f"@%p_store st.global.f32 [%a_out], %f_acc{i}_{j};"
    yield "ret;"


def tile(depth):
    for k in range(depth):
        yield f"add.u32 %u_l{k}, %u_k, {k};"
        for i in range(ROWS):
            yield f"add.u32 %u_at, %u_start{i}, %u_l{k};"
            yield "mad.wide.u32 %a_src, %u_at, 4, %a_a;"
            yield f"ld.global.f32 %f_a{i}_{k}, [%a_src];"
        for j in range(COLS):
            yield f"mad.lo.u32 %u_at, %u_l{k}, %u_n, %u_begin{j};"
            yield "mad.wide.u32 %a_src, %u_at, 4, %a_b;"
            yield f"ld.global.f32 %f_b{j}_{k}, [%a_src];"
    for k in range(depth):
        for i in range(ROWS):
            for j in range(COLS):
                yield f"fma.rn.f32 %f_acc{i}_{j}, %f_a{i}_{k}, %f_b{j}_{k}, %f_acc{i}_{j};"
