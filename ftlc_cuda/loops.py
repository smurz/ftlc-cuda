"""Expose independent global reads in short unsigned counted reductions."""

# Cap duplicated code and live loads. The scalar tail keeps every access in range.
UNROLL_WIDTHS = (1, 2, 4, 8, 16, 32)  # Binary peeling requires powers of two.
DEFAULT_UNROLL = 32  # Best across the three CSR sizes in the Ada pilot.
MAX_BODY = 48  # The frontend may already have combined two adjacent iterations.
PURE_CALLS = ("@ftlc_max_f32 ", "@ftlc_min_f32 ", "@ftlc_exp_f32 ")
UINT_MAX = (1 << 32) - 1  # Step two can wrap when the bound is the largest unsigned value.


def induction(body, label, block):
    if len(block) > MAX_BODY or block[-1].op != "CondBr" or block[-1].args[1] != label:
        return
    local = {i.result: i for i in block if i.result}
    if any(i.op == "Syscall" or i.op.startswith("Store") for i in block):
        return
    if any(i.op == "Call" and not i.args[0].startswith(PURE_CALLS) for i in block):
        return
    if not any(i.op in body.loads for i in block):
        return
    test = block[-2]
    if test.op != "Ult" or test.result != block[-1].args[0]:
        return
    nxt, limit = test.args
    inc = local.get(nxt)
    if limit in local or not inc or inc.op != "Add" or inc.kind != "i32" or inc.args[1] not in ("1", "2"):
        return
    index = inc.args[0]
    if index not in local or local[index].op != "Phi":
        return
    if (index, "i32", nxt) not in body.moves[label, label]:
        return
    return body.value(index, "i32"), body.value(limit, "i32"), int(inc.args[1])


def cleanup_loop(body, label, limit):
    # FTLC sends both short inputs and the remainder after a paired loop here.
    # Avoid cloning the single-step body. Keep its back edge and all tests intact.
    short = tail = False
    for pred in body.predecessors[label] - {label}:
        block = body.blocks[pred]
        if len(block) < 2 or block[-1].op != "CondBr":
            continue
        cond, yes, no = block[-1].args
        test = next((inst for inst in block if inst.result == cond), None)
        if test is None:
            continue
        if test.op == "Uge" and no == label and test.args[1] == "2":
            short |= test.args[0] == limit
        if test.op == "Ult" and yes == label:
            tail |= test.args[1] == limit
    return short and tail


def emit_block(body, label, block, factor):
    loop = induction(body, label, block) if factor > 1 else None
    if loop and loop[2] == 1 and cleanup_loop(body, label, block[-2].args[1]):
        loop = None
    if loop and factor > loop[2]:
        index, limit, step = loop
        yield from counted_loop(body, label, block, factor // step, index, limit, step)
    else:
        for inst in block:
            yield from body.emit(label, inst)


def counted_loop(body, label, block, factor, index, limit, step):
    start = max(int(name[1:]) for name in body.blocks) + 1

    def target(i):
        return "b" + str(start * i + int(label[1:]))

    prefix, main, done = (target(i) for i in (1, 2, 3))
    body.scratch.update({"%remaining": "u32", "%base": "u64"})
    copies = list(body.edge(label, label))[:-1]
    # An unguarded do-while can start at or past the limit. Execute it one step at a time.
    yield f"setp.ge.u32 %cond, {index}, {limit};"
    yield f"@%cond bra {prefix};"
    yield f"sub.u32 %remaining, {limit}, {index};"
    if step == 2:
        # Round the positive distance up to a count of two-element iterations.
        yield f"setp.eq.u32 %cond, {limit}, {UINT_MAX};"
        yield f"@%cond bra {prefix};"
        yield "add.u32 %remaining, %remaining, 1;"
        yield "shr.u32 %remaining, %remaining, 1;"
    body.scratch["%bit"] = "u32"
    cond = body.value(block[-1].args[0], "i32")

    def chunk(width):
        yield f"cvt.u64.u32 %base, {index};"
        for lane in range(width):
            if lane:
                yield from copies
            for inst in block[:-1]:
                if inst.op == "ZExt" and body.value(inst.args[0], "i32") == index:
                    yield f"add.u64 {body.value(inst.result, 'i64')}, %base, {lane * step};"
                else:
                    yield from body.emit(label, inst)

    # Peel the low bits in descending chunks, leaving a multiple of factor.
    width = factor // 2
    while width > 1:
        after = target(width + 2)
        yield f"and.b32 %bit, %remaining, {width};"
        yield "setp.eq.u32 %cond, %bit, 0;"
        yield f"@%cond bra {after};"
        yield from chunk(width)
        yield f"setp.eq.u32 %cond, {cond}, 0;"
        yield f"@%cond bra {done};"
        yield from copies
        yield after + ":"
        width //= 2
    yield "and.b32 %bit, %remaining, 1;"
    yield "setp.eq.u32 %cond, %bit, 0;"
    yield f"@%cond bra {main};"
    yield prefix + ":"
    for inst in block[:-1]:
        yield from body.emit(label, inst)
    yield f"setp.eq.u32 %cond, {cond}, 0;"
    yield f"@%cond bra {done};"
    yield from copies
    yield f"bra {label};"
    yield main + ":"
    # The full chunk fits: an extended index plus a constant cannot wrap here.
    yield from chunk(factor)
    yield f"setp.ne.u32 %cond, {cond}, 0;"
    yield from ("@%cond " + line for line in copies)
    yield f"@%cond bra {main};"
    yield done + ":"
    yield from body.edge(label, block[-1].args[2])
