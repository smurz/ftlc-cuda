"""Tiny test interpreter for the instructions used by examples. No CUDA driver or simulator."""

from itertools import product
import operator
import re
import struct

WARP = 32
WORD = 4  # Examples operate on dense 32-bit arrays.
STEPS = 10000  # Detect accidental infinite control flow in small correctness fixtures.
COMPARE = {"lt": operator.lt, "ge": operator.ge, "eq": operator.eq, "ne": operator.ne,
           "gt": operator.gt, "le": operator.le}


def decode(ptx, name):
    body = ptx.split(f".visible .entry {name}(", 1)[1].split("{", 1)[1].split("}", 1)[0]
    code, labels = [], {}
    for line in map(str.strip, body.splitlines()):
        if not line or line.startswith(".reg "):
            continue
        if line.endswith(":"):
            labels[line[:-1]] = len(code)
            continue
        guard = line.startswith("@%cond ")
        op, _, args = line.removeprefix("@%cond ").removesuffix(";").partition(" ")
        code.append((guard, op, args.split(", ")))
    return code, labels


def f32(number):
    return struct.unpack("f", struct.pack("f", number))[0]


def lane(code, labels, regs, params, memory):
    def read(x):
        if x.startswith("%"):
            return regs[x]
        if x.startswith("0f"):
            return struct.unpack(">f", bytes.fromhex(x[2:]))[0]
        return int(x, 0)

    def address(operand):
        addr = read(operand[1:-1])
        if addr not in memory:
            raise ValueError(f"invalid memory access at {addr}")
        return addr

    pc = 0
    for _ in range(STEPS):
        guard, op, args = code[pc]
        pc += 1
        if guard and not regs["%cond"]:
            continue
        dst, *values = args
        if op == "ret":
            return
        if op in ("bra", "bra.uni"):
            pc = labels[dst]
        elif op.startswith("ld.param."):
            regs[dst] = params[values[0][1:-1]]
        elif op == "createpolicy.fractional.L2::evict_first.b64":
            # Eviction priority affects residency only. Track the policy operand.
            if values != ["1.0"]:
                raise ValueError("unexpected eviction fraction")
            regs[dst] = "evict_first"
        elif op.startswith("ld.global."):
            regs[dst] = memory[address(values[0])]
        elif op.startswith("st.global."):
            if ".L2::cache_hint." in op and read(values[1]) != "evict_first":
                raise ValueError("unexpected cache policy")
            memory[address(dst)] = read(values[0])
        elif op == "atom.global.add.u32":
            addr = address(values[0])
            regs[dst] = memory[addr]
            memory[addr] += read(values[1])
        elif op.startswith("setp."):
            regs[dst] = COMPARE[op.split(".")[1]](*map(read, values))
        elif op == "shfl.sync.down.b32":
            src, delta, limit, mask = map(read, values)
            if limit != WARP - 1 or mask != (1 << WARP) - 1:
                raise ValueError("expected full-warp shuffle")
            regs[dst] = yield pc, src, delta
        elif op.startswith("selp."):
            regs[dst] = read(values[0] if read(values[2]) else values[1])
        elif op.startswith(("mov.", "cvt.")):
            regs[dst] = read(values[0])
        elif op.startswith(("sub.", "add.", "mul.", "max.", "min.", "and.", "shl.", "shr.")):
            func = {"sub": operator.sub, "add": operator.add, "mul": operator.mul, "max": max, "min": min,
                    "and": operator.and_,
                    "shl": operator.lshift, "shr": operator.rshift}[op.split(".")[0]]
            result = func(*map(read, values))
            regs[dst] = f32(result) if op.endswith(".f32") else result
        else:
            raise ValueError(f"unmodeled {op}")
    raise ValueError("step limit")


def warp(threads):
    # Lockstep is required only at shuffle sites. All lanes must arrive at the same PC.
    inputs = [None] * len(threads)
    while True:
        requests = []
        for thread, value in zip(threads, inputs, strict=True):
            try:
                requests.append(thread.send(value))
            except StopIteration:
                pass
        if not requests:
            return
        if len(requests) != WARP or len({pc for pc, _, _ in requests}) != 1:
            raise ValueError("divergent warp shuffle")
        inputs = [requests[i + delta][1] if i + delta < WARP else own
                  for i, (_, own, delta) in enumerate(requests)]


def launch(ptx, name, args, grid, block):
    """Lists are separate allocations with guard gaps. Test inputs avoid integer overflow."""
    code, labels = decode(ptx, name)
    arrays, params, memory = [], {}, {}
    base = 4096  # Leave address zero unmapped.
    for index, arg in enumerate(args):
        if isinstance(arg, list):
            arrays.append((base, arg))
            memory.update({base + WORD * i: x for i, x in enumerate(arg)})
            arg = base
            base += WORD * (len(arrays[-1][1]) + WARP)
        params[f"p{index}"] = arg
    for by, bx in product(range(grid[1]), range(grid[0])):
        threads = []
        for ty, tx in product(range(block[1]), range(block[0])):
            regs = {"%ctaid.x": bx, "%ctaid.y": by, "%tid.x": tx, "%tid.y": ty,
                    "%ntid.x": block[0], "%ntid.y": block[1], "%nctaid.x": grid[0], "%nctaid.y": grid[1]}
            threads.append(lane(code, labels, regs, params, memory))
        for start in range(0, len(threads), WARP):
            warp(threads[start:start+WARP])
    for base, array in arrays:
        array[:] = [memory[base + WORD * i] for i in range(len(array))]
