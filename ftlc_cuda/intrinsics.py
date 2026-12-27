"""Lower the FTLC parser's opaque CUDA markers to native PTX instructions."""

import math
import struct


def f32(value):
    # PTX hex bit patterns keep literals single precision, including signed infinity.
    return "0f" + struct.pack(">f", float(value)).hex()


def f64(value):
    return "0d" + struct.pack(">d", float(value)).hex()


# Warp intrinsics require converged full warps with no partial masks or subwarps.
FULL_MASK = "0xffffffff"
LAST_LANE = 31
SHUFFLES = {"__shfl_down_sync": "down", "__shfl_xor_sync": "bfly", "__shfl_sync": "idx"}
ATOMICS = {"atomicAdd": "add.u32", "atomicOr": "or.b32", "atomicMin": "min.u32"}


def intrinsic(inst, dst, value):
    name, _, first = inst.args[0].partition(" ")
    args = (first, *inst.args[1:])

    def operands(result, *kinds):
        if inst.kind != result or len(args) != len(kinds):
            raise ValueError(f"bad intrinsic signature {inst}")
        return tuple(value(arg, kind) for arg, kind in zip(args, kinds))

    if not name.startswith("@"):
        raise ValueError(f"expected a direct call {inst}")
    name = name[1:]
    if name in ("ftlc_min_f32", "ftlc_max_f32"):
        a, b = operands("f32", "f32", "f32")
        op = "min" if name == "ftlc_min_f32" else "max"
        yield f"{op}.f32 {dst}, {a}, {b};"
    elif name in ATOMICS:
        opcode, kind = ATOMICS[name], "i32"
        if not first.startswith("%"):
            raise ValueError(f"expected a register address for {name}")
        address, operand = operands(kind, "i64", kind)
        yield f"atom.global.{opcode} {dst}, [{address}], {operand};"
    elif name in ("__ffs", "__popc"):
        x, = operands("i32", "i32")
        if name == "__popc":
            yield f"popc.b32 {dst}, {x};"
        else:
            # CUDA ffs is one based, with an explicit zero result for an empty mask.
            yield f"setp.ne.u32 %cond, {x}, 0;"
            yield f"brev.b32 {dst}, {x};"
            yield f"clz.b32 {dst}, {dst};"
            yield f"add.u32 {dst}, {dst}, 1;"
            yield f"selp.u32 {dst}, {dst}, 0, %cond;"
    elif name in SHUFFLES or name in ("__ballot_sync", "__any_sync", "__reduce_add_sync"):
        if first not in ("-1", "4294967295"):
            raise ValueError(f"requires a full warp mask {inst}")
        if name == "__reduce_add_sync":
            _, count = operands("i32", "i32", "i32")
            yield f"redux.sync.add.s32 {dst}, {count}, {FULL_MASK};"
        elif name in SHUFFLES:
            mode, kind = SHUFFLES[name], "f32"
            _, src, lane = operands(kind, "i32", kind, "i32")
            yield f"shfl.sync.{mode}.b32 {dst}, {src}, {lane}, {LAST_LANE}, {FULL_MASK};"
        else:
            _, pred = operands("i32", "i32", "i32")
            yield f"setp.ne.u32 %cond, {pred}, 0;"
            if name == "__ballot_sync":
                yield f"vote.sync.ballot.b32 {dst}, %cond, {FULL_MASK};"
            else:
                yield f"vote.sync.any.pred %cond, %cond, {FULL_MASK};"
                yield f"selp.u32 {dst}, 1, 0, %cond;"
    else:
        raise ValueError(f"unsupported FTLC call {inst}")
