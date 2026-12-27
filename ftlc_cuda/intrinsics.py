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


def intrinsic(inst, dst, value, scratch):
    name, _, first = inst.args[0].partition(" ")
    args = (first, *inst.args[1:])

    def operands(result, *kinds):
        if inst.kind != result or len(args) != len(kinds):
            raise ValueError(f"bad intrinsic signature {inst}")
        return tuple(value(arg, kind) for arg, kind in zip(args, kinds))

    if not name.startswith("@"):
        raise ValueError(f"expected a direct call {inst}")
    name = name[1:]
    if name == "ftlc_exp_f32":
        x, = operands("f32", "f32")
        yield f"mul.rn.f32 {dst}, {x}, {f32(math.log2(math.e))};"
        yield f"ex2.approx.ftz.f32 {dst}, {dst};"
    elif name in ("__half2float", "__bfloat162float"):
        x, = operands("f32", "i32")
        if name == "__half2float":
            scratch["%packed"] = "b16"
            yield f"cvt.u16.u32 %packed, {x};"
            yield f"cvt.f32.f16 {dst}, %packed;"
        else:
            # The upper half of an FP32 bit pattern is its truncated BF16 value.
            scratch["%expanded"] = "b32"
            yield f"shl.b32 %expanded, {x}, 16;"
            yield f"mov.b32 {dst}, %expanded;"
    elif name in ("__float2half_rn", "__float2bfloat16_rn"):
        x, = operands("i32", "f32")
        fmt = "f16" if name == "__float2half_rn" else "bf16"
        scratch["%packed"] = "b16"
        yield f"cvt.rn.{fmt}.f32 %packed, {x};"
        yield f"cvt.u32.u16 {dst}, %packed;"
    elif name == "ftlc_barrier":
        operands("i32", "i32")
        yield "bar.sync 0;"
    elif name in ("ftlc_min_f32", "ftlc_max_f32"):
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
