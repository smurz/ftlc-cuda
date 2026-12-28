#include "ir.h"

static void signature(Inst *v, Str result, size_t args) {
    if (!eq(v->kind, result) || v->args.n != args) fail("bad intrinsic signature %s", v->callee);
}
void intrinsic(Body *b, Inst *v, Str d, List *out) {
    if (*v->callee != '@' || !*d || !v->args.n) fail("expected a direct intrinsic call");
    Str name = v->callee + 1, *a = v->args.v;
    if (eq(name, "ftlc_exp_f32")) {
        signature(v, "f32", 1);
        line(out, "mul.rn.f32 %s, %s, 0f3fb8aa3b;", d, value(b, a[0], "f32"));
        line(out, "ex2.approx.ftz.f32 %s, %s;", d, d);
    } else if (among(name, "__half2float __bfloat162float")) {
        signature(v, "f32", 1);
        Str x = value(b, a[0], "i32");
        if (eq(name, "__half2float")) {
            reg(b, "%packed", "b16");
            line(out, "cvt.u16.u32 %%packed, %s;", x);
            line(out, "cvt.f32.f16 %s, %%packed;", d);
        } else {
            reg(b, "%expanded", "b32");
            line(out, "shl.b32 %%expanded, %s, 16;", x);
            line(out, "mov.b32 %s, %%expanded;", d);
        }
    } else if (among(name, "__float2half_rn __float2bfloat16_rn")) {
        signature(v, "i32", 1);
        reg(b, "%packed", "b16");
        line(out, "cvt.rn.%s.f32 %%packed, %s;", eq(name, "__float2half_rn") ? "f16" : "bf16", value(b, a[0], "f32"));
        line(out, "cvt.u32.u16 %s, %%packed;", d);
    } else if (eq(name, "ftlc_barrier")) {
        signature(v, "i32", 1);
        value(b, a[0], "i32");
        push(out, "bar.sync 0;");
    } else if (among(name, "ftlc_min_f32 ftlc_max_f32")) {
        signature(v, "f32", 2);
        line(out, "%s.f32 %s, %s, %s;", eq(name, "ftlc_min_f32") ? "min" : "max", d, value(b, a[0], "f32"),
             value(b, a[1], "f32"));
    } else if (among(name, "atomicAdd atomicOr atomicMin")) {
        signature(v, "i32", 2);
        if (*a[0] != '%') fail("expected a register address");
        Str op = eq(name, "atomicAdd") ? "add.u32" : eq(name, "atomicOr") ? "or.b32" : "min.u32";
        line(out, "atom.global.%s %s, [%s], %s;", op, d, value(b, a[0], "i64"), value(b, a[1], "i32"));
    } else if (among(name, "__ffs __popc")) {
        signature(v, "i32", 1);
        Str x = value(b, a[0], "i32");
        if (eq(name, "__popc")) line(out, "popc.b32 %s, %s;", d, x);
        else {
            line(out, "setp.ne.u32 %%cond, %s, 0;", x);
            line(out, "brev.b32 %s, %s;", d, x);
            line(out, "clz.b32 %s, %s;", d, d);
            line(out, "add.u32 %s, %s, 1;", d, d);
            line(out, "selp.u32 %s, %s, 0, %%cond;", d, d);
        }
    } else {
        if (!among(name, "__shfl_down_sync __shfl_xor_sync __shfl_sync __reduce_add_sync __ballot_sync __any_sync"))
            fail("unsupported FTLC call %s", name);
        if (!among(a[0], "-1 4294967295")) fail("requires a full warp mask");
        if (starts(name, "__shfl")) {
            signature(v, "f32", 3);
            Str mode = eq(name, "__shfl_sync") ? "idx" : eq(name, "__shfl_down_sync") ? "down" : "bfly";
            line(out, "shfl.sync.%s.b32 %s, %s, %s, 31, 0xffffffff;", mode, d, value(b, a[1], "f32"),
                 value(b, a[2], "i32"));
        } else {
            signature(v, "i32", 2);
            Str x = value(b, a[1], "i32");
            if (eq(name, "__reduce_add_sync")) line(out, "redux.sync.add.s32 %s, %s, 0xffffffff;", d, x);
            else {
                line(out, "setp.ne.u32 %%cond, %s, 0;", x);
                if (eq(name, "__ballot_sync")) line(out, "vote.sync.ballot.b32 %s, %%cond, 0xffffffff;", d);
                else {
                    push(out, "vote.sync.any.pred %cond, %cond, 0xffffffff;");
                    line(out, "selp.u32 %s, 1, 0, %%cond;", d);
                }
            }
        }
    }
}
