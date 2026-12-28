#include "ir.h"
typedef struct {
    Str key, text;
} Opcode;
static const Opcode loads[] = {{"Load.i8", "u8"},   {"Load.i16", "u16"},  {"Load.i32", "u32"},  {"Load.si32", "u32"},
                               {"Load.i64", "u64"}, {"Load.si64", "u64"}, {"Load.sf32", "f32"}, {"Load.sf64", "f64"}};
static const Opcode arithmetic[] = {{"FMul", "mul.rn"}, {"FAdd", "add.rn"}, {"FSub", "sub.rn"}, {"FMax", "max"},
                                    {"FMin", "min"},    {"FDiv", "div.rn"}, {"Add", "add"},     {"Sub", "sub"},
                                    {"Mul", "mul.lo"},  {"And", "and"},     {"Or", "or"},       {"Xor", "xor"},
                                    {"Shl", "shl"},     {"Shr", "shr"},     {"UDiv", "div"},    {"URem", "rem"}};
static const Opcode relations[] = {{"Eq", "eq"},  {"Ne", "ne"},  {"Uge", "ge"},  {"Ult", "lt"},
                                   {"Ugt", "gt"}, {"Ule", "le"}, {"Slt", "lt"},  {"Sgt", "gt"},
                                   {"Sle", "le"}, {"Sge", "ge"}, {"FLe", "le"},  {"FGt", "gt"},
                                   {"FGe", "ge"}, {"FLt", "lt"}, {"FNe", "neu"}, {"FEq", "eq"}};
static Str get(const Opcode *table, size_t n, Str key) {
    for (size_t i = 0; i < n; i++)
        if (eq(key, table[i].key)) return table[i].text;
    return NULL;
}
#define LOOK(table) get(table, COUNT(table), op)
#define ARG(i, k) value(b, a[i], k)
static void arity(Inst *v, size_t n) {
    if (v->args.n != n) fail("wrong arity: %s", v->op);
}
void emit(Body *b, Block *p, Inst *v, List *out) {
    Str op = v->op, k = v->kind, *a = v->args.v, d = *v->result ? fmt("%%v%s", v->result + 1) : "";
    Str mnemonic;
    if (eq(op, "Arg")) {
        Param *param = argument(b, v);
        if (param->shared) {
            v->shared = eq(param->spec, "float*") ? "f32" : "i32";
            line(out, "mov.u64 %s, %s;", d, param->symbol);
        } else if (param->builtin) line(out, "mov.u32 %s, %%%s;", d, param->builtin);
        else line(out, "ld.param.%s %s, [%s];", width(k), d, param->symbol);
    } else if (eq(op, "Syscall")) {
        if ((v->args.n != 2 && v->args.n != 3) || !eq(a[0], "0")) fail("unsupported syscall");
        Inst *base = lookup(b, a[1]);
        if (!base || !base->shared) fail("expected shared address");
        Str type = base->shared, addr = ARG(1, "i64");
        if (v->args.n == 2 && eq(type, k)) line(out, "ld.shared.%s %s, [%s];", width(k), d, addr);
        else if (v->args.n == 3 && eq(k, "i64")) line(out, "st.shared.%s [%s], %s;", width(type), addr, ARG(2, type));
        else fail("unsupported shared access");
    } else if ((mnemonic = LOOK(loads))) {
        arity(v, 1);
        Str addr = ARG(0, "i64");
        if (eq(mnemonic, "u32") && eq(k, "i64")) {
            char sign = eq(op, "Load.si32") ? 's' : 'u';
            reg(b, "%index32", "u32");
            line(out, "ld.global.u32 %%index32, [%s];", addr);
            line(out, "cvt.%c64.%c32 %s, %%index32;", sign, sign, d);
        } else {
            bool promote = eq(mnemonic, "f32") && eq(k, "f64");
            Str want = among(mnemonic, "u8 u16 u32") ? "i32" : eq(mnemonic, "u64") ? "i64" : mnemonic;
            if (!promote && !eq(k, want)) fail("unsupported load type");
            line(out, "ld.global.%s %s, [%s];", mnemonic, promote ? "%loaded" : d, addr);
            if (promote) {
                reg(b, "%loaded", "f32");
                line(out, "cvt.f64.f32 %s, %%loaded;", d);
            }
        }
    } else if (among(op, "Store.i16 Store.i32 Store.i64 Store.f32 Store.f64")) {
        arity(v, 2);
        bool half = eq(op, "Store.i16");
        line(out, "st.global.%s [%s], %s;", half ? "u16" : width(op + 6), ARG(0, "i64"), ARG(1, half ? "i32" : op + 6));
    } else if (among(op, "ZExt SExt") && eq(k, "i64")) {
        arity(v, 1);
        char sign = eq(op, "SExt") ? 's' : 'u';
        line(out, "cvt.%c64.%c32 %s, %s;", sign, sign, d, ARG(0, "i32"));
    } else if (among(op, "UIToF SIToF") && *k == 'f') {
        arity(v, 1);
        Inst *x = lookup(b, a[0]);
        if (!x || *x->kind != 'i') fail("ambiguous conversion");
        line(out, "cvt.rn.%s.%c%s %s, %s;", k, *op == 'S' ? 's' : 'u', x->kind + 1, d, ARG(0, x->kind));
    } else if (eq(op, "FExt") && eq(k, "f64")) {
        arity(v, 1);
        line(out, "cvt.f64.f32 %s, %s;", d, ARG(0, "f32"));
    } else if (eq(op, "FTrunc") && eq(k, "f32")) {
        arity(v, 1);
        line(out, "cvt.rn.f32.f64 %s, %s;", d, ARG(0, "f64"));
    } else if ((mnemonic = LOOK(arithmetic))) {
        arity(v, 2);
        if ((*op == 'F') != (*k == 'f')) fail("bad arithmetic type");
        for (size_t i = 0; i < 2; i++) {
            Inst *x = lookup(b, a[i]);
            if (!x || !x->shared) continue;
            if (!eq(op, "Add") || !eq(k, "i64") || (i && lookup(b, a[0]) && lookup(b, a[0])->shared))
                fail("unsupported shared address");
            v->shared = x->shared;
        }
        Str type = among(op, "And Or Xor Shl") ? fmt("b%s", k + 1) : width(k);
        line(out, "%s.%s %s, %s, %s;", mnemonic, type, d, ARG(0, k), ARG(1, among(op, "Shl Shr") ? "i32" : k));
    } else if ((eq(op, "FNeg") && *k == 'f') || (eq(op, "FAbs") && eq(k, "f32"))) {
        arity(v, 1);
        line(out, "%s.%s %s, %s;", eq(op, "FAbs") ? "abs" : "neg", k, d, ARG(0, k));
    } else if (eq(op, "Select")) {
        arity(v, 3);
        line(out, "setp.ne.u32 %%cond, %s, 0;", ARG(0, "i32"));
        line(out, "selp.%s %s, %s, %s, %%cond;", width(k), d, ARG(1, k), ARG(2, k));
    } else if ((mnemonic = LOOK(relations))) {
        arity(v, 2);
        Inst *x = lookup(b, a[0]);
        if (!x) x = lookup(b, a[1]);
        if (!x || (*x->kind == 'f') != (*op == 'F')) fail("ambiguous comparison");
        Str type = x->kind;
        line(out, "setp.%s.%s %%cond, %s, %s;", mnemonic, *op == 'S' ? fmt("s%s", type + 1) : width(type), ARG(0, type),
             ARG(1, type));
        line(out, "selp.u32 %s, 1, 0, %%cond;", d);
    } else if (eq(op, "Call")) intrinsic(b, v, d, out);
    else if (eq(op, "CondBr")) {
        line(out, "setp.ne.u32 %%cond, %s, 0;", ARG(0, "i32"));
        edge(b, p->name, a[1], "@%cond ", out);
        edge(b, p->name, a[2], "", out);
    } else if (eq(op, "Br")) edge(b, p->name, a[0], "", out);
    else if (eq(op, "Ret")) push(out, "ret;");
    else if (!eq(op, "Phi")) fail("unsupported IR operation %s", op);
}
