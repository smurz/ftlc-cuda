#include "ir.h"

static Inst *local(Block *p, Str name) {
    EACH(i, *p) if (eq(p->v[i].result, name)) return &p->v[i];
    return NULL;
}
static bool cleanup(Body *b, Block *p, Str bound) {
    bool tail = false, small = false;
    EACH(i, p->predecessors) {
        Block *q = block(b, p->predecessors.v[i]);
        Inst t = LAST(*q);
        if (q == p || !eq(t.op, "CondBr")) continue;
        Inst *test = local(q, t.args.v[0]);
        if (!test || test->args.n != 2) continue;
        Str *a = test->args.v;
        if (eq(test->op, "Uge") && eq(t.args.v[2], p->name) && eq(a[1], "2") && eq(a[0], bound)) small = true;
        if (eq(test->op, "Ult") && eq(t.args.v[1], p->name) && eq(a[1], bound)) tail = true;
    }
    return small && tail;
}
typedef struct {
    Body *b;
    Block *p;
    List copies;
    Str index, limit;
    unsigned step;
} Loop;
static unsigned induction(Loop *loop) {
    // Bound code growth when FTLC already peeled adjacent elements.
    enum { MAX_BODY = 48 };
    Block *p = loop->p;
    Inst term = LAST(*p);
    if (p->n < 2 || p->n > MAX_BODY || !eq(term.op, "CondBr") || !eq(term.args.v[1], p->name)) return 0;
    bool reads = false;
    EACH(i, *p) {
        Inst v = p->v[i];
        if (eq(v.op, "Syscall") || starts(v.op, "Store")) return 0;
        if (eq(v.op, "Call") && !among(v.callee, "@ftlc_max_f32 @ftlc_min_f32 @ftlc_exp_f32")) return 0;
        if (starts(v.op, "Load.")) reads = true;
    }
    Inst test = p->v[p->n - 2];
    if (!reads || !eq(test.op, "Ult") || !eq(test.result, term.args.v[0]) || test.args.n != 2) return 0;
    Str next = test.args.v[0], limit = test.args.v[1];
    Inst *inc = local(p, next);
    if (local(p, limit) || !inc || !eq(inc->op, "Add") || !eq(inc->kind, "i32") || inc->args.n != 2 ||
        !among(inc->args.v[1], "1 2"))
        return 0;
    Inst *idx = local(p, inc->args.v[0]);
    if (!idx || !eq(idx->op, "Phi")) return 0;
    Body *b = loop->b;
    EACH(i, b->moves) {
        Move m = b->moves.v[i];
        if (eq(m.from, p->name) && eq(m.to, p->name) && eq(m.dst, idx->result) && eq(m.operand, next) &&
            eq(m.kind, "i32")) {
            loop->step = number(inc->args.v[1]);
            if (loop->step == 1 && cleanup(b, p, limit)) return 0;
            loop->index = value(b, m.dst, "i32");
            loop->limit = value(b, limit, "i32");
            return loop->step;
        }
    }
    return 0;
}
static Str target(Loop *l, unsigned i) {
    return fmt("b%u", l->b->labels * i + number(l->p->name + 1));
}
static void chunk(Loop *l, List *out, unsigned n) {
    line(out, "cvt.u64.u32 %%base, %s;", l->index);
    for (unsigned lane = 0; lane < n; lane++) {
        if (lane) extend(out, l->copies);
        for (size_t i = 0; i + 1 < l->p->n; i++) {
            Inst *v = &l->p->v[i];
            if (eq(v->op, "ZExt") && v->args.n && eq(value(l->b, v->args.v[0], "i32"), l->index))
                line(out, "add.u64 %s, %%base, %u;", value(l->b, v->result, "i64"), lane * l->step);
            else emit(l->b, l->p, v, out);
        }
    }
}
void emit_block(Body *b, Block *p, unsigned factor, List *out) {
    Loop l = {.b = b, .p = p};
    line(out, "%s:", p->name);
    if (factor <= 1 || !induction(&l) || factor <= l.step) {
        EACH(i, *p) emit(b, p, &p->v[i], out);
        return;
    }
    factor /= l.step;
    Str prefix = target(&l, 1), main = target(&l, 2), done = target(&l, 3);
    reg(b, "%remaining", "u32");
    reg(b, "%base", "u64");
    edge(b, p->name, p->name, "", &l.copies);
    l.copies.n--;
    line(out, "setp.ge.u32 %%cond, %s, %s;", l.index, l.limit);
    line(out, "@%%cond bra %s;", prefix);
    line(out, "sub.u32 %%remaining, %s, %s;", l.limit, l.index);
    if (l.step == 2) {
        line(out, "setp.eq.u32 %%cond, %s, 4294967295;", l.limit);
        line(out, "@%%cond bra %s;", prefix);
        push(out, "add.u32 %remaining, %remaining, 1;");
        push(out, "shr.u32 %remaining, %remaining, 1;");
    }
    reg(b, "%bit", "u32");
    Str cond = value(b, LAST(*p).args.v[0], "i32");
    // Binary peeling leaves a multiple of the unroll factor.
    for (unsigned n = factor / 2; n > 1; n /= 2) {
        Str after = target(&l, n + 2);
        line(out, "and.b32 %%bit, %%remaining, %u;", n);
        push(out, "setp.eq.u32 %cond, %bit, 0;");
        line(out, "@%%cond bra %s;", after);
        chunk(&l, out, n);
        line(out, "setp.eq.u32 %%cond, %s, 0;", cond);
        line(out, "@%%cond bra %s;", done);
        extend(out, l.copies);
        line(out, "%s:", after);
    }
    push(out, "and.b32 %bit, %remaining, 1;");
    push(out, "setp.eq.u32 %cond, %bit, 0;");
    line(out, "@%%cond bra %s;", main);
    line(out, "%s:", prefix);
    for (size_t i = 0; i + 1 < p->n; i++)
        emit(b, p, &p->v[i], out);
    line(out, "setp.eq.u32 %%cond, %s, 0;", cond);
    line(out, "@%%cond bra %s;", done);
    extend(out, l.copies);
    line(out, "bra %s;", p->name);
    line(out, "%s:", main);
    chunk(&l, out, factor);
    line(out, "setp.ne.u32 %%cond, %s, 0;", cond);
    EACH(i, l.copies) line(out, "@%%cond %s", l.copies.v[i]);
    line(out, "@%%cond bra %s;", main);
    line(out, "%s:", done);
    edge(b, p->name, LAST(*p).args.v[2], "", out);
}
