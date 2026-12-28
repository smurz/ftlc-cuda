#include "ir.h"
#include <ctype.h>

Str width(Str k) {
    if (eq(k, "i32")) return "u32";
    if (eq(k, "i64")) return "u64";
    if (among(k, "f32 f64")) return k;
    fail("unsupported type %s", k);
}
Block *block(Body *b, Str name) {
    EACH(i, *b) if (eq(b->v[i].name, name)) return &b->v[i];
    return NULL;
}
Inst *lookup(Body *b, Str name) {
    if (*name != '%') return NULL;
    EACH(i, *b) {
        Block *p = &b->v[i];
        EACH(j, *p) if (eq(p->v[j].result, name)) return &p->v[j];
    }
    return NULL;
}
Param *argument(Body *b, Inst *v) {
    if (!v || !eq(v->op, "Arg")) return NULL;
    if (v->args.n != 1 || *v->args.v[0] != '#') fail("invalid argument");
    unsigned n = number(v->args.v[0] + 1);
    if (n >= b->kernel.args.n || !eq(b->kernel.args.v[n].kind, v->kind)) fail("wrong parameter type");
    return &b->kernel.args.v[n];
}
static void connect(Body *b, Str from, Str to) {
    Block *dest = block(b, to);
    if (!dest || find(dest->predecessors, from) >= 0) fail("invalid successor %s", to);
    push(&dest->predecessors, from);
}
static void merge(Body *b, Block *p, Inst *v) {
    List seen = {0};
    Match m;
    if (!v->args.n || v->args.n != p->predecessors.n || (v->args.n == 1 && eq(p->predecessors.v[0], p->name)))
        fail("invalid merge in %s", p->name);
    EACH(i, v->args) {
        if (!match("^\\[(b[0-9]+): (.+)\\]$", v->args.v[i], &m) || find(p->predecessors, m.g[1]) < 0 ||
            find(seen, m.g[1]) >= 0)
            fail("invalid phi");
        push(&seen, m.g[1]);
        Move mv = {m.g[1], p->name, v->result, v->kind, m.g[2]};
        APPEND(b->moves, mv);
    }
}
static Inst instruction(Body *b, Str s) {
    Inst v = {.result = "", .kind = "", .callee = ""};
    if (*s == '%') {
        Str colon = strchr(s, ':'), end = strstr(s, " = ");
        if (!colon || !end || colon >= end) fail("malformed IR result");
        v.result = slice(s, colon - s);
        number(v.result + 1);
        if (lookup(b, v.result)) fail("duplicate definition %s", v.result);
        v.kind = slice(colon + 1, end - colon - 1);
        width(v.kind);
        s = end + 3;
    }
    v.op = slice(s, strcspn(s, " !"));
    s += strlen(v.op);
    if (starts(s, "!t")) s += 2 + strspn(s + 2, "0123456789");
    if (*s && *s != ' ') fail("malformed IR instruction");
    s = skip(s);
    if (eq(v.op, "Call")) {
        size_t n = strcspn(s, " ");
        v.callee = slice(s, n);
        s = skip(s + n);
    }
    if (*s) v.args = split(s, ", ");
    return v;
}
Body parse_ir(Kernel kernel, Str ir) {
    Body b = {.kernel = kernel};
    List kinds = {0};
    EACH(i, kernel.args) push(&kinds, kernel.args.v[i].kind);
    Str sig = fmt("func %s(%s) -> void {\n", kernel.name, join(kinds, ", "));
    Str start = strstr(ir, sig);
    if (!start || (start != ir && start[-1] != '\n')) fail("missing signature %s", sig);
    start += strlen(sig);
    Str end = strstr(start, "\n}");
    if (!end) fail("missing end for %s", kernel.name);
    List lines = split(slice(start, end - start), "\n");
    Block *current = NULL;
    EACH(i, lines) {
        Str s = lines.v[i];
        s = trim(slice(s, strcspn(s, ";")));
        if (!*s) continue;
        if (*s == 'b' && s[strlen(s) - 1] == ':') {
            Str label = slice(s, strlen(s) - 1);
            unsigned n = number(label + 1);
            if (block(&b, label)) fail("duplicate label");
            if (n >= b.labels) b.labels = n + 1;
            Block fresh = {.name = label};
            APPEND(b, fresh);
            current = &LAST(b);
            continue;
        }
        if (!current || (current->n && among(LAST(*current).op, "Br CondBr Ret"))) fail("bad IR block");
        Inst v = instruction(&b, s);
        APPEND((*current), v);
    }
    if (!b.n) fail("empty kernel");
    EACH(i, b) {
        Block *p = &b.v[i];
        if (!p->n) fail("empty block");
        Inst t = LAST(*p);
        if (eq(t.op, "Br") && t.args.n == 1) connect(&b, p->name, t.args.v[0]);
        else if (eq(t.op, "CondBr") && t.args.n == 3) {
            connect(&b, p->name, t.args.v[1]);
            connect(&b, p->name, t.args.v[2]);
        } else if (!eq(t.op, "Ret") || t.args.n) fail("unterminated block %s", p->name);
    }
    EACH(i, b) EACH(j, b.v[i]) if (eq(b.v[i].v[j].op, "Phi")) merge(&b, &b.v[i], &b.v[i].v[j]);
    return b;
}

Str value(Body *b, Str a, Str kind) {
    if (*a == '%') {
        Inst *v = lookup(b, a);
        if (!v || !eq(v->kind, kind)) fail("unexpected register %s for %s", a, kind);
        return fmt("%%v%s", a + 1);
    }
    if (*kind == 'f') {
        char *end;
        double x = strtod(a, &end);
        if (!*a || *end) fail("invalid float literal %s", a);
        if (eq(kind, "f32")) {
            float f = (float)x;
            uint32_t bits;
            memcpy(&bits, &f, sizeof f);
            return fmt("0f%08x", bits);
        }
        uint64_t bits;
        memcpy(&bits, &x, sizeof x);
        return fmt("0d%016llx", (unsigned long long)bits);
    }
    Str digits = a + (*a == '-');
    if (!*digits || digits[strspn(digits, "0123456789")]) fail("invalid integer %s", a);
    return a;
}
void reg(Body *b, Str name, Str type) {
    if (find(b->scratch, name) >= 0) return;
    push(&b->scratch, name);
    push(&b->types, type);
}
// A phi edge is a parallel assignment. Preserve inputs that another move overwrites.
void edge(Body *b, Str src, Str dest, Str guard, List *out) {
    List dst = {0}, saved = {0};
    EACH(i, b->moves) {
        Move v = b->moves.v[i];
        if (eq(v.from, src) && eq(v.to, dest)) push(&dst, v.dst);
    }
    EACH(i, b->moves) {
        Move v = b->moves.v[i];
        if (!eq(v.from, src) || !eq(v.to, dest)) continue;
        if (find(dst, v.operand) >= 0 && find(saved, v.operand) < 0) {
            Str tmp = fmt("%%copy%s", v.operand + 1);
            push(&saved, v.operand);
            reg(b, tmp, width(v.kind));
            line(out, "%smov.%s %s, %s;", guard, width(v.kind), tmp, value(b, v.operand, v.kind));
        }
    }
    EACH(i, b->moves) {
        Move v = b->moves.v[i];
        if (!eq(v.from, src) || !eq(v.to, dest)) continue;
        Str x = find(saved, v.operand) >= 0 ? fmt("%%copy%s", v.operand + 1) : value(b, v.operand, v.kind);
        line(out, "%smov.%s %s, %s;", guard, width(v.kind), value(b, v.dst, v.kind), x);
    }
    line(out, "%sbra %s;", guard, dest);
}
