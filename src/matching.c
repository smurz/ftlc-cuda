#include "ir.h"

typedef struct {
    Str name, operation, parameters;
    bool shared;
    Str graph;
} Rule;
static const Rule rules[] = {
#include "rules.inc"
};
typedef struct Term {
    Str word;
    struct Term *v;
    size_t n, cap;
} Term;
typedef struct {
    Body *b;
    List roles, specs, values, registers;
    List bound, symbols;
} MatchState;
typedef struct {
    Str from, to;
    Term edge;
} Pending;

static Term read_term(Str *spec) {
    Str s = skip(*spec);
    Term t = {0};
    if (*s == '(') {
        s = skip(s + 1);
        while (*s && *s != ')') {
            Term item = read_term(&s);
            APPEND(t, item);
            s = skip(s);
        }
        if (!*s) fail("unterminated schedule term");
        *spec = s + 1;
    } else {
        size_t n = strcspn(s, " ()");
        if (!n) fail("empty schedule term");
        t.word = slice(s, n);
        *spec = s + n;
    }
    return t;
}
static bool term(MatchState *m, Str actual, Term want);
static bool operation(MatchState *m, Inst *v, Term expr) {
    Term *args = expr.v;
    Str type = eq(args[0].word, "-") ? "" : args[0].word;
    if (!eq(type, v->kind) || !eq(args[1].word, v->op)) return false;
    size_t start = 2;
    if (eq(v->op, "Call") && !eq(v->callee, args[start++].word)) return false;
    if (v->args.n + start != expr.n) return false;
    size_t before = m->bound.n;
    EACH(i, v->args) {
        if (term(m, v->args.v[i], args[i + start])) continue;
        if (!among(v->op, "Add Mul")) return false;
        // Only integer addition and multiplication can swap their operands here.
        m->bound.n = m->symbols.n = before;
        EACH(j, v->args) if (!term(m, v->args.v[v->args.n - j - 1], args[j + start])) return false;
        break;
    }
    return true;
}
static bool pure(Str op) {
    return among(op, "Arg Add Mul Sub Shl ZExt SExt FAdd FMul FDiv FSub Ult Uge Ugt Ule Slt Sge Sgt Sle");
}
static bool term(MatchState *m, Str operand, Term want) {
    Inst *v = lookup(m->b, operand);
    if (!want.word) return v && pure(v->op) && operation(m, v, want);
    int named = find(m->values, want.word);
    if (named >= 0) return eq(m->registers.v[named], operand);
    if (*operand != '%') return eq(operand, want.word);
    Param *param = argument(m->b, v);
    if (!param) return false;
    if (param->builtin) return eq(param->builtin, want.word);
    int role = find(m->roles, want.word);
    if (role < 0 || !eq(m->specs.v[role], param->spec)) return false;
    int prior = find(m->bound, want.word);
    if (prior >= 0) return eq(m->symbols.v[prior], param->symbol);
    push(&m->bound, want.word);
    push(&m->symbols, param->symbol);
    return true;
}
static bool test_branch(MatchState *m, Inst t, Term cmp, Str *yes, Str *no) {
    if (!eq(t.op, "CondBr")) return false;
    Inst *v = lookup(m->b, t.args.v[0]);
    if (!v || !eq(v->kind, "i32") || !pure(v->op) || v->args.n != 2 || v->op[0] != cmp.v[0].word[0]) return false;
    Str rel = v->op + 1;
    if (!among(rel, "lt ge gt le")) return false;
    bool invert = among(rel, "ge le"), reverse = among(rel, "gt le");
    *yes = t.args.v[invert ? 2 : 1];
    *no = t.args.v[invert ? 1 : 2];
    return term(m, v->args.v[0], cmp.v[reverse ? 2 : 1]) && term(m, v->args.v[1], cmp.v[reverse ? 1 : 2]);
}
static Block effects(Block p) {
    Block result = {0};
    for (size_t i = 0; i + 1 < p.n; i++)
        if (!pure(p.v[i].op)) APPEND(result, p.v[i]);
    return result;
}
static bool check_effects(MatchState *m, Block events, Term phis, Term expected) {
    if (events.n != phis.n + expected.n) return false;
    EACH(i, phis) {
        Inst v = events.v[i];
        Term phi = phis.v[i];
        if (!eq(v.op, "Phi") || !eq(v.kind, phi.v[0].word)) return false;
        push(&m->values, phi.v[1].word);
        push(&m->registers, v.result);
    }
    EACH(i, expected) {
        size_t first = phis.n + i;
        Term e = expected.v[i];
        bool found = false;
        // A consecutive group of ordinary loads may arrive in either order.
        for (size_t j = first; j < events.n; j++) {
            Inst v = events.v[j];
            bool load = starts(v.op, "Load.");
            if (j != first && !load) break;
            size_t before = m->bound.n;
            if (operation(m, &v, e.v[1])) {
                Str key = e.v[0].word;
                if (!eq(key, "-")) {
                    push(&m->values, key);
                    push(&m->registers, v.result);
                }
                memmove(events.v + first + 1, events.v + first, (j - first) * sizeof(Inst));
                found = true;
                break;
            }
            m->bound.n = m->symbols.n = before;
            if (!load) break;
        }
        if (!found) return false;
    }
    return true;
}
static bool graph_matches(MatchState *m, Str spec) {
    List labels = {0}, names = {0}, visited = {0};
    Term graph = {0};
    while (*spec) {
        Term t = read_term(&spec);
        APPEND(graph, t);
    }
    struct {
        Pending *v;
        size_t n, cap;
    } stack = {0};
    Str first = "(entry)";
    Pending start = {"", m->b->v[0].name, read_term(&first)};
    APPEND(stack, start);
    while (stack.n) {
        Pending next = stack.v[--stack.n];
        Block *p = block(m->b, next.to);
        if (!p) return false;
        Block events = effects(*p);
        size_t hops = 0;
        while (!events.n && eq(LAST(*p).op, "Br")) {
            if (++hops > m->b->n) return false;
            if (find(visited, p->name) < 0) push(&visited, p->name);
            next.from = p->name;
            p = block(m->b, LAST(*p).args.v[0]);
            events = effects(*p);
        }
        Term edge = next.edge;
        size_t arg = edge.n ? 1 : 0;
        EACH(i, m->b->moves) {
            Move v = m->b->moves.v[i];
            if (eq(v.from, next.from) && eq(v.to, p->name) && (arg >= edge.n || !term(m, v.operand, edge.v[arg++])))
                return false;
        }
        if (arg != edge.n) return false;
        if (find(visited, p->name) < 0) push(&visited, p->name);
        Inst t = LAST(*p);
        if (!edge.n) {
            if (events.n || !eq(t.op, "Ret")) return false;
            continue;
        }
        Str role = edge.v[0].word;
        int prior = find(names, role);
        if (prior >= 0) {
            if (!eq(labels.v[prior], p->name)) return false;
            continue;
        }
        if (find(labels, p->name) >= 0) return false;
        push(&labels, p->name);
        push(&names, role);
        Term def = {0};
        EACH(i, graph) if (eq(graph.v[i].v[0].word, role)) def = graph.v[i];
        if (!def.n || !check_effects(m, events, def.v[1], def.v[2])) return false;
        Term end = def.v[3];
        if (eq(end.v[0].word, "if")) {
            Str yes, no;
            if (!test_branch(m, t, end.v[1], &yes, &no)) return false;
            Pending a = {p->name, yes, end.v[2]}, b = {p->name, no, end.v[3]};
            APPEND(stack, a);
            APPEND(stack, b);
        } else if (eq(t.op, "Br")) {
            Pending a = {p->name, t.args.v[0], end.v[1]};
            APPEND(stack, a);
        } else if (end.v[1].n || !eq(t.op, "Ret")) return false;
    }
    return names.n == graph.n && visited.n == m->b->n;
}
Binding recognize(Body *b, Str special) {
    List params = {0};
    size_t shared = 0;
    EACH(i, b->kernel.args) {
        Param p = b->kernel.args.v[i];
        if (p.shared) {
            if (!eq(p.spec, "float*")) return (Binding){0};
            shared++;
        }
        if (!p.builtin) push(&params, p.spec);
    }
    for (size_t r = 0; r < COUNT(rules); r++) {
        Rule rule = rules[r];
        if (special ? !eq(special, rule.name) : among(rule.name, "gather scatter")) continue;
        if (rule.shared != shared) continue;
        MatchState m = {.b = b};
        List fields = split(rule.parameters, " ");
        if (fields.n != params.n) continue;
        bool *used = alloc_bytes(fields.n * sizeof(bool));
        EACH(i, fields) {
            Str colon = strchr(fields.v[i], ':');
            EACH(j, params) if (!used[j] && eq(colon + 1, params.v[j])) {
                used[j] = true;
                push(&m.roles, slice(fields.v[i], colon - fields.v[i]));
                push(&m.specs, colon + 1);
                break;
            }
        }
        if (m.roles.n != params.n || !graph_matches(&m, rule.graph)) continue;
        Binding result = {.name = rule.name, .operation = rule.operation, .roles = m.roles, .specs = m.specs};
        EACH(i, m.roles) {
            int idx = find(m.bound, m.roles.v[i]);
            if (idx < 0 || find(result.symbols, m.symbols.v[idx]) >= 0) break;
            push(&result.symbols, m.symbols.v[idx]);
        }
        if (result.symbols.n == params.n) return result;
    }
    return (Binding){0};
}
#define GLOBAL_INDEX "(i32 Add (i32 Mul ctaid.x ntid.x) tid.x)"
Str map_pointer(Body *b, Str operand) {
    Str spec = "(i64 Add base (i64 Shl (i64 ZExt " GLOBAL_INDEX ") 2))";
    MatchState m = {.b = b};
    push(&m.roles, "base");
    push(&m.specs, "float*");
    return term(&m, operand, read_term(&spec)) && m.symbols.n ? m.symbols.v[0] : NULL;
}
bool guarded_map(Body *body, Inst t, Str count, Str *active, Str *done) {
    Str spec = "(Ult " GLOBAL_INDEX " n)";
    MatchState m = {.b = body};
    push(&m.roles, "n");
    push(&m.specs, "unsigned");
    return test_branch(&m, t, read_term(&spec), active, done) && m.symbols.n && eq(m.symbols.v[0], count);
}
