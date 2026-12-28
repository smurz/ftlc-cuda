#include "fusion.h"

// Build a new SSA graph. Reuse the same verifier, scalar emitter and optimizer.
static Str reserve(Pipeline *p) {
    return fmt("%%%u", p->serial++);
}
static Str assign(Pipeline *p, List *where, Str type, Str expression) {
    Str result = reserve(p);
    line(where, "%s:%s = %s", result, type, expression);
    return result;
}
static Str parameter_reg(Pipeline *p, Param a) {
    Str reg = assign(p, &p->head, a.kind, fmt("Arg #%zu", p->kernel.args.n));
    APPEND(p->kernel.args, a);
    return reg;
}
static Str builtin(Pipeline *p, Str id) {
    Str name = fmt("ftlc_%s", swap(id, ".", "_"));
    Param a = {name, fmt("unsigned %s", name), "i32", name, "unsigned", id, 0};
    return parameter_reg(p, a);
}
Str external_input(Pipeline *p, Str type, Str name) {
    return parameter_reg(p, parameter(fmt("%s %s", type, name), p->kernel.args.n - p->builtins, (List){0}));
}
static Str offset(Pipeline *p, List *where, Str idx) {
    Str wide = assign(p, where, "i64", fmt("ZExt %s", idx));
    return assign(p, where, "i64", fmt("Shl %s, 2", wide));
}
static void begin(Pipeline *p, bool reduce) {
    Str block = builtin(p, "ctaid.x");
    Str threads = builtin(p, "ntid.x");
    Str lane = builtin(p, "tid.x");
    Str blocks = reduce ? builtin(p, "nctaid.x") : NULL;
    p->builtins = p->kernel.args.n;
    Str start = assign(p, &p->head, "i32", fmt("Mul %s, %s", block, threads));
    p->index = assign(p, &p->head, "i32", fmt("Add %s, %s", start, lane));
    if (reduce) {
        p->stride = assign(p, &p->head, "i32", fmt("Mul %s, %s", blocks, threads));
        p->cursor = reserve(p);
        p->total = reserve(p);
    }
    p->offset = offset(p, &p->active, reduce ? p->cursor : p->index);
}
static Str indirect(Pipeline *p, Str label) {
    Str base = external_input(p, "unsigned*", label);
    Str ptr = assign(p, &p->active, "i64", fmt("Add %s, %s", base, p->offset));
    Str idx = assign(p, &p->active, "i64", fmt("Load.i32 %s", ptr));
    return assign(p, &p->active, "i64", fmt("Shl %s, 2", idx));
}
static Str load(Pipeline *p, Str base, Str index) {
    Str ptr = assign(p, &p->active, "i64", fmt("Add %s, %s", base, index));
    return assign(p, &p->active, "f32", fmt("Load.sf32 %s", ptr));
}
static Str resolve(List from, List to, Str x) {
    if (*x != '%') return x;
    int i = find(from, x);
    if (i < 0) fail("unbound operand in fused map");
    return to.v[i];
}

static Str map_stage(Pipeline *p, Body *b, Str previous, size_t stage) {
    Params args = b->kernel.args;
    size_t count = 0;
    EACH(i, args) {
        if (args.v[i].shared) fail("shared storage in map");
        if (!args.v[i].builtin) count++;
    }
    Str active, done;
    if (count < 2 || !eq(args.v[count - 1].spec, "unsigned") || b->n != 3 ||
        !guarded_map(b, LAST(b->v[0]), args.v[count - 1].symbol, &active, &done))
        fail("expected guarded FP32 map %s", b->kernel.name);
    Block *body = block(b, active), *exit = block(b, done);
    Inst t = LAST(*body);
    if (exit->n != 1 || !eq(LAST(*exit).op, "Ret") || body->n < 2 ||
        !(eq(t.op, "Ret") || (eq(t.op, "Br") && eq(t.args.v[0], done))))
        fail("expected one map exit");
    Inst store = body->v[body->n - 2];
    if (!eq(store.op, "Store.f32")) fail("expected one FP32 store");
    Str output = map_pointer(b, store.args.v[0]);
    if (!output) fail("nonlocal store in map");
    List sources = {0}, regs = {0}, keys = {0}, values = {0};
    Block ops = {0};
    for (unsigned pass = 0; pass < 2; pass++) {
        Block *src = pass ? body : &b->v[0];
        for (size_t i = 0; i + 1 + pass < src->n; i++) {
            Inst v = src->v[i];
            if (eq(v.op, "Arg") && eq(v.kind, "f32") && !pass) {
                push(&regs, v.result);
                push(&sources, argument(b, &v)->symbol);
                continue;
            }
            if (among(v.op, "Arg ZExt Shl Add Mul Ult Uge Ugt Ule")) continue;
            if (!eq(v.kind, "f32")) fail("illegal type in map");
            if (eq(v.op, "Load.sf32") && pass) {
                Str base = map_pointer(b, v.args.v[0]);
                if (!base || eq(base, output)) fail("nonlocal or in-place map");
                push(&regs, v.result);
                push(&sources, base);
            } else if (among(v.op, "FAdd FSub FMul FMin FMax FDiv FNeg FAbs") ||
                       (eq(v.op, "Call") && among(v.callee, "@ftlc_min_f32 @ftlc_max_f32 @ftlc_exp_f32")))
                APPEND(ops, v);
            else fail("unsupported map operation %s", v.op);
        }
    }
    bool loaded = false;
    for (size_t i = 0; i + 1 < count; i++) {
        Param a = args.v[i];
        bool read = find(sources, a.symbol) >= 0;
        if (!among(a.spec, "float float*")) fail("unexpected type in map");
        if (!i && previous && (!eq(a.spec, "float*") || !read)) fail("map must consume its first parameter");
        if (eq(a.symbol, output)) continue;
        Str v;
        if (read && eq(a.spec, "float*")) loaded = true;
        if (!i && previous) v = previous;
        else {
            v = external_input(p, a.spec, fmt("s%zu_%s", stage, a.name));
            if (read && eq(a.spec, "float*")) v = load(p, v, p->offset);
        }
        push(&keys, a.symbol);
        push(&values, v);
    }
    if (!loaded) fail("expected an independent map input");
    List mapped = {0};
    EACH(i, sources) {
        int idx = find(keys, sources.v[i]);
        if (idx < 0) fail("unknown parameter");
        push(&mapped, values.v[idx]);
    }
    EACH(i, ops) {
        Inst v = ops.v[i];
        List inputs = {0};
        EACH(j, v.args) push(&inputs, resolve(regs, mapped, v.args.v[j]));
        Str op = *v.callee ? fmt("Call %s", v.callee) : v.op;
        Str x = assign(p, &p->active, "f32", fmt("%s %s", op, join(inputs, ", ")));
        push(&regs, v.result);
        push(&mapped, x);
    }
    return resolve(regs, mapped, store.args.v[1]);
}
Body fused_body(Pipeline *p, List code) {
    List types = {0};
    EACH(i, p->kernel.args) push(&types, p->kernel.args.v[i].kind);
    return parse_ir(p->kernel,
                    fmt("func %s(%s) -> void {\n%s\n}\n", p->kernel.name, join(types, ", "), join(code, "\n")));
}
static Str finish(Pipeline *p, Str result, bool scatter, Options *opt) {
    Str address = scatter ? indirect(p, "write_index") : p->offset;
    Str out = external_input(p, "float*", "dst");
    Str count = external_input(p, "unsigned", "n");
    Str live = assign(p, &p->head, "i32", fmt("Ult %s, %s", p->index, count));
    List code = {0};
    push(&code, "b0:");
    extend(&code, p->head);
    line(&code, "CondBr %s, b1, b2", live);
    push(&code, "b1:");
    if (p->stride) {
        Str total = assign(p, &p->active, "f32", fmt("FAdd %s, %s", p->total, result));
        Str step = assign(p, &p->active, "i32", fmt("Add %s, %s", p->cursor, p->stride));
        Str again = assign(p, &p->active, "i32", fmt("Ult %s, %s", step, count));
        line(&code, "%s:i32 = Phi [b0: %s], [b1: %s]", p->cursor, p->index, step);
        line(&code, "%s:f32 = Phi [b0: 0], [b1: %s]", p->total, total);
        extend(&code, p->active);
        line(&code, "CondBr %s, b1, b2", again);
        push(&code, "b2:");
        result = assign(p, &code, "f32", fmt("Phi [b0: 0], [b1: %s]", total));
        address = offset(p, &code, p->index);
    } else extend(&code, p->active);
    Str ptr = assign(p, &code, "i64", fmt("Add %s, %s", out, address));
    line(&code, "Store.f32 %s, %s", ptr, result);
    if (!p->stride) {
        push(&code, "Br b2");
        push(&code, "b2:");
    }
    push(&code, "Ret");
    Body b = fused_body(p, code);
    return lower(&b, opt, true, NULL);
}
static bool matches(Body *b, Str name) {
    Binding rule = recognize(b, name);
    if (!rule.name) return false;
    EACH(i, rule.symbols) if (!eq(rule.symbols.v[i], fmt("p%zu", i))) return false;
    return true;
}
Str fusion(Module mod, Body *bodies, Str request, Options *opt, List *entries) {
    Str sep = strchr(request, '=');
    if (!sep) fail("invalid fusion request");
    Str name = slice(request, sep - request);
    List stages = split(sep + 1, ",");
    if (!match("^" ID "$", name, NULL) || starts(name, "ftlc_") || eq(name, "main") || find(*entries, name) >= 0 ||
        stages.n < 2)
        fail("invalid or duplicate fusion request");
    EACH(i, stages) {
        int idx = find(*entries, stages.v[i]);
        if (idx < 0 || (size_t)idx >= mod.n) fail("unknown fusion stage %s", stages.v[i]);
    }
    push(entries, name);
    Body *last = &bodies[find(*entries, LAST(stages))];
    bool reduce = matches(last, "strided_sum"), scatter = matches(last, "scatter"),
         soft = matches(last, "normalize_exp");
    if (reduce || scatter || soft) stages.n--;
    Pipeline p = {.kernel = {.name = name}};
    begin(&p, reduce);
    Str result = NULL;
    EACH(i, stages) {
        Body *b = &bodies[find(*entries, stages.v[i])];
        if (!i && matches(b, "gather")) {
            Str x = external_input(&p, "float*", "src");
            result = load(&p, x, indirect(&p, "read_index"));
        } else result = map_stage(&p, b, result, i);
    }
    return soft ? normalized(&p, result, opt) : finish(&p, result, scatter, opt);
}
