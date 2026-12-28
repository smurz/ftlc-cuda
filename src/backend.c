#include "ir.h"

Str render(Body *b, List code) {
    List params = {0}, body = {0};
    Kernel k = b->kernel;
    EACH(i, k.args) {
        Param a = k.args.v[i];
        if (!a.builtin) line(&params, ".param .%s %s", width(a.kind), a.symbol);
        if (a.shared) line(&body, ".shared .align 4 .b8 %s[%u];", a.symbol, a.shared);
    }
    push(&body, ".reg .pred %cond;");
    EACH(i, *b) EACH(j, b->v[i]) {
        Inst v = b->v[i].v[j];
        if (*v.result) line(&body, ".reg .%s %%v%s;", width(v.kind), v.result + 1);
    }
    EACH(i, b->scratch) line(&body, ".reg .%s %s;", b->types.v[i], b->scratch.v[i]);
    extend(&body, code);
    return fmt(".visible .entry %s(%s)\n{\n    %s\n}", k.name, join(params, ", "), join(body, "\n    "));
}
static List specialize(Kernel k, List code) {
    List out = {0}, folded = {0};
    EACH(i, k.guards) {
        Str symbol = k.guards.v[i];
        Str type = width(k.args.v[number(symbol + 1)].kind);
        line(&out, ".reg .%s %%check_%s;", type, symbol);
        line(&out, "ld.param.%s %%check_%s, [%s];", type, symbol, symbol);
        line(&out, "setp.ne.%s %%cond, %%check_%s, 0;", type, symbol);
        push(&out, "@%cond bra.uni generic;");
    }
    EACH(i, code) {
        Str s = code.v[i];
        Match m;
        if (starts(s, "ld.param.") && match("^ld\\.param\\.(\\w+) (%v[0-9]+), \\[(p[0-9]+)\\];$", s, &m) &&
            find(k.guards, m.g[3]) >= 0) {
            s = fmt("mov.%s %s, 0;", m.g[1], m.g[2]);
            if (find(folded, m.g[3]) < 0) push(&folded, m.g[3]);
        }
        if (starts(s, "b") || strstr(s, "bra ")) s = replace("\\bb([0-9]+)([:;])", s, "fast_b$1$2");
        push(&out, s);
    }
    if (folded.n != k.guards.n) fail("cannot specialize an unused parameter");
    push(&out, "generic:");
    extend(&out, code);
    return out;
}
static void select_guards(Module mod, Options *opt) {
    List keys = opt->guards;
    if (opt->automatic) EACH(i, mod) {
            Kernel k = mod.v[i];
            EACH(j, k.args) {
                Param a = k.args.v[j];
                if (!a.builtin && *a.kind == 'i' && match(fmt("\\bif\\s*\\(\\s*!?\\s*%s\\s*\\)", a.name), k.body, NULL))
                    line(&keys, "%s.%s", k.name, a.name);
            }
        }
    EACH(n, keys) {
        bool found = false;
        EACH(i, mod) {
            Kernel *k = &mod.v[i];
            EACH(j, k->args) {
                Param a = k->args.v[j];
                if (a.builtin || !eq(keys.v[n], fmt("%s.%s", k->name, a.name))) continue;
                if (*a.kind != 'i' || find(k->guards, a.symbol) >= 0) fail("invalid or duplicate guard %s", keys.v[n]);
                push(&k->guards, a.symbol);
                found = true;
            }
        }
        if (!found) fail("unknown kernel parameter %s", keys.v[n]);
    }
    if (keys.n && opt->verbose) fprintf(stderr, "guarded parameters %s\n", join(keys, ", "));
}
static unsigned unroll(Options *opt, Str rule) {
    if (opt->unroll) return opt->unroll;
    Tuning t = opt->tune;
    if (eq(rule, "matmul") && t.matrix_unroll) return t.matrix_unroll;
    if (eq(rule, "matvec") && t.vector_unroll) return t.vector_unroll;
    if (starts(rule, "column_")) return 1;
    // Ada retains a short scalar fallback for rows and a wider matrix loop.
    if (eq(opt->arch, "sm_89") && (starts(rule, "row_") || among(rule, "sparse_dot normalize_exp"))) return 4;
    return 32;
}
Str lower(Body *b, Options *opt, bool fused, List *schedules) {
    List code = {0};
    Binding binding = {0};
    if (!fused && opt->cooperative && !b->kernel.guards.n) binding = recognize(b, NULL);
    unsigned factor = opt->plain ? 1 : unroll(opt, binding.name ? binding.name : "");
    EACH(i, *b) emit_block(b, &b->v[i], factor, &code);
    if (!opt->plain) code = optimize(code);
    if (b->kernel.guards.n) code = specialize(b->kernel, code);
    else if (binding.name) {
        List fast = schedule(binding, opt->tune);
        extend(&fast, code);
        code = fast;
        line(schedules, "cooperative schedule %s -> %s", b->kernel.name, binding.name);
    } else if (opt->cooperative) code = stream_output(b, code, fused && eq(opt->arch, "sm_89"));
    return render(b, code);
}
Str translate(Module mod, Str ir, Options *opt) {
    select_guards(mod, opt);
    List parts = {0}, names = {0}, schedules = {0};
    line(&parts, ".version %s", eq(opt->arch, "sm_120") ? "8.7" : "7.8");
    line(&parts, ".target %s", opt->arch);
    push(&parts, ".address_size 64");
    Body *bodies = alloc_bytes(mod.n * sizeof(Body));
    EACH(i, mod) {
        push(&names, mod.v[i].name);
        bodies[i] = parse_ir(mod.v[i], ir);
        push(&parts, lower(&bodies[i], opt, false, &schedules));
    }
    EACH(i, opt->fusions) push(&parts, fusion(mod, bodies, opt->fusions.v[i], opt, &names));
    if (opt->cooperative) {
        Text info = {0};
        addf(&info, "cooperative entries %zu\n", schedules.n);
        EACH(i, schedules) addf(&info, "%s\n", schedules.v[i]);
        opt->schedule_log = info.s;
    }
    push(&parts, "");
    return join(parts, "\n");
}
