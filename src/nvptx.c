#include "core.h"

Str guard_ptx(Str source, Options *o) {
    Str text = replace("//[^\n]*", source, "");
    Str entry = strstr(text, ".entry"), open = strchr(text, '{'), close = strchr(text, '}');
    Match m;
    if (!entry || strstr(entry + 6, ".entry") || !open || !close || close < open || strchr(open + 1, '{') ||
        *skip(close + 1) || !o->guards.n || strstr(text, "ftlc_"))
        fail("expected a single flat PTX entry with guards");
    Str head = slice(text, open - text + 1);
    if (!match(fmt("(^|\n)\\s*\\.target\\s+%s\\s*(\n|$)", o->arch), head, NULL) ||
        !match("\\.visible\\s+\\.entry\\s+(\\w+)\\s*\\(([^()]*)\\)\\s*\\{$", head, &m))
        fail("invalid entry or target");
    Str name = m.g[1];
    List args = split(m.g[2], ","), params = {0}, types = {0};
    EACH(i, args) {
        if (!match("^\\.param\\s+\\.(u32|u64|f32|f64)\\s+(\\.ptr\\s+\\.align\\s+[0-9]+\\s+)?(\\w+)$", trim(args.v[i]),
                   &m))
            fail("unsupported PTX parameter");
        push(&params, m.g[3]);
        push(&types, m.g[1]);
    }
    List keys = {0}, kinds = {0}, out = {0}, guards = {0}, code = {0}, fast = {0}, folded = {0};
    push(&out, head);
    push(&out, ".reg .pred %ftlc_test;");
    EACH(i, o->guards) {
        Str key = o->guards.v[i];
        if (!starts(key, name) || key[strlen(name)] != '.') fail("expected ENTRY.index");
        unsigned pos = number(key + strlen(name) + 1);
        if (pos >= params.n || *types.v[pos] != 'u' || find(keys, params.v[pos]) >= 0)
            fail("invalid or duplicate guard %s", key);
        Str arg = params.v[pos], kind = types.v[pos], reg = fmt("%%ftlc_arg%u", pos);
        push(&keys, arg);
        push(&kinds, kind);
        line(&out, ".reg .%s %s;", kind, reg);
        line(&guards, "ld.param.%s %s, [%s];", kind, reg, arg);
        line(&guards, "setp.ne.%s %%ftlc_test, %s, 0;", kind, reg);
        push(&guards, "@%ftlc_test bra.uni ftlc_generic;");
    }
    List lines = split(slice(open + 1, close - open - 1), "\n");
    EACH(i, lines) {
        Str s = trim(lines.v[i]);
        if (!*s) continue;
        if (starts(s, ".reg ") && !code.n) {
            push(&out, s);
            continue;
        }
        if (*s == '.' || match("\\b(call|brx|bar|trap|exit)\\b", s, NULL) ||
            (!match("^\\$L__\\w+:$", s, NULL) && strchr(s, ';') != s + strlen(s) - 1))
            fail("unsupported PTX statement %s", s);
        push(&code, s);
        int idx = -1;
        if (match("^ld\\.param\\.([bu]32|[bu]64)\\s+(%\\w+),\\s*\\[(\\w+)\\];$", s, &m)) idx = find(keys, m.g[3]);
        if (idx >= 0 && eq(kinds.v[idx] + 1, m.g[1] + 1)) {
            if (find(folded, m.g[3]) < 0) push(&folded, m.g[3]);
            s = fmt("mov.%s %s, 0;", m.g[1], m.g[2]);
        } else
            EACH(j, keys) if (match(fmt("\\b%s\\b", keys.v[j]), s, NULL)) fail("unsupported use of guarded parameter");
        push(&fast, swap(s, "$L__", "$L__ftlc_"));
    }
    if (folded.n != keys.n || !code.n || !eq(LAST(code), "ret;")) fail("expected live guards and terminal return");
    extend(&out, guards);
    extend(&out, fast);
    push(&out, "ftlc_generic:");
    extend(&out, code);
    push(&out, "}");
    push(&out, "");
    return join(out, "\n");
}
