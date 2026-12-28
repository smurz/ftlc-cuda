#include "ir.h"
#include <ctype.h>

typedef struct {
    Str key, extended, recipe;
    unsigned definitions;
} Register;
typedef struct {
    Register *v;
    size_t n, cap;
} Registers;
static Register *get(Registers *r, Str name) {
    EACH(i, *r) if (eq(r->v[i].key, name)) return &r->v[i];
    Register v = {.key = name};
    APPEND(*r, v);
    return &LAST(*r);
}
List optimize(List code) {
    Registers regs = {0};
    List out = {0};
    EACH(i, code) {
        Str p = code.v[i];
        if (*p == '@') p = skip(p + strcspn(p, " "));
        p += strcspn(p, " ");
        if (starts(p, " %v") && isdigit((unsigned char)p[3])) {
            size_t n = strspn(p + 3, "0123456789");
            if (p[n + 3] == ',' || p[n + 3] == ';') get(&regs, slice(p + 1, n + 2))->definitions++;
        }
    }
    Str redundant = NULL;
    EACH(i, code) {
        Str s = code.v[i];
        Match m;
        if (starts(s, "cvt.u64.u32 ") && match("^cvt\\.u64\\.u32 (%v[0-9]+), (%v[0-9]+);$", s, &m)) {
            if (get(&regs, m.g[1])->definitions == 1 && get(&regs, m.g[2])->definitions == 1)
                get(&regs, m.g[1])->extended = m.g[2];
        } else if (starts(s, "shl.b64 ") && match("^shl\\.b64 (%v[0-9]+), (%v[0-9]+), ([0-9]+);$", s, &m)) {
            Str src = get(&regs, m.g[2])->extended;
            unsigned shift = number(m.g[3]);
            if (src && shift < 32) s = fmt("mul.wide.u32 %s, %s, %u;", m.g[1], src, 1u << shift);
        } else if ((starts(s, "and.b32 ") || starts(s, "shr.u32 ")) &&
                   match("^(and\\.b32|shr\\.u32) (%v[0-9]+), (%v[0-9]+), [0-9]+;$", s, &m)) {
            Register src = *get(&regs, m.g[3]);
            Register *dst = get(&regs, m.g[2]);
            if (src.definitions == 1 && dst->definitions == 1 && !src.recipe) {
                dst->recipe = s;
                continue;
            }
        }
        // Only delay masks computed from single-assignment sources.
        List seen = {0};
        for (Str p = s; (p = strstr(p, "%v")); p += 2) {
            size_t n = strspn(p + 2, "0123456789");
            if (!n) continue;
            Str recipe = get(&regs, slice(p, n + 2))->recipe;
            if (recipe && find(seen, recipe) < 0) {
                push(&seen, recipe);
                push(&out, recipe);
                redundant = NULL;
            }
        }
        if (!redundant || !eq(s, redundant)) push(&out, s);
        redundant = starts(s, "selp.u32 ") && match("^selp\\.u32 (%v[0-9]+), 1, 0, %cond;$", s, &m)
                        ? fmt("setp.ne.u32 %%cond, %s, 0;", m.g[1])
                        : NULL;
    }
    return out;
}
List stream_output(Body *b, List code, bool ada) {
    List visited = {0};
    bool cycle = false;
    EACH(i, *b) {
        Block p = b->v[i];
        EACH(j, p.predecessors) if (find(visited, p.predecessors.v[j]) < 0) cycle = true;
        push(&visited, p.name);
    }
    if (cycle && !ada) return code;
    size_t reads = 0, writes = 0;
    bool conditional = false;
    EACH(i, code) {
        Str s = code.v[i];
        if (cycle) code.v[i] = swap(swap(s, "mul.rn.f32 ", "mul.f32 "), "add.rn.f32 ", "add.f32 ");
        if (starts(s, "ld.global.")) reads++;
        if (starts(s, "st.global.")) writes++;
        if (reads == 1 && starts(s, "setp.") && strstr(s, ".f32 ")) conditional = true;
    }
    if (reads < 2 || writes != 1) return code;
    List out = {0};
    push(&out, ".reg .b64 %stream_policy;");
    size_t current = 0;
    EACH(i, code) {
        Str s = code.v[i];
        bool hinted = starts(s, "st.global.");
        if (starts(s, "ld.global.")) {
            hinted = (ada && current + 2 < reads) || (!current && conditional);
            current++;
        }
        if (hinted) {
            Str space = strchr(s, ' ');
            line(&out, "%s %s, %%stream_policy;", swap(slice(s, space - s), ".global.", ".global.L2::cache_hint."),
                 slice(space + 1, strlen(space + 1) - 1));
        } else push(&out, s);
        if (!i) push(&out, "createpolicy.fractional.L2::evict_first.b64 %stream_policy, 1.0;");
    }
    return out;
}
