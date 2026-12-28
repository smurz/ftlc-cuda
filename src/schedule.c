#include "schedules.h"
#include <ctype.h>

void evaluate_map(List *out, MapCode *map, Str index, Str dst, Str predicate) {
    line(out, "%smov.u32 %s, %s;", predicate, map->index, index);
    EACH(i, map->ops) line(out, "%s%s", predicate, map->ops.v[i]);
    line(out, "%smov.f32 %s, %s;", predicate, dst, map->result);
}
static int compare(const void *a, const void *b) {
    return strcmp(*(const Str *)a, *(const Str *)b);
}
static List registers(List code) {
    List names = {0}, out = {0};
    EACH(i, code) {
        for (Str p = code.v[i]; (p = strchr(p, '%')); p++) {
            if (!p[1] || !strchr("aufp", p[1]) || p[2] != '_') continue;
            Str q = p + 3;
            while (isalnum((unsigned char)*q) || *q == '_')
                q++;
            Str name = slice(p, q - p);
            if (find(names, name) < 0) push(&names, name);
        }
    }
    qsort(names.v, names.n, sizeof(Str), compare);
    EACH(i, names) {
        char kind = names.v[i][1];
        Str type = kind == 'a' ? "u64" : kind == 'u' ? "u32" : kind == 'p' ? "pred" : "f32";
        line(&out, ".reg .%s %s;", type, names.v[i]);
    }
    extend(&out, code);
    return out;
}

List scheduled_path(Binding b, List parts, List fallback) {
    List code = {0};
    bool shared = parts.n && starts(parts.v[0], ".shared");
    if (shared) push(&code, parts.v[0]);
    EACH(i, b.roles) {
        bool pointer = strchr(b.specs.v[i], '*') != NULL;
        line(&code, "ld.param.%s %%%c_%s, [%s];", pointer ? "u64" : "u32", pointer ? 'a' : 'u', b.roles.v[i],
             b.symbols.v[i]);
    }
    // Unsupported grid dimensions dispatch to the original scalar control flow.
    for (Str axis = among(b.name, "transpose matmul") ? "z" : "yz"; *axis; axis++) {
        for (int dim = 0; dim < 2; dim++) {
            line(&code, "mov.u32 %%u_axis, %%%s.%c;", dim ? "nctaid" : "ntid", *axis);
            push(&code, "setp.ne.u32 %p_bad, %u_axis, 1;");
            push(&code, "@%p_bad bra.uni ftlc_scalar;");
        }
    }
    push(&code, "mov.u32 %u_block, %ctaid.x;");
    push(&code, "mov.u32 %u_blocks, %nctaid.x;");
    push(&code, "mov.u32 %u_threads, %ntid.x;");
    push(&code, "mov.u32 %u_thread, %tid.x;");
    for (size_t i = shared; i < parts.n; i++)
        push(&code, parts.v[i]);
    push(&code, "ftlc_scalar:");
    extend(&code, fallback);
    return registers(code);
}
List schedule(Binding b, Tuning t) {
    List parts = {0};
    Str key = b.name;
    if (eq(key, "histogram")) histogram(&parts);
    else if (eq(key, "transpose")) transpose(&parts);
    else if (eq(key, "inclusive_scan")) inclusive_scan(&parts);
    else if (eq(key, "reverse_tile")) reverse_tile(&parts);
    else if (eq(key, "sparse_dot"))
        sparse_dot(&parts, t.sparse_group ? t.sparse_group : SPARSE_GROUP, t.sparse_depth ? t.sparse_depth : PREFETCH);
    else if (eq(key, "strided_sum")) strided_sum(&parts, t.stream_depth ? t.stream_depth : STREAM_DEPTH);
    else if (eq(key, "matmul")) matmul(&parts, t.matrix_depth ? t.matrix_depth : DEPTH);
    else if (eq(key, "matvec")) matvec(&parts, t.fragments ? t.fragments : MV_FRAGMENTS);
    else if (eq(key, "normalize_exp")) normalize_exp(&parts, t.soft_group ? t.soft_group : DENSE_GROUP, NULL);
    else if (starts(key, "column_")) column(&parts, b.operation);
    else {
        Str op = key;
        if (eq(key, "row_norm")) op = "norm";
        if (eq(key, "row_max")) op = "max";
        if (eq(key, "row_dot")) op = "dot";
        if (eq(key, "row_l1")) op = "abs_sum";
        if (eq(key, "row_max_abs")) op = "abs_max";
        if (eq(key, "row_distance2")) op = "distance";
        dense_row(&parts, op);
    }
    return scheduled_path(b, parts, (List){0});
}
