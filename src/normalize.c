#include "fusion.h"

// Wide rows and incomplete warps evaluate the prefix on each of the original passes.
static List scalar(MapCode *map) {
    List code = {0};
    push(&code, "mov.u32 %u_tid, %tid.x;");
    push(&code, "mov.u32 %u_cta, %ctaid.x;");
    push(&code, "mov.u32 %u_size, %ntid.x;");
    push(&code, "mad.lo.u32 %u_row, %u_cta, %u_size, %u_tid;");
    push(&code, "setp.ge.u32 %p_exit, %u_row, %u_rows;");
    push(&code, "@%p_exit ret;");
    push(&code, "setp.eq.u32 %p_exit, %u_width, 0;");
    push(&code, "@%p_exit ret;");
    push(&code, "mul.lo.u32 %u_start, %u_row, %u_width;");
    push(&code, "mov.f32 %f_high, 0fFF800000;");
    push(&code, "mov.f32 %f_total, 0f00000000;");
    Str stages[] = {"maximum", "total", "store"};
    for (size_t i = 0; i < COUNT(stages); i++) {
        push(&code, "mov.u32 %u_col, 0;");
        line(&code, "map_%s:", stages[i]);
        push(&code, "add.u32 %u_index, %u_start, %u_col;");
        evaluate_map(&code, map, "%u_index", "%f_item", "");
        if (!i) push(&code, "max.f32 %f_high, %f_high, %f_item;");
        else {
            push(&code, "sub.rn.f32 %f_diff, %f_item, %f_high;");
            push(&code, "mul.rn.f32 %f_log, %f_diff, 0f3fb8aa3b;");
            push(&code, "ex2.approx.ftz.f32 %f_term, %f_log;");
            if (i == 1) push(&code, "add.rn.f32 %f_total, %f_total, %f_term;");
            else {
                push(&code, "div.rn.f32 %f_prob, %f_term, %f_total;");
                push(&code, "mad.wide.u32 %a_dest, %u_index, 4, %a_output;");
                push(&code, "st.global.f32 [%a_dest], %f_prob;");
            }
        }
        push(&code, "add.u32 %u_col, %u_col, 1;");
        push(&code, "setp.lt.u32 %p_more, %u_col, %u_width;");
        line(&code, "@%%p_more bra map_%s;", stages[i]);
    }
    push(&code, "ret;");
    return code;
}
Str normalized(Pipeline *p, Str result, Options *opt) {
    size_t args = p->head.n;
    Binding binding = {.name = "normalize_exp"};
    Str labels[] = {"output", "rows", "width"};
    for (size_t i = 0; i < COUNT(labels); i++) {
        Str type = i ? "unsigned" : "float*";
        external_input(p, type, labels[i]);
        push(&binding.roles, labels[i]);
        push(&binding.specs, type);
        push(&binding.symbols, LAST(p->kernel.args).symbol);
    }
    List all = {0}, params = {0}, parts = {0};
    push(&all, "b0:");
    extend(&all, p->head);
    extend(&all, p->active);
    push(&all, "Ret");
    Body b = fused_body(p, all);
    Block *head = b.v;
    MapCode map = {.index = value(&b, p->index, "i32"), .result = value(&b, result, "f32")};
    EACH(i, p->active) emit(&b, head, &head->v[p->head.n + i], &map.ops);
    for (size_t i = 0; i < args; i++) {
        Param *a = argument(&b, &head->v[i]);
        if (a && !a->builtin) emit(&b, head, &head->v[i], &params);
    }
    if (opt->cooperative) normalize_exp(&parts, opt->tune.soft_group ? opt->tune.soft_group : DENSE_GROUP, &map);
    else push(&parts, "bra.uni ftlc_scalar;");
    extend(&params, scheduled_path(binding, parts, scalar(&map)));
    return render(&b, params);
}
