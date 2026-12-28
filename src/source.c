#include "core.h"
#include <ctype.h>

#define FORBIDDEN                                                                                                      \
    "\\b(__shared__|__device__|__constant__|__managed__|__global__|asm|__asm__|__syncthreads\\w*|__syncwarp|volatile|" \
    "static|extern|new|delete|ftlc_\\w+)\\b"
#define GRID "blockIdx|threadIdx|blockDim|gridDim"
#define SYNC "\\b__syncthreads\\s*\\(\\s*\\)\\s*;"
#define FIELD "(float|int|unsigned|uint32_t|int32_t)\\s+" ID "\\s*;\\s*"
static const char markers[] =
#include "markers.inc"
    ;

static Str clean(Str s) {
    if (starts(s, "\xef\xbb\xbf")) s += 3;
    s = swap(s, "\r\n", "\n");
    if (strstr(s, "\\\n")) fail("escaped newlines are unsupported");
    Text out = {0};
    for (Str p = s; *p;) {
        Str q = strpbrk(p, "/");
        if (!q) {
            append(&out, p);
            break;
        }
        append(&out, slice(p, q - p));
        if (q[1] == '*') {
            p = strstr(q + 2, "*/");
            if (!p) fail("unterminated comment");
            p += 2;
            append(&out, " ");
        } else if (q[1] == '/') {
            p = q + strcspn(q, "\n");
            append(&out, " ");
        } else {
            append(&out, "/");
            p = q + 1;
        }
    }
    List lines = split(out.s ? out.s : "", "\n");
    EACH(i, lines) if (strchr(lines.v[i], '#')) {
        if (!match("^\\s*#\\s*include[ \t]*<(stdint\\.h|cuda_runtime\\.h|cuda_fp16\\.h|cuda_bf16\\.h)>\\s*$",
                   lines.v[i], NULL))
            fail("unsupported preprocessing");
        lines.v[i] = "";
    }
    if (strchr(out.s ? out.s : "", '\\')) fail("unsupported escape");
    return join(lines, "\n");
}
static Str declarations(Str s, List *records, Module *mod) {
    Match m;
    List pre = {0};
    for (;;) {
        if (match("^\\s*struct\\s+(" ID ")\\s*\\{\\s*(" FIELD ")+\\}\\s*;", s, &m)) {
            Str name = m.g[1];
            if (find(*records, name) >= 0 || match(FORBIDDEN, m.g[0], NULL) || among(name, "__half __nv_bfloat16"))
                fail("invalid record %s", name);
            push(records, name);
            push(&pre, m.g[0]);
        } else if (match("^\\s*(template\\s*<\\s*(class|typename)\\s+" ID
                         "\\s*>\\s*)?__device__\\s+((__forceinline__|inline)\\s+)?(" ID "\\s+" ID
                         "\\s*\\([^()]*\\)\\s*\\{[^{}]*\\})",
                         s, &m)) {
            if (match(FORBIDDEN, m.g[5], NULL) || match("\\b(long|" GRID "|__half|__nv_bfloat16)\\b", m.g[5], NULL))
                fail("unsupported helper");
            line(&pre, "%s__attribute__((always_inline)) inline %s", m.g[1], m.g[5]);
        } else break;
        s = m.rest;
    }
    mod->preamble = join(pre, "\n");
    return s;
}
Param parameter(Str decl, size_t index, List records) {
    decl = trim(decl);
    Match m;
    if (!match("(" ID ")$", decl, &m) || !m.start ||
        (!isspace((unsigned char)decl[m.start - 1]) && decl[m.start - 1] != '*'))
        fail("expected named argument: %s", decl);
    Str name = m.g[1];
    if (starts(name, "ftlc_") || among(name, "threadIdx blockIdx blockDim gridDim"))
        fail("reserved parameter %s", name);
    Str base = swap(slice(decl, m.start), "*", " * ");
    base = trim(replace("\\s+", replace("\\b(const|__restrict__|__restrict)\\b", base, ""), " "));
    bool ptr = strlen(base) > 2 && eq(base + strlen(base) - 2, " *");
    if (ptr) base = slice(base, strlen(base) - 2);
    if (eq(base, "unsigned int") || eq(base, "uint32_t")) base = "unsigned";
    if (eq(base, "int32_t")) base = "int";
    Str kind = NULL;
    if (among(base, "unsigned int")) kind = "i32";
    else if (eq(base, "unsigned long long") || eq(base, "long long") || among(base, "int64_t uint64_t")) kind = "i64";
    else if (eq(base, "float")) kind = "f32";
    else if (eq(base, "double")) kind = "f64";
    else if (ptr && (find(records, base) >= 0 || among(base, "__half __nv_bfloat16"))) kind = "i64";
    else fail("unsupported parameter %s", decl);
    return (Param){name, decl, ptr ? "i64" : kind, fmt("p%zu", index), ptr ? fmt("%s*", base) : base, NULL, 0};
}
static void check_storage(Params args, Str body) {
    EACH(i, args) {
        Param p = args.v[i];
        bool half = eq(p.spec, "__half*");
        if (!half && !eq(p.spec, "__nv_bfloat16*")) continue;
        Str access = fmt("\\b%s\\s*\\[[^][;]+\\]", p.name);
        Str rest =
            replace(fmt("\\b%s\\s*\\(\\s*%s\\s*\\)", half ? "__half2float" : "__bfloat162float", access), body, "");
        rest = replace(
            fmt("%s\\s*=\\s*%s\\s*\\(([^();]+)\\)\\s*;", access, half ? "__float2half_rn" : "__float2bfloat16_rn"),
            rest, "$1;");
        if (match(fmt("\\b%s\\b", p.name), rest, NULL)) fail("16-bit storage requires explicit conversion intrinsics");
    }
    if (match("\\b(__half|__nv_bfloat16)\\b", body, NULL)) fail("16-bit types are storage pointers only");
}
static void parse_body(Kernel *k, Str body, List names) {
    Match m;
    bool shared = false;
    while (match("^\\s*__shared__\\s+(float|int|unsigned)\\s+(" ID ")\\s*\\[\\s*([1-9][0-9]*)\\s*\\]\\s*;", body, &m)) {
        Str name = m.g[2], type = m.g[1];
        unsigned count = number(m.g[3]);
        if (count > UINT32_MAX / 4 || find(names, name) >= 0 || starts(name, "ftlc_") ||
            match("^(" GRID ")$", name, NULL))
            fail("invalid shared array %s", name);
        push(&names, name);
        shared = true;
        Param p = {
            name,     fmt("volatile %s *%s", type, name), "i64", fmt("ftlc_tile_%s", name), fmt("%s*", type), "shared",
            count * 4};
        APPEND(k->args, p);
        body = m.rest;
    }
    if (shared) {
        if (match("\\b(atomic\\w+|sizeof)\\b", body, NULL)) fail("shared aliases and atomics unsupported");
        EACH(i, k->args) if (k->args.v[i].shared) {
            Str name = k->args.v[i].name;
            Str rest = replace(fmt("\\b%s\\s*\\[", name), body, "[");
            if (match(fmt("\\b%s\\b", name), rest, NULL) || match(fmt("&\\s*\\(?\\s*%s\\b", name), body, NULL))
                fail("invalid shared access");
        }
    }
    if (match(FORBIDDEN, shared ? replace(SYNC, body, "") : body, NULL) ||
        match("\\blong\\b", replace("\\blong\\s+long\\b", body, ""), NULL) || strpbrk(body, "\"'") ||
        strstr(body, "<<<") || strstr(body, ">>>"))
        fail("unsupported syntax in %s", k->name);
    if (shared) body = replace(SYNC, body, "ftlc_barrier(0);");
    Text out = {0};
    List used = {0};
    while (match("\\b(" GRID ")\\s*\\.\\s*([xyz])\\b", body, &m)) {
        Str base = eq(m.g[1], "blockIdx")    ? "ctaid"
                   : eq(m.g[1], "threadIdx") ? "tid"
                   : eq(m.g[1], "blockDim")  ? "ntid"
                                             : "nctaid";
        Str symbol = fmt("ftlc_%s_%s", base, m.g[2]);
        if (find(used, symbol) < 0) {
            push(&used, symbol);
            Param param = {symbol,     fmt("unsigned %s", symbol), "i32", symbol,
                           "unsigned", fmt("%s.%s", base, m.g[2]), 0};
            APPEND(k->args, param);
        }
        append(&out, slice(body, m.start));
        append(&out, symbol);
        body = m.rest;
    }
    append(&out, body);
    k->body = out.s;
    check_storage(k->args, k->body);
    if (match("\\b(" GRID ")\\b", k->body, NULL)) fail("invalid CUDA builtin");
}

Module parse_source(Str source) {
    Module mod = {0};
    List records = {0}, entries = {0};
    Str s = declarations(clean(source), &records, &mod);
    while (*skip(s)) {
        Match m;
        if (!match("^\\s*(extern\\s+\"C\"\\s+)?__global__\\s+void\\s+(" ID ")\\s*\\(([^()]*)\\)\\s*\\{", s, &m))
            fail("expected __global__ void kernel near %.40s", skip(s));
        Kernel k = {.name = m.g[2]};
        if (starts(k.name, "ftlc_") || eq(k.name, "main") || find(entries, k.name) >= 0)
            fail("reserved or duplicate entry %s", k.name);
        push(&entries, k.name);
        List names = {0};
        if (*skip(m.g[3])) {
            List args = split(m.g[3], ",");
            EACH(i, args) {
                Param p = parameter(args.v[i], i, records);
                if (find(names, p.name) >= 0) fail("duplicate parameter %s", p.name);
                push(&names, p.name);
                APPEND(k.args, p);
            }
        }
        int depth = 1;
        s = m.rest;
        while (*s && depth) {
            depth += (*s == '{') - (*s == '}');
            s++;
        }
        if (depth) fail("unterminated kernel %s", k.name);
        parse_body(&k, slice(m.rest, s - m.rest - 1), names);
        APPEND(mod, k);
    }
    if (!mod.n) fail("no CUDA kernels");
    return mod;
}

Str adapt(Module module) {
    Text code = {0}, calls = {0};
    addf(&code, "%s\n", markers);
    if (*module.preamble) addf(&code, "%s\n", module.preamble);
    EACH(i, module) {
        Kernel k = module.v[i];
        List decl = {0}, args = {0};
        EACH(j, k.args) {
            Param p = k.args.v[j];
            push(&decl, p.decl);
            Str spec =
                trim(replace("\\b(__restrict__|__restrict)\\b", slice(p.decl, strlen(p.decl) - strlen(p.name)), ""));
            if (strchr(spec, '*')) line(&args, "(%s)argv[%zu]", spec, j);
            else line(&args, "*(%s*)argv[%zu]", spec, j);
        }
        addf(&code, "extern \"C\" __attribute__((noinline)) void %s(%s) {\n%s\n}\n", k.name, join(decl, ", "), k.body);
        addf(&calls, "    %s(%s);\n", k.name, join(args, ", "));
    }
    addf(&code, "int main(int argc, char** argv) {\n%s    return argc;\n}\n", calls.s);
    return code.s;
}
