#include "driver.h"
#include <ctype.h>

// The driver accepts two closed schemas: a path pair and a tuning profile.
static bool consume(Str *s, char c) {
    *s = skip(*s);
    if (**s != c) return false;
    (*s)++;
    return true;
}
static void expect(Str *s, char c) {
    if (!consume(s, c)) fail("invalid JSON: expected %c", c);
}
static unsigned hex4(Str *s) {
    unsigned v = 0;
    for (int i = 0; i < 4; i++) {
        unsigned char c = *(*s)++;
        if (!isxdigit(c)) fail("invalid Unicode escape");
        v = v * 16 + (isdigit(c) ? c - '0' : tolower(c) - 'a' + 10);
    }
    return v;
}
static Str string(Str *s) {
    expect(s, '"');
    Text out = {0};
    while (**s != '"') {
        unsigned char ch = *(*s)++;
        if (ch < 32) fail("control character or unterminated JSON string");
        if (ch != '\\') {
            append(&out, slice(*s - 1, 1));
            continue;
        }
        ch = *(*s)++;
        if (ch == 'u') {
            unsigned c = hex4(s);
            if (c >= 0xd800 && c <= 0xdbff) {
                if (!starts(*s, "\\u")) fail("missing surrogate");
                *s += 2;
                unsigned pair = hex4(s);
                if (pair < 0xdc00 || pair > 0xdfff) fail("invalid surrogate");
                c = 0x10000 + ((c - 0xd800) << 10) + (pair - 0xdc00);
            }
            if (!c || (c >= 0xdc00 && c <= 0xdfff)) fail("invalid character");
            if (c < 128) addf(&out, "%c", c);
            else {
                if (c < 0x800) addf(&out, "%c", 0xc0 | (c >> 6));
                else {
                    if (c < 0x10000) addf(&out, "%c", 0xe0 | (c >> 12));
                    else addf(&out, "%c%c", 0xf0 | (c >> 18), 0x80 | ((c >> 12) & 63));
                    addf(&out, "%c", 0x80 | ((c >> 6) & 63));
                }
                addf(&out, "%c", 0x80 | (c & 63));
            }
        } else {
            Str keys = "\"\\/bfnrt", p = strchr(keys, ch);
            if (!ch || !p) fail("invalid escape");
            append(&out, slice("\"\\/\b\f\n\r\t" + (p - keys), 1));
        }
    }
    (*s)++;
    return out.s ? out.s : "";
}
Str quoted(Str text) {
    Text out = {0};
    append(&out, "\"");
    for (Str p = text; *p; p++) {
        if (*p == '"' || *p == '\\') append(&out, "\\");
        if ((unsigned char)*p < 32) addf(&out, "\\u%04x", (unsigned char)*p);
        else append(&out, slice(p, 1));
    }
    append(&out, "\"");
    return out.s;
}
bool request_paths(Str s, Str *src, Str *dest) {
    expect(&s, '[');
    *src = string(&s);
    expect(&s, ',');
    *dest = string(&s);
    expect(&s, ']');
    return **src && **dest && !*skip(s);
}
typedef struct {
    Str rule, field, allowed;
    size_t offset;
} Option;
#define SETTING(rule, key, values, member) {rule, key, values, offsetof(Tuning, member)}
static const Option supported[] = {
    SETTING("sparse_dot", "group", "8 16 32", sparse_group), SETTING("sparse_dot", "depth", "4 6 8 10", sparse_depth),
    SETTING("normalize_exp", "group", "4 8 16", soft_group), SETTING("matvec", "fragments", "2 3 4", fragments),
    SETTING("matvec", "unroll", "8 16 32", vector_unroll),   SETTING("matmul", "depth", "4 8 16", matrix_depth),
    SETTING("matmul", "unroll", "8 16 32", matrix_unroll),   SETTING("strided_sum", "depth", "8 16 32", stream_depth)};
static Str key(Str *s, List *seen) {
    Str name = string(s);
    if (find(*seen, name) >= 0) fail("duplicate profile key %s", name);
    push(seen, name);
    expect(s, ':');
    return name;
}
static void schedules(Str *s, Tuning *t) {
    List rules = {0};
    expect(s, '{');
    if (consume(s, '}')) return;
    do {
        Str rule = key(s, &rules);
        List keys = {0};
        expect(s, '{');
        do {
            Str field = key(s, &keys);
            *s = skip(*s);
            size_t n = strspn(*s, "0123456789");
            Str digits = slice(*s, n);
            *s += n;
            unsigned *dest = NULL;
            for (size_t i = 0; i < COUNT(supported); i++) {
                Option opt = supported[i];
                if (eq(rule, opt.rule) && eq(field, opt.field) && among(digits, opt.allowed))
                    dest = (unsigned *)((char *)t + opt.offset);
            }
            if (!dest) fail("unsupported tuning option %s.%s", rule, field);
            *dest = number(digits);
        } while (consume(s, ','));
        expect(s, '}');
    } while (consume(s, ','));
    expect(s, '}');
}
void read_profile(Options *opt) {
    Str s = read_text(opt->profile);
    List seen = {0};
    expect(&s, '{');
    do {
        Str name = key(&s, &seen);
        if (eq(name, "arch")) {
            Str arch = string(&s);
            if (!eq(arch, opt->arch)) fail("profile architecture mismatch");
        } else if (eq(name, "schedules")) schedules(&s, &opt->tune);
        else fail("unknown profile key %s", name);
    } while (consume(&s, ','));
    expect(&s, '}');
    if (*skip(s) || seen.n != 2) fail("incomplete or invalid profile");
}
