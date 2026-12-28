#include "core.h"
#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <regex.h>
#include <stdarg.h>

// Each translation unit owns one arena. No pointers cross the reset boundary.
enum { PAGE_BYTES = 64 * 1024, INITIAL_ITEMS = 8 };
typedef struct Page {
    struct Page *next;
    size_t used, size;
    unsigned char bytes[];
} Page;
static _Thread_local Page *pages;
_Thread_local jmp_buf *on_error;
_Thread_local Str diagnostic;

void *alloc_bytes(size_t n) {
    const size_t align = 16;
    if (n > SIZE_MAX / 2) abort();
    n = (n + align - 1) & ~(align - 1);
    if (!pages || n > pages->size - pages->used) {
        size_t size = n > PAGE_BYTES ? n : PAGE_BYTES;
        Page *p = calloc(1, sizeof(Page) + size);
        if (!p) abort();
        p->size = size;
        p->next = pages;
        pages = p;
    }
    void *p = pages->bytes + pages->used;
    pages->used += n;
    return p;
}
void *grow(void *old, size_t *cap, size_t size) {
    if (*cap > SIZE_MAX / size / 2) abort();
    size_t n = *cap ? *cap * 2 : INITIAL_ITEMS;
    void *p = alloc_bytes(n * size);
    if (*cap) memcpy(p, old, *cap * size);
    *cap = n;
    return p;
}

Str slice(Str s, size_t n) {
    char *p = alloc_bytes(n + 1);
    memcpy(p, s, n);
    return p;
}
Str skip(Str s) {
    while (isspace((unsigned char)*s))
        s++;
    return s;
}
Str trim(Str s) {
    s = skip(s);
    size_t n = strlen(s);
    while (n && isspace((unsigned char)s[n - 1]))
        n--;
    return s[n] ? slice(s, n) : s;
}
static Str format_args(Str f, va_list ap) {
    if (!f) abort();
    va_list copy;
    va_copy(copy, ap);
    int size = vsnprintf(NULL, 0, f, copy);
    va_end(copy);
    if (size < 0) abort();
    char *s = alloc_bytes((size_t)size + 1);
    vsnprintf(s, size + 1, f, ap);
    return s;
}
Str fmt(Str f, ...) {
    va_list ap;
    va_start(ap, f);
    Str s = format_args(f, ap);
    va_end(ap);
    return s;
}
_Noreturn void fail(Str f, ...) {
    va_list ap;
    va_start(ap, f);
    diagnostic = format_args(f, ap);
    va_end(ap);
    if (on_error) longjmp(*on_error, 1);
    fprintf(stderr, "ftlc-cuda: %s\n", diagnostic);
    exit(1);
}
void append(Text *x, Str s) {
    size_t len = strlen(s);
    if (x->n + len >= x->cap) {
        x->cap = (x->n + len + 1) * 2;
        char *p = alloc_bytes(x->cap);
        if (x->n) memcpy(p, x->s, x->n);
        x->s = p;
    }
    memcpy(x->s + x->n, s, len + 1);
    x->n += len;
}
void addf(Text *x, Str f, ...) {
    va_list ap;
    va_start(ap, f);
    append(x, format_args(f, ap));
    va_end(ap);
}
void push(List *x, Str s) {
    APPEND((*x), s);
}
void line(List *x, Str f, ...) {
    va_list ap;
    va_start(ap, f);
    push(x, format_args(f, ap));
    va_end(ap);
}
void extend(List *x, List y) {
    EACH(i, y) push(x, y.v[i]);
}
Str join(List x, Str sep) {
    Text t = {0};
    EACH(i, x) {
        if (i) append(&t, sep);
        append(&t, x.v[i]);
    }
    return t.s ? t.s : "";
}
List split(Str text, Str sep) {
    List result = {0};
    for (;;) {
        Str end = strstr(text, sep);
        if (!end) {
            push(&result, text);
            return result;
        }
        push(&result, slice(text, end - text));
        text = end + strlen(sep);
    }
}
int find(List list, Str key) {
    EACH(i, list) if (eq(list.v[i], key)) return (int)i;
    return -1;
}
bool among(Str s, Str words) {
    size_t n = strlen(s);
    if (!n || strchr(s, ' ')) return false;
    for (Str p = words; (p = strstr(p, s)); p++)
        if ((p == words || p[-1] == ' ') && (!p[n] || p[n] == ' ')) return true;
    return false;
}
unsigned number(Str s) {
    if (!*s || strspn(s, "0123456789") != strlen(s)) fail("expected unsigned integer: %s", s);
    errno = 0;
    unsigned long n = strtoul(s, NULL, 10);
    if (errno || n > UINT_MAX) fail("out of range: %s", s);
    return n;
}

// Keep regexes local to the current source, including any identifier-specific patterns.
typedef struct Regex {
    struct Regex *next;
    Str pattern;
    regex_t re;
} Regex;
static _Thread_local Regex *patterns;
void reset_arena(void) {
    while (patterns) {
        regfree(&patterns->re);
        patterns = patterns->next;
    }
    while (pages) {
        Page *p = pages;
        pages = p->next;
        free(p);
    }
    diagnostic = NULL;
}
bool match(Str pattern, Str text, Match *m) {
    Regex *r = patterns;
    while (r && !eq(r->pattern, pattern))
        r = r->next;
    if (!r) {
        r = alloc_bytes(sizeof(Regex));
        r->pattern = pattern;
        if (regcomp(&r->re, pattern, REG_EXTENDED)) fail("invalid pattern: %s", pattern);
        r->next = patterns;
        patterns = r;
    }
    regmatch_t groups[COUNT(m->g)];
    int rc = regexec(&r->re, text, m ? COUNT(groups) : 0, groups, 0);
    if (rc == REG_NOMATCH) return false;
    if (rc) fail("pattern matching failed");
    if (m) {
        m->start = groups[0].rm_so;
        m->end = groups[0].rm_eo;
        m->rest = text + m->end;
        for (size_t i = 0; i < COUNT(groups); i++) {
            regmatch_t g = groups[i];
            m->g[i] = g.rm_so < 0 ? "" : slice(text + g.rm_so, g.rm_eo - g.rm_so);
        }
    }
    return true;
}
Str replace(Str pat, Str s, Str repl) {
    Match m;
    Text out = {0};
    while (match(pat, s, &m)) {
        if (m.start == m.end) fail("empty substitution");
        append(&out, slice(s, m.start));
        for (Str p = repl; *p; p++) {
            if (*p == '$' && isdigit((unsigned char)p[1])) append(&out, m.g[*++p - '0']);
            else append(&out, slice(p, 1));
        }
        s = m.rest;
    }
    if (!out.s) return s;
    append(&out, s);
    return out.s;
}
Str swap(Str s, Str a, Str b) {
    return strstr(s, a) ? join(split(s, a), b) : s;
}
Str read_text(Str path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) fail("cannot open %s: %s", path, strerror(errno));
    if (fseek(fp, 0, SEEK_END)) fail("cannot seek %s", path);
    long n = ftell(fp);
    rewind(fp);
    if (n < 0) fail("invalid size for %s", path);
    char *s = alloc_bytes((size_t)n + 1);
    size_t got = fread(s, 1, n, fp);
    if (fclose(fp) || got != (size_t)n || memchr(s, 0, n)) fail("invalid text: %s", path);
    return s;
}
void write_bytes(Str path, const void *p, size_t n) {
    FILE *fp = fopen(path, "wb");
    if (!fp) fail("cannot write %s", path);
    size_t got = fwrite(p, 1, n, fp);
    if (fclose(fp) || got != n) fail("failed to write %s", path);
}
void *begin_request(void) {
    while (patterns) {
        regfree(&patterns->re);
        patterns = patterns->next;
    }
    Page *previous = pages;
    pages = NULL;
    return previous;
}
void end_request(void *previous) {
    reset_arena();
    pages = previous;
}
