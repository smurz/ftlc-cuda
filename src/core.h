#pragma once
#include <setjmp.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef const char *Str;
typedef struct {
    Str *v;
    size_t n, cap;
} List;
typedef struct {
    char *s;
    size_t n, cap;
} Text;
typedef struct {
    Str g[16], rest;
    size_t start, end;
} Match;

#define COUNT(a) (sizeof(a) / sizeof(*(a)))
#define EACH(i, x) for (size_t i = 0; i < (x).n; i++)
#define LAST(x) ((x).v[(x).n - 1])
#define ID "[A-Za-z_]\\w*"
#define eq(a, b) (strcmp((a), (b)) == 0)
#define starts(a, b) (strncmp((a), (b), strlen(b)) == 0)
#define APPEND(x, val)                                                                                                 \
    do {                                                                                                               \
        if ((x).n == (x).cap) (x).v = grow((x).v, &(x).cap, sizeof(*(x).v));                                           \
        (x).v[(x).n++] = (val);                                                                                        \
    } while (0)
#define PRINTF(i, j) __attribute__((format(printf, i, j)))
_Noreturn void fail(Str format, ...) PRINTF(1, 2);
extern _Thread_local jmp_buf *on_error;
extern _Thread_local Str diagnostic;
void *alloc_bytes(size_t bytes);
void *grow(void *old, size_t *cap, size_t size);
void reset_arena(void);
Str slice(Str s, size_t n);
Str trim(Str s);
Str skip(Str s);
Str fmt(Str format, ...) PRINTF(1, 2);
void append(Text *out, Str s);
void addf(Text *out, Str format, ...) PRINTF(2, 3);
void line(List *lines, Str format, ...) PRINTF(2, 3);
void push(List *lines, Str s);
void extend(List *dst, List src);
Str join(List words, Str sep);
List split(Str text, Str sep);
int find(List list, Str key);
bool among(Str s, Str words);
bool match(Str regex, Str text, Match *match);
Str replace(Str regex, Str text, Str subst);
Str swap(Str s, Str a, Str b);
Str read_text(Str path);
void write_bytes(Str path, const void *ptr, size_t n);
unsigned number(Str s);

typedef struct {
    Str name, decl, kind, symbol, spec, builtin;
    unsigned shared;
} Param;
typedef struct {
    Param *v;
    size_t n, cap;
} Params;
typedef struct {
    Str name, body;
    Params args;
    List guards;
} Kernel;
typedef struct {
    Kernel *v;
    size_t n, cap;
    Str preamble;
} Module;
typedef struct {
    unsigned sparse_group, sparse_depth, stream_depth, soft_group, fragments, matrix_depth, matrix_unroll,
        vector_unroll;
} Tuning;
typedef struct {
    Str arch, ftlc, ptxas, nvcc, output, keep, cache, profile, backend_id, assembler_id, schedule_log;
    bool ptx, verbose, cooperative, plain, fallback, automatic, ptx_input, batch, worker, api;
    unsigned jobs, unroll;
    Tuning tune;
    List sources, guards, fusions;
} Options;
Param parameter(Str decl, size_t index, List records);
Module parse_source(Str source);
Str adapt(Module module);
Str guard_ptx(Str source, Options *options);
Str translate(Module module, Str ir, Options *options);
void *begin_request(void);
void end_request(void *previous);
