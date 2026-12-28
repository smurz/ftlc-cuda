#pragma once
#include "core.h"

typedef struct {
    Str result, kind, op, callee, shared;
    List args;
} Inst;
typedef struct {
    Inst *v;
    size_t n, cap;
    Str name;
    List predecessors;
} Block;
typedef struct {
    Str from, to, dst, kind, operand;
} Move;
typedef struct {
    Block *v;
    size_t n, cap;
    Kernel kernel;
    struct {
        Move *v;
        size_t n, cap;
    } moves;
    List scratch, types;
    unsigned labels;
} Body;

Body parse_ir(Kernel kernel, Str ir);
Block *block(Body *body, Str name);
Inst *lookup(Body *body, Str operand);
Param *argument(Body *body, Inst *inst);
Str width(Str kind);
Str value(Body *body, Str operand, Str kind);
void reg(Body *body, Str name, Str type);
void emit(Body *body, Block *src, Inst *inst, List *out);
void edge(Body *body, Str src, Str dest, Str guard, List *out);
void intrinsic(Body *body, Inst *inst, Str dst, List *out);
void emit_block(Body *body, Block *src, unsigned factor, List *out);
List optimize(List code);
List stream_output(Body *body, List code, bool ada);
Str render(Body *body, List code);
Str fusion(Module module, Body *bodies, Str request, Options *opt, List *entries);
typedef struct {
    Str name, operation;
    List roles, symbols, specs;
} Binding;
Binding recognize(Body *body, Str special);
List schedule(Binding binding, Tuning tuning);
Str lower(Body *b, Options *opt, bool fused, List *schedules);
Str map_pointer(Body *body, Str operand);
bool guarded_map(Body *body, Inst term, Str count, Str *active, Str *done);
