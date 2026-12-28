#pragma once
#include "schedules.h"

typedef struct {
    Kernel kernel;
    unsigned serial;
    size_t builtins;
    Str index, offset, stride, cursor, total;
    List head, active;
} Pipeline;
Str external_input(Pipeline *p, Str type, Str name);
Body fused_body(Pipeline *p, List code);
Str normalized(Pipeline *p, Str result, Options *opt);
