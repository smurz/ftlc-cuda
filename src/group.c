#include "driver.h"
#ifdef FTLC_PTX_API
#include <sys/stat.h>

// Bound the shared arena and the quadratic name checks. Larger batches stay independent.
enum { MAX_FILES = 32, MAX_SOURCE_BYTES = 256 * 1024 };

static bool fits(Job *jobs, size_t count) {
    if (count < 2 || count > MAX_FILES) return false;
    size_t remaining = MAX_SOURCE_BYTES;
    for (size_t i = 0; i < count; i++) {
        struct stat st;
        if (stat(jobs[i].src, &st) || !S_ISREG(st.st_mode) || (uintmax_t)st.st_size > remaining) return false;
        remaining -= st.st_size;
    }
    return true;
}

// A helper, a type declaration or even a possible use of an entry in another
// file keeps the declaring module isolated. No symbols are renamed or linked.
static bool independent(Job *jobs, size_t count, size_t index) {
    Module mod = jobs[index].module;
    if (*mod.preamble) return false;
    EACH(k, mod) {
        for (size_t j = 0; j < count; j++) {
            if (j != index && strstr(jobs[j].source, mod.v[k].name)) return false;
        }
    }
    return true;
}

void group_frontend(Options *o, Job *jobs, Str tool, Str root) {
    if (!fits(jobs, o->sources.n)) return;
    Module combined = {.preamble = ""};
    Job *members[MAX_FILES];
    size_t count = 0;
    EACH(i, o->sources) {
        Job *j = &jobs[i];
        if (!j->source) j->source = read_text(j->src);
        j->module = parse_source(j->source);
    }
    EACH(i, o->sources) {
        if (!independent(jobs, o->sources.n, i)) continue;
        members[count++] = &jobs[i];
        Module mod = jobs[i].module;
        EACH(k, mod) APPEND(combined, mod.v[k]);
    }
    if (count < 2) return;
    if (o->verbose) fprintf(stderr, "shared frontend %zu files, %zu entries\n", count, combined.n);
    Str ir = frontend(o, combined, tool, root);
    for (size_t i = 0; i < count; i++)
        members[i]->ir = ir;
}
#endif
