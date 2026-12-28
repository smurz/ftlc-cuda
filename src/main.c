#include "driver.h"
#include <errno.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

typedef struct {
    Str src, dest;
    size_t cost;
} Job;

static bool request(Options opt, Str tool, Str src, Str output, Str json) {
    void *previous = begin_request();
    Str work = tempdir(NULL);
    jmp_buf target;
    jmp_buf *parent = on_error;
    on_error = &target;
    bool error = false;
    if (setjmp(target)) error = true;
    else {
        Str input = src, dest = output;
        if (json && !request_paths(json, &input, &dest)) fail("expected [source, output] paths");
        compile(&opt, tool, input, dest, work);
    }
    on_error = parent;
    remove_tree(work);
    if (json) {
        if (error) printf("{\"ok\":false,\"error\":%s}\n", quoted(diagnostic));
        else puts("{\"ok\":true}");
        fflush(stdout);
    } else if (error) fprintf(stderr, "ftlc-cuda: %s: %s\n", src, diagnostic);
    end_request(previous);
    return !error;
}
static bool worker(Options o, Str tool) {
    char *json = NULL;
    size_t cap = 0;
    bool ok = true;
    while (getline(&json, &cap, stdin) >= 0)
        if (!request(o, tool, NULL, NULL, json)) ok = false;
    free(json);
    return ok && !ferror(stdin);
}
static int heavy_first(const void *a, const void *b) {
    const Job *x = a, *y = b;
    return x->cost == y->cost ? strcmp(x->src, y->src) : x->cost > y->cost ? -1 : 1;
}
static size_t occurrences(Str s, Str token) {
    size_t count = 0;
    while ((s = strstr(s, token))) {
        count++;
        s += strlen(token);
    }
    return count;
}
static bool dispatch(Options o, Str tool, Job *jobs) {
    if (o.jobs == 1) {
        EACH(i, o.sources) if (!request(o, tool, jobs[i].src, jobs[i].dest, NULL)) return false;
        return true;
    }
    // Finish running tools on failure. No further jobs are started after a failed child.
    qsort(jobs, o.sources.n, sizeof(Job), heavy_first);
    size_t active = 0, next = 0;
    bool ok = true;
    while (active || (ok && next < o.sources.n)) {
        while (ok && active < o.jobs && next < o.sources.n) {
            Job job = jobs[next++];
            fflush(NULL);
            pid_t pid = fork();
            if (pid < 0) {
                ok = false;
                break;
            }
            if (!pid) {
                bool done = request(o, tool, job.src, job.dest, NULL);
                fflush(NULL);
                _exit(done ? 0 : 1);
            }
            active++;
        }
        if (!active) break;
        int status;
        if (waitpid(-1, &status, 0) < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (!WIFEXITED(status) || WEXITSTATUS(status)) ok = false;
        active--;
    }
    return ok;
}
static bool batch(Options o, Str root) {
    if (exists(o.output)) fail("batch output directory must be new");
    List names = {0};
    Job *jobs = alloc_bytes(o.sources.n * sizeof(Job));
    EACH(i, o.sources) {
        Str src = o.sources.v[i];
        Str name = strrchr(src, '/');
        name = name ? name + 1 : src;
        Str dot = strrchr(name, '.');
        Str stem = dot && dot != name ? slice(name, dot - name) : name;
        if (find(names, stem) >= 0) fail("duplicate output name in batch");
        push(&names, stem);
    }
    Str tool = stage(&o, root);
    Str dest = fmt("%s/outputs", root);
    mkdirs(dest);
    EACH(i, o.sources) {
        Job *j = &jobs[i];
        j->src = o.sources.v[i];
        j->dest = fmt("%s/%s.%s", dest, names.v[i], o.ptx ? "ptx" : "cubin");
        if (o.jobs > 1) {
            Str text = read_text(j->src);
            j->cost = occurrences(text, "__global__") * (occurrences(text, "for") + occurrences(text, "while"));
        }
    }
    if (!dispatch(o, tool, jobs)) return false;
    if (exists(o.output) || rename(dest, o.output)) fail("cannot publish batch output");
    return true;
}
static bool run(Options o, Str root) {
    if (o.cache) {
        o.backend_id = digest(fmt("/proc/%d/exe", (int)getpid()), root);
        if (!o.ptx && !o.worker) o.assembler_id = digest(executable(o.ptxas), root);
    }
    if (o.batch) return batch(o, root);
    Str tool = o.ptx_input ? NULL : stage(&o, root);
    if (o.worker) return worker(o, tool);
    return request(o, tool, o.sources.v[0], o.output, NULL);
}
int main(int argc, char **argv) {
    Options o = options(argc, argv);
    Str root = tempdir(o.batch ? directory(o.output) : NULL);
    jmp_buf target;
    on_error = &target;
    bool ok = false;
    if (!setjmp(target)) ok = run(o, root);
    else fprintf(stderr, "ftlc-cuda: %s\n", diagnostic);
    on_error = NULL;
    remove_tree(root);
    reset_arena();
    return ok ? 0 : 1;
}
