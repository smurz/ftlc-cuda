#include "driver.h"
#include <errno.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef FTLC_PTX_API
#include <pthread.h>
#endif

static bool request(Options opt, Str tool, const Job *job, Str json) {
    void *previous = begin_request();
    Str volatile work = NULL;
    jmp_buf target;
    jmp_buf *parent = on_error;
    on_error = &target;
    bool error = false;
    if (setjmp(target)) error = true;
    else {
        work = tempdir(NULL);
        Job input = *job;
        if (json && !request_paths(json, &input.src, &input.dest)) fail("expected [source, output] paths");
        compile(&opt, tool, &input, work);
    }
    on_error = parent;
    if (work) remove_tree(work);
    if (json) {
        if (error) printf("{\"ok\":false,\"error\":%s}\n", quoted(diagnostic));
        else puts("{\"ok\":true}");
        fflush(stdout);
    } else if (error) fprintf(stderr, "ftlc-cuda: %s: %s\n", job->src, diagnostic);
    end_request(previous);
    return !error;
}
static bool worker(Options o, Str tool) {
    char *json = NULL;
    size_t cap = 0;
    bool ok = true;
    Job job = {0};
    while (getline(&json, &cap, stdin) >= 0)
        if (!request(o, tool, &job, json)) ok = false;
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
#ifdef FTLC_PTX_API
// Jobs share only immutable options and the verified frontend. Each request has its own arena and API handle.
typedef struct {
    Options opt;
    Str tool;
    Job *jobs;
    pthread_mutex_t lock;
    size_t next;
    bool failed;
} Batch;

static void *consume(void *arg) {
    Batch *batch = arg;
    pthread_mutex_lock(&batch->lock);
    while (!batch->failed && batch->next < batch->opt.sources.n) {
        Job job = batch->jobs[batch->next++];
        pthread_mutex_unlock(&batch->lock);
        bool ok = request(batch->opt, batch->tool, &job, NULL);
        pthread_mutex_lock(&batch->lock);
        if (!ok) batch->failed = true;
    }
    pthread_mutex_unlock(&batch->lock);
    return NULL;
}
static bool parallel(Options o, Str tool, Job *jobs) {
    Batch batch = {.opt = o, .tool = tool, .jobs = jobs, .lock = PTHREAD_MUTEX_INITIALIZER};
    size_t count = o.jobs < o.sources.n ? o.jobs : o.sources.n;
    pthread_t *workers = alloc_bytes(count * sizeof(*workers));
    size_t started = 0;
    // The calling thread also works, even if a system thread limit is reached.
    while (started + 1 < count && !pthread_create(&workers[started], NULL, consume, &batch))
        started++;
    consume(&batch);
    for (size_t i = 0; i < started; i++) {
        if (pthread_join(workers[i], NULL)) abort();
    }
    pthread_mutex_destroy(&batch.lock);
    return !batch.failed;
}
#else
static bool parallel(Options o, Str tool, Job *jobs) {
    // Finish running tools on failure. No further jobs are started after a failed child.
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
                bool done = request(o, tool, &job, NULL);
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
#endif
static bool dispatch(Options o, Str tool, Job *jobs) {
    if (o.jobs == 1) {
        EACH(i, o.sources) if (!request(o, tool, &jobs[i], NULL)) return false;
        return true;
    }
    qsort(jobs, o.sources.n, sizeof(Job), heavy_first);
    return parallel(o, tool, jobs);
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
            j->source = read_text(j->src);
            Str text = j->source;
            j->cost = occurrences(text, "__global__") * (occurrences(text, "for") + occurrences(text, "while"));
        }
    }
#ifdef FTLC_PTX_API
    if (o.api && !o.cache && !o.fallback) group_frontend(&o, jobs, tool, root);
#endif
    if (!dispatch(o, tool, jobs)) return false;
    if (exists(o.output) || rename(dest, o.output)) fail("cannot publish batch output");
    return true;
}
static bool run(Options o, Str root) {
    if (o.cache) {
        o.backend_id = digest(fmt("/proc/%d/exe", (int)getpid()), root);
        if (!o.ptx && o.api) o.assembler_id = fmt("nvptxcompiler:%s", o.backend_id);
        else if (!o.ptx && !o.worker) o.assembler_id = digest(executable(o.ptxas), root);
    }
    if (o.batch) return batch(o, root);
    Str tool = o.ptx_input ? NULL : stage(&o, root);
    if (o.worker) return worker(o, tool);
    Job job = {.src = o.sources.v[0], .dest = o.output};
    return request(o, tool, &job, NULL);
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
