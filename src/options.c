#include "driver.h"

#ifdef FTLC_PTX_API
#define DRIVER_BANNER "ftlc-cuda 0.9.0-dev (C17, NVIDIA PTX Compiler API)"
#else
#define DRIVER_BANNER "ftlc-cuda 0.9.0-dev (C17)"
#endif

static Str env(Str name, Str fallback) {
    Str value = getenv(name);
    return value && *value ? value : fallback;
}
static void usage(void) {
    puts(DRIVER_BANNER);
    puts("Usage: ftlc-cuda [options] SOURCE -o OUTPUT\n"
         "       ftlc-cuda --batch [-j N] SOURCE... -o NEW_DIR\n"
         "       ftlc-cuda --worker < requests.jsonl\n"
         "  -arch=sm_89 | --arch sm_86|sm_89|sm_90|sm_120\n"
         "  --ptx  --cooperative  --unroll 1|2|4|8|16|32  --no-ptx-opt\n"
         "  --specialize-zero ENTRY.ARG  --auto-specialize  --optimize-ptx\n"
         "  --fuse NAME=FIRST,SECOND,...  --tuning-profile JSON\n"
         "  --keep NEW_DIR  --cache-dir DIR  --fallback-nvcc\n"
         "  --assembler ptxas|api  (api requires the optional make api build)\n"
         "  --ftlc FILE  --ptxas FILE  --nvcc FILE  -v  -O3");
}
Options options(int argc, char **argv) {
    Options o = {.arch = "sm_89",
                 .jobs = 1,
                 .ftlc = env("FTLC", "ftlc"),
                 .ptxas = env("PTXAS", "ptxas"),
                 .nvcc = env("NVCC", "nvcc")};
    bool jobs = false, literal = false, tool_override = false;
    Str assembler = NULL;
    for (int i = 1; i < argc; i++) {
        Str key = argv[i];
        if (literal || *key != '-') {
            push(&o.sources, key);
            continue;
        }
        if (eq(key, "--")) {
            literal = true;
            continue;
        }
        if (among(key, "-h --help")) {
            usage();
            exit(0);
        }
        if (eq(key, "--version")) {
            puts(DRIVER_BANNER);
            exit(0);
        }
        if (eq(key, "-O3")) continue;
        if (eq(key, "--ptx")) o.ptx = true;
        else if (among(key, "-v --verbose")) o.verbose = true;
        else if (eq(key, "--cooperative")) o.cooperative = true;
        else if (eq(key, "--no-ptx-opt")) o.plain = true;
        else if (eq(key, "--auto-specialize")) o.automatic = true;
        else if (eq(key, "--optimize-ptx")) o.ptx_input = true;
        else if (eq(key, "--fallback-nvcc")) o.fallback = true;
        else if (eq(key, "--worker")) o.worker = true;
        else if (eq(key, "--batch")) o.batch = true;
        else {
            Str value = strchr(key, '=');
            if (value) {
                key = slice(key, value - key);
                value++;
            } else if (starts(key, "-j") && key[2]) {
                value = key + 2;
                key = "-j";
            } else if (i + 1 < argc) value = argv[++i];
            if (!value || !*value) fail("expected value for %s", key);
            if (among(key, "--arch -arch")) o.arch = value;
            else if (among(key, "-o --output")) o.output = value;
            else if (among(key, "-j --jobs")) {
                jobs = true;
                o.jobs = number(value);
            } else if (eq(key, "--ftlc")) o.ftlc = value;
            else if (eq(key, "--ptxas")) {
                o.ptxas = value;
                tool_override = true;
            } else if (eq(key, "--assembler")) {
                if (assembler || (!eq(value, "api") && !eq(value, "ptxas")))
                    fail("expected one assembler: api or ptxas");
                assembler = value;
            } else if (eq(key, "--nvcc")) o.nvcc = value;
            else if (eq(key, "--keep")) o.keep = value;
            else if (eq(key, "--cache-dir")) o.cache = value;
            else if (eq(key, "--tuning-profile")) o.profile = value;
            else if (eq(key, "--fuse")) push(&o.fusions, value);
            else if (eq(key, "--specialize-zero")) push(&o.guards, value);
            else if (eq(key, "--unroll")) {
                if (!among(value, "1 2 4 8 16 32")) fail("invalid unroll width");
                o.unroll = number(value);
            } else fail("unknown option %s", key);
        }
    }
    if (assembler && eq(assembler, "api") && tool_override) fail("--ptxas conflicts with --assembler api");
#ifdef FTLC_PTX_API
    o.api = assembler ? eq(assembler, "api") : !tool_override;
#else
    if (assembler && eq(assembler, "api")) fail("this driver lacks the PTX Compiler API, use make api");
#endif
    if (!among(o.arch, "sm_86 sm_89 sm_90 sm_120") || strchr(o.arch, ' ')) fail("unsupported architecture %s", o.arch);
    if (jobs && (!o.batch || !o.jobs)) fail("--jobs requires --batch and a positive integer");
    if (o.cooperative && (o.plain || o.ptx_input)) fail("cooperative scheduling requires optimized CUDA");
    if (o.automatic && (o.ptx_input || o.guards.n)) fail("incompatible automatic guards");
    if (o.fusions.n && (o.ptx_input || o.fallback || o.automatic || o.guards.n || o.batch))
        fail("--fuse needs single-source CUDA without guards or fallback");
    if (o.cache && (o.fallback || o.ptx_input)) fail("incompatible --cache-dir");
    if (o.profile) {
        if (!o.cooperative || o.fallback) fail("profile requires cooperative mode without fallback");
        read_profile(&o);
    }
    if (o.worker) {
        if (o.sources.n || o.output || o.keep || o.ptx_input || o.batch) fail("--worker requires paths on stdin");
    } else if (!o.sources.n || !o.output || (!o.batch && o.sources.n != 1)) fail("expected input and -o output");
    if (o.batch && (o.keep || o.ptx_input || o.guards.n)) fail("incompatible batch options");
    return o;
}
