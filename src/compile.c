#include "driver.h"
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

typedef struct {
    Str file, meta, seal, key, work;
} Cache;
static Cache entry(Options *o, Str work, Str stage, Str inputs) {
    Str dir = fmt("%s/%s", o->cache, stage);
    mkdirs(dir);
    Str key = checksum_text(inputs, work), base = fmt("%s/%s", dir, key);
    return (Cache){base, fmt("%s.log", base), fmt("%s.sum", base), key, work};
}
static Str seal(Cache c, Str file, Str info) {
    return checksum_text(fmt("%s:%s:%s", c.key, digest(file, c.work), digest(info, c.work)), c.work);
}
static bool restore(Cache c, Str file, Str info) {
    if (!c.file || !exists(c.seal) || !exists(c.file) || !exists(c.meta)) return false;
    // Verify our local copies in case another worker is publishing the same key.
    copy_file(c.file, file);
    copy_file(c.meta, info);
    FILE *fp = fopen(c.seal, "rb");
    if (!fp) return false;
    char expected[65];
    size_t n = fread(expected, 1, sizeof expected, fp);
    fclose(fp);
    if (n != 64) return false;
    expected[n] = 0;
    return eq(expected, seal(c, file, info));
}
static void save(Cache c, Str file, Str info) {
    if (!c.file) return;
    Str checksum = seal(c, file, info), sum = fmt("%s/cache.sum", c.work);
    write_bytes(sum, checksum, strlen(checksum));
    publish(file, c.file);
    publish(info, c.meta);
    publish(sum, c.seal);
}
static bool cached(Options *o, Cache c, Str name, Str file, Str info) {
    if (!c.file) return false;
    bool hit = restore(c, file, info);
    if (o->verbose) fprintf(stderr, "cache %s %s\n", hit ? "hit" : "miss", name);
    return hit;
}
static double now(void) {
    struct timespec time;
    clock_gettime(CLOCK_MONOTONIC, &time);
    return time.tv_sec + time.tv_nsec * 1e-9;
}
static void text_file(Str path, Str s) {
    write_bytes(path, s, strlen(s));
}
static void check_image(Str file, bool ptx) {
    FILE *f = fopen(file, "rb");
    char magic[4];
    if (!f) fail("missing compiler output");
    size_t count = fread(magic, 1, sizeof magic, f);
    fclose(f);
    if (count < sizeof magic || (!ptx && memcmp(magic,
                                                "\x7f"
                                                "ELF",
                                                sizeof magic)))
        fail("invalid compiler output");
}
static void fallback(Options *o, Str src, Str dest, Str work) {
    if (!o->fallback || o->guards.n || o->automatic || o->ptx_input) fail("%s", diagnostic);
    fprintf(stderr, "ftlc-cuda: falling back to NVCC (%s)\n", diagnostic);
    Str target = fmt("%s/fallback", work);
    Str args[] = {executable(o->nvcc),
                  "-std=c++20",
                  "-O3",
                  o->ptx ? "--ptx" : "--cubin",
                  fmt("-arch=%s", o->arch),
                  src,
                  "-o",
                  target,
                  NULL};
    if (invoke(NULL, args, NULL, NULL)) fail("NVCC fallback failed");
    check_image(target, o->ptx);
    publish(target, dest);
}
static Str frontend(Options *o, Module mod, Str tool, Str work) {
    Str cpp = fmt("%s/device.cpp", work), ir = fmt("%s/device.ir", work), log = fmt("%s/front.log", work);
    Str adapted = adapt(mod);
    text_file(cpp, adapted);
    Cache c = {0};
    if (o->cache) c = entry(o, work, "ir", fmt("%s -O3 -std=c++20\n%s", FTLC_DIGEST, adapted));
    if (!cached(o, c, "ir", ir, log)) {
        Str args[] = {tool, "--emit-ir", "-O3", "-std=c++20", "device.cpp", NULL};
        if (invoke(work, args, ir, log)) {
            fprintf(stderr, "%s", read_text(log));
            fail("FTLC frontend failed");
        }
        check_image(ir, true);
        save(c, ir, log);
    }
    if (o->keep) {
        copy_file(cpp, fmt("%s/device.cpp", o->keep));
        copy_file(ir, fmt("%s/device.ir", o->keep));
    }
    fprintf(stderr, "%s", read_text(log));
    return read_text(ir);
}
static Str arguments(List items) {
    Text result = {0};
    EACH(i, items) addf(&result, "%zu:%s", strlen(items.v[i]), items.v[i]);
    return result.s ? result.s : "";
}
static Str settings(Tuning t) {
    return fmt("%u/%u/%u/%u/%u/%u/%u/%u", t.sparse_group, t.sparse_depth, t.stream_depth, t.soft_group, t.fragments,
               t.matrix_depth, t.matrix_unroll, t.vector_unroll);
}
static void lower_file(Options *o, Module mod, Str source, Str ir, Str work, Str ptx) {
    Str log = fmt("%s/ptx.log", work);
    Cache c = {0};
    if (o->cache) {
        Str key = fmt("%s %s %s %s %d %d %d %u %s\n%s\n%s", o->backend_id, checksum_text(source, work),
                      checksum_text(ir, work), o->arch, o->plain, o->cooperative, o->automatic, o->unroll,
                      settings(o->tune), quoted(arguments(o->guards)), quoted(arguments(o->fusions)));
        c = entry(o, work, "ptx", key);
    }
    if (!cached(o, c, "ptx", ptx, log)) {
        text_file(ptx, translate(mod, ir, o));
        text_file(log, o->schedule_log ? o->schedule_log : "");
        save(c, ptx, log);
    }
    if (o->verbose) fprintf(stderr, "%s", read_text(log));
}
static Str assemble(Options *o, Str work, Str ptx) {
    Str image = fmt("%s/device.cubin", work), log = fmt("%s/ptxas.log", work);
    Str tool = executable(o->ptxas);
    Cache c = {0};
    if (o->worker && o->cache) o->assembler_id = digest(tool, work);
    if (o->cache) c = entry(o, work, "cubin", fmt("%s %s -v %s", o->assembler_id, o->arch, digest(ptx, work)));
    if (!cached(o, c, "cubin", image, log)) {
        Str cmd[] = {tool, fmt("-arch=%s", o->arch), "device.ptx", "-o", "device.cubin", "-v", NULL};
        if (invoke(work, cmd, log, log)) {
            fprintf(stderr, "%s", read_text(log));
            fail("assembly failed");
        }
        check_image(image, false);
        save(c, image, log);
    }
    Str notes = read_text(log);
    if (o->verbose || strstr(notes, "warning") || strstr(notes, "Warning")) fprintf(stderr, "%s", notes);
    return image;
}
static bool parse_or_fallback(Str text, Module *mod) {
    jmp_buf target;
    jmp_buf *parent = on_error;
    on_error = &target;
    if (setjmp(target)) {
        on_error = parent;
        return false;
    }
    *mod = parse_source(text);
    on_error = parent;
    return true;
}
static bool translate_or_fallback(Options *o, Module mod, Str source, Str ir, Str work, Str ptx) {
    jmp_buf target;
    jmp_buf *parent = on_error;
    on_error = &target;
    if (setjmp(target)) {
        on_error = parent;
        return false;
    }
    lower_file(o, mod, source, ir, work, ptx);
    on_error = parent;
    return true;
}
void compile(Options *o, Str tool, Str src, Str dest, Str work) {
    struct stat a, b;
    if (!stat(src, &a) && !stat(dest, &b) && a.st_dev == b.st_dev && a.st_ino == b.st_ino)
        fail("output would overwrite input");
    if (o->keep) {
        if (exists(o->keep)) fail("--keep directory must be new");
        mkdirs(o->keep);
    }
    double start = now(), front = start;
    Str source = read_text(src), ptx = fmt("%s/device.ptx", work);
    List names = {0};
    if (o->ptx_input) {
        text_file(ptx, guard_ptx(source, o));
        push(&names, "PTX input");
    } else {
        Module mod;
        if (!parse_or_fallback(source, &mod)) {
            fallback(o, src, dest, work);
            return;
        }
        EACH(i, mod) push(&names, mod.v[i].name);
        EACH(i, o->fusions) push(&names, slice(o->fusions.v[i], strcspn(o->fusions.v[i], "=")));
        Str ir = frontend(o, mod, tool, work);
        front = now();
        if (!translate_or_fallback(o, mod, source, ir, work, ptx)) {
            fallback(o, src, dest, work);
            return;
        }
    }
    double translated = now();
    if (o->keep) copy_file(ptx, fmt("%s/device.ptx", o->keep));
    Str result = o->ptx ? ptx : assemble(o, work, ptx);
    check_image(result, o->ptx);
    publish(result, dest);
    if (o->verbose)
        fprintf(stderr, "entries %s\nfrontend %.4fs, PTX %.4fs, assembly %.4fs\n", join(names, ", "), front - start,
                translated - front, now() - translated);
}
