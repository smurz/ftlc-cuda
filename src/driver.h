#pragma once
#include "core.h"

#define FTLC_DIGEST "35bc9b7788f7ef1c1d06a6cd2fb5c19b9ebf605885cfb7be2b5abb9445e9a61c"
Options options(int argc, char **argv);
void read_profile(Options *opt);
bool request_paths(Str text, Str *src, Str *dest);
Str quoted(Str text);

Str executable(Str path);
Str directory(Str path);
Str tempdir(Str parent);
void remove_tree(Str dir);
bool exists(Str path);
void mkdirs(Str path);
void copy_file(Str from, Str to);
void publish(Str from, Str to);
void publish_bytes(const void *data, size_t size, Str to);
#ifdef FTLC_PTX_API
typedef struct {
    void *data;
    size_t size;
    Str notes;
} Image;
Image compile_ptx(Str ptx, Str arch);
#endif
int invoke(Str dir, Str *cmd, Str output, Str errors);
Str digest(Str file, Str work);
Str checksum_text(Str text, Str work);
Str stage(Options *o, Str root);
typedef struct {
    Str src, dest;
    size_t cost;
    Str source, ir;
    Module module;
} Job;
Str frontend(Options *o, Module mod, Str tool, Str work);
void group_frontend(Options *o, Job *jobs, Str tool, Str root);
void compile(Options *o, Str tool, const Job *job, Str work);
