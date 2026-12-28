#include "driver.h"
#ifdef FTLC_PTX_API
#include <elf.h>
#include <nvPTXCompiler.h>

// Every request owns a compiler handle. Release it before propagating any error.
static Str messages(nvPTXCompilerHandle handle, bool error) {
    size_t n = 0;
    nvPTXCompileResult rc = error ? nvPTXCompilerGetErrorLogSize(handle, &n) : nvPTXCompilerGetInfoLogSize(handle, &n);
    if (rc != NVPTXCOMPILE_SUCCESS) return NULL;
    if (!n) return "";
    char *text = alloc_bytes(n + 1);
    rc = error ? nvPTXCompilerGetErrorLog(handle, text) : nvPTXCompilerGetInfoLog(handle, text);
    return rc == NVPTXCOMPILE_SUCCESS ? text : NULL;
}

Image compile_ptx(Str ptx, Str arch) {
    nvPTXCompilerHandle handle = NULL;
    const char *args[] = {fmt("-arch=%s", arch), "-v"};
    nvPTXCompileResult rc = nvPTXCompilerCreate(&handle, strlen(ptx), ptx);
    if (rc != NVPTXCOMPILE_SUCCESS) fail("nvPTXCompilerCreate failed (%d)", (int)rc);
    rc = nvPTXCompilerCompile(handle, COUNT(args), args);
    Image result = {.notes = messages(handle, rc != NVPTXCOMPILE_SUCCESS)};
    if (rc == NVPTXCOMPILE_SUCCESS) rc = nvPTXCompilerGetCompiledProgramSize(handle, &result.size);
    if (rc == NVPTXCOMPILE_SUCCESS && result.size) {
        result.data = alloc_bytes(result.size);
        rc = nvPTXCompilerGetCompiledProgram(handle, result.data);
    }
    nvPTXCompileResult cleanup = nvPTXCompilerDestroy(&handle);
    if (rc != NVPTXCOMPILE_SUCCESS) fail("PTX Compiler API failed (%d) %s", (int)rc, result.notes ? result.notes : "");
    if (!result.notes || cleanup != NVPTXCOMPILE_SUCCESS) fail("PTX Compiler API diagnostics or cleanup failed");
    if (result.size < SELFMAG || memcmp(result.data, ELFMAG, SELFMAG)) fail("invalid PTX Compiler API output");
    return result;
}
#endif
