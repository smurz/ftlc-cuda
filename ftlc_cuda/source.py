"""Recognize a deliberately small CUDA grammar. The host frontend owns the kernel bodies."""

from collections import namedtuple
from functools import cached_property
from pathlib import Path
import re

from .extensions import IDENTIFIER, SYNC, check_storage, declarations, scratch

TYPES = {
    "int": "i32", "int32_t": "i32", "unsigned": "i32", "unsigned int": "i32", "uint32_t": "i32",
    "long long": "i64", "unsigned long long": "i64", "int64_t": "i64", "uint64_t": "i64",
    "float": "f32", "double": "f64",
}
BUILTINS = {"blockIdx": "ctaid", "threadIdx": "tid", "blockDim": "ntid", "gridDim": "nctaid"}
INDEX = re.compile(r"\b(" + "|".join(BUILTINS) + r")\s*\.\s*([xyz])\b")
KERNEL = re.compile(r'\s*(?:extern\s+"C"\s+)?__global__\s+void\s+(' + IDENTIFIER + r")\s*\(([^()]*)\)\s*\{")
UNSUPPORTED = re.compile(r"\b(?:__shared__|__device__|__constant__|__managed__|__global__|asm|"
                         r"__asm__|__syncthreads\w*|__syncwarp|volatile|static|extern|new|delete|"
                         r"ftlc_\w+)\b")


def base_type(spec):
    normalized = spec.replace("*", " * ")
    normalized = re.sub(r"\b(?:const|__restrict__|__restrict)\b", "", normalized)
    return " ".join(normalized.split())


class Parameter(namedtuple("Parameter", "declaration kind symbol builtin shared_bytes", defaults=("", 0))):
    """Immutable ABI fields with lazily resolved names and canonical types."""

    @cached_property
    def spec(self):
        spec = self.declaration.removesuffix(self.name)
        base = base_type(spec.removeprefix("volatile ") if self.shared_bytes else spec)
        aliases = {"uint32_t": "unsigned", "unsigned int": "unsigned", "int32_t": "int"}
        scalar = base.removesuffix(" *")
        return aliases.get(scalar, scalar) + ("*" if scalar != base else "")

    @cached_property
    def name(self):
        return re.search(IDENTIFIER + r"$", self.declaration)[0]


class Kernel(namedtuple("Kernel", "name inputs body preamble", defaults=("",))):
    __slots__ = ()

    @property
    def signature(self):
        return f"{self.name}({', '.join(arg.kind for arg in self.inputs)}) -> void"


def parameter(text, index, records=()):
    match = re.fullmatch(rf"(.+?)(?:\s+|(?<=\*))({IDENTIFIER})", text.strip())
    if not match:
        raise ValueError(f"expected a named scalar or pointer parameter, got {text!r}")
    spec, name = match.groups()
    base = base_type(spec)
    pointer = base.endswith(" *")
    kind = TYPES.get(base.removesuffix(" *"))
    if pointer and base.removesuffix(" *") in (*records, "__half", "__nv_bfloat16"):
        kind = "i64"
    if kind is None or name.startswith("ftlc_") or name in BUILTINS:
        raise ValueError(f"unsupported parameter {text!r}")
    # Parameter names in PTX are internal, so CUDA identifiers cannot clash with PTX keywords.
    return Parameter(text.strip(), "i64" if pointer else kind, f"p{index}")


def parse(source):
    if "\\\n" in source:
        raise ValueError("escaped newlines are unsupported")
    source = re.sub(r"/\*.*?\*/|//[^\n]*", " ", source, flags=re.S)
    source = re.sub(r"^[ \t]*#\s*include[ \t]*<(?:stdint\.h|cuda_runtime\.h|cuda_fp16\.h|cuda_bf16\.h)>[ \t]*$", "", source, flags=re.M)
    if "#" in source or "\\" in source:
        raise ValueError("preprocessing is unsupported except for recognized CUDA headers")
    kernels = []
    pos, preamble, records = declarations(source, UNSUPPORTED)
    while source[pos:].strip():
        match = KERNEL.match(source, pos)
        if not match:
            raise ValueError(f"expected __global__ void kernel at line {source.count(chr(10), 0, pos) + 1}")
        name, args = match.groups()
        if name.startswith("ftlc_") or name == "main" or any(k.name == name for k in kernels):
            raise ValueError(f"reserved or duplicate entry {name}")
        inputs = [parameter(s, i, records) for i, s in enumerate(args.split(","))] if args.strip() else []
        if len({p.name for p in inputs}) != len(inputs):
            raise ValueError(f"duplicate parameter in {name}")
        depth = 1
        pos = match.end()
        while depth and pos < len(source):
            depth += (source[pos] == "{") - (source[pos] == "}")
            pos += 1
        if depth:
            raise ValueError(f"unterminated kernel {name}")
        body = source[match.end():pos - 1]
        arrays, body = scratch(body, set(BUILTINS) | {p.name for p in inputs})
        # Only a barrier in a kernel with statically declared shared storage is supported.
        syntax = SYNC.sub("", body) if arrays else body
        invalid = UNSUPPORTED.search(syntax) or re.search(r"\blong\b", re.sub(r"\blong\s+long\b", "", body))
        if invalid or any(token in body for token in ('"', "'", "<<<", ">>>")):
            raise ValueError(f"unsupported syntax in {name}: {invalid[0] if invalid else 'literal or launch'}")
        if arrays:
            body = SYNC.sub("ftlc_barrier(0);", body)
        used = {}

        def builtin(m):
            reg = f"{BUILTINS[m[1]]}.{m[2]}"
            if reg not in used:
                symbol = "ftlc_" + reg.replace(".", "_")
                used[reg] = Parameter("unsigned " + symbol, "i32", symbol, reg)
            return used[reg].symbol

        body = INDEX.sub(builtin, body)
        check_storage(inputs, body)
        if any(re.search(rf"\b{ident}\b", body) for ident in BUILTINS):
            raise ValueError(f"only .x, .y and .z are supported in {name}")
        for kind, ident, size in arrays:
            # The pinned frontend encodes volatile accesses as order-preserving IR markers.
            inputs.append(Parameter(f"volatile {kind} *{ident}", "i64", "ftlc_tile_" + ident, "shared", size))
        kernels.append(Kernel(name, tuple([*inputs, *used.values()]), body, preamble))
    if not kernels:
        raise ValueError("no CUDA kernels")
    return kernels


def adapt(kernels):
    """Expose root calls to FTLC without a CUDA SDK. The generated host code is never executed."""
    lines = [Path(__file__).with_name("markers.hpp").read_text(encoding="utf-8")]
    if kernels and kernels[0].preamble:
        lines.append(kernels[0].preamble)
    calls = []
    for kernel in kernels:
        declarations = ", ".join(param.declaration for param in kernel.inputs)
        lines += [f'extern "C" __attribute__((noinline)) void {kernel.name}({declarations}) {{',
                  kernel.body, "}"]
        # Each argument is an independent opaque input. This prevents constant specialization.
        args = []
        for i, param in enumerate(kernel.inputs):
            spec = re.sub(IDENTIFIER + r"$", "", param.declaration).strip()
            spec = re.sub(r"\b(?:__restrict__|__restrict)\b", "", spec).strip()
            args.append(f"({spec})argv[{i}]" if "*" in spec else f"*({spec}*)argv[{i}]")
        calls.append(f"    {kernel.name}({', '.join(args)});")
    return "\n".join([*lines, "int main(int argc, char** argv) {", *calls, "    return argc;", "}", ""])
