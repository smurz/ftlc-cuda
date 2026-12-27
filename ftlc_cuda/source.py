"""Recognize a deliberately small CUDA grammar. The host frontend owns the kernel bodies."""

from dataclasses import dataclass
from pathlib import Path
import re

TYPES = {
    "int": "i32", "int32_t": "i32", "unsigned": "i32", "unsigned int": "i32", "uint32_t": "i32",
    "long long": "i64", "unsigned long long": "i64", "int64_t": "i64", "uint64_t": "i64",
    "float": "f32", "double": "f64",
}
BUILTINS = {"blockIdx": "ctaid", "threadIdx": "tid", "blockDim": "ntid", "gridDim": "nctaid"}
INDEX = re.compile(r"\b(" + "|".join(BUILTINS) + r")\s*\.\s*([xyz])\b")
IDENTIFIER = r"[A-Za-z_]\w*"
KERNEL = re.compile(r'\s*(?:extern\s+"C"\s+)?__global__\s+void\s+(' + IDENTIFIER + r")\s*\(([^()]*)\)\s*\{")
UNSUPPORTED = re.compile(r"\b(?:__shared__|__device__|__constant__|__managed__|__global__|asm|"
                         r"__asm__|__syncthreads\w*|__syncwarp|volatile|static|extern|new|delete|"
                         r"ftlc_\w+)\b")


@dataclass(frozen=True)
class Parameter:
    declaration: str
    kind: str
    symbol: str
    builtin: str = ""

    @property
    def name(self):
        return re.search(IDENTIFIER + r"$", self.declaration)[0]


@dataclass(frozen=True)
class Kernel:
    name: str
    inputs: tuple[Parameter, ...]
    body: str

    @property
    def signature(self):
        return f"{self.name}({', '.join(arg.kind for arg in self.inputs)}) -> void"


def parameter(text, index):
    match = re.fullmatch(rf"(.+?)(?:\s+|(?<=\*))({IDENTIFIER})", text.strip())
    if not match:
        raise ValueError(f"expected a named scalar or pointer parameter, got {text!r}")
    spec, name = match.groups()
    normalized = " ".join(spec.replace("*", " * ").split())
    normalized = re.sub(r"\b(?:const|__restrict__|__restrict)\b", "", normalized)
    base = " ".join(normalized.split())
    pointer = base.endswith(" *")
    kind = TYPES.get(base.removesuffix(" *"))
    if kind is None or name.startswith("ftlc_") or name in BUILTINS:
        raise ValueError(f"unsupported parameter {text!r}")
    # Parameter names in PTX are internal, so CUDA identifiers cannot clash with PTX keywords.
    return Parameter(text.strip(), "i64" if pointer else kind, f"p{index}")


def parse(source):
    if "\\\n" in source:
        raise ValueError("escaped newlines are unsupported")
    source = re.sub(r"/\*.*?\*/|//[^\n]*", " ", source, flags=re.S)
    source = re.sub(r"^[ \t]*#\s*include[ \t]*<(?:stdint\.h|cuda_runtime\.h)>[ \t]*$", "", source, flags=re.M)
    if "#" in source or "\\" in source:
        raise ValueError("preprocessing is unsupported except for stdint.h and cuda_runtime.h")
    kernels = []
    pos = 0
    while source[pos:].strip():
        match = KERNEL.match(source, pos)
        if not match:
            raise ValueError(f"expected __global__ void kernel at line {source.count(chr(10), 0, pos) + 1}")
        name, args = match.groups()
        if name.startswith("ftlc_") or name == "main" or any(k.name == name for k in kernels):
            raise ValueError(f"reserved or duplicate entry {name}")
        inputs = [parameter(s, i) for i, s in enumerate(args.split(","))] if args.strip() else []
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
        # The host frontend and CUDA can disagree about the size of long.
        invalid = UNSUPPORTED.search(body) or re.search(r"\blong\b", re.sub(r"\blong\s+long\b", "", body))
        if invalid or any(token in body for token in ('"', "'", "<<<", ">>>")):
            raise ValueError(f"unsupported syntax in {name}: {invalid[0] if invalid else 'literal or launch'}")
        used = {}

        def builtin(m):
            reg = f"{BUILTINS[m[1]]}.{m[2]}"
            if reg not in used:
                symbol = "ftlc_" + reg.replace(".", "_")
                used[reg] = Parameter("unsigned " + symbol, "i32", symbol, reg)
            return used[reg].symbol

        body = INDEX.sub(builtin, body)
        if any(re.search(rf"\b{ident}\b", body) for ident in BUILTINS):
            raise ValueError(f"only .x, .y and .z are supported in {name}")
        kernels.append(Kernel(name, tuple([*inputs, *used.values()]), body))
    if not kernels:
        raise ValueError("no CUDA kernels")
    return kernels


def adapt(kernels):
    """Expose root calls to FTLC without a CUDA SDK. The generated host code is never executed."""
    lines = [Path(__file__).with_name("markers.hpp").read_text(encoding="utf-8")]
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
