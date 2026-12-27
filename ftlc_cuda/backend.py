"""Build a PTX module from typed CUDA entry points and their FTLC bodies."""

from .ir import KernelBody, function, parse_blocks
from .optimize import optimize
from .specialize import guards, version

ARCHITECTURES = ("sm_86", "sm_89")
PTX_VERSION = "7.8"  # Supports both target architectures and full-warp reductions.


def entry(ir, kernel, optimize_ptx, specialized):
    body = KernelBody(parse_blocks(function(ir, kernel.signature)), kernel.inputs)
    code = []
    for label, block in body.blocks.items():
        code.append(label + ":")
        for inst in block:
            code.extend(body.emit(label, inst))
    if optimize_ptx:
        code = optimize(code)
    if specialized:
        code = version(code, specialized)
    params = [f".param .{body.types[param.kind]} {param.symbol}"
              for param in kernel.inputs if not param.builtin]
    registers = [f".reg .{body.types[kind]} %v{name[1:]};" for name, kind in body.kinds.items()]
    registers.extend(f".reg .{kind} {name};" for name, kind in body.scratch.items())
    signature = f".visible .entry {kernel.name}(" + ", ".join(params) + ")"
    instructions = [".reg .pred %cond;", *registers, *code]
    return "\n".join([signature, "{", *("    " + line for line in instructions), "}"])


def translate(ir, kernels, arch, optimize_ptx=True, specialize_zero=()):
    if arch not in ARCHITECTURES or not kernels:
        raise ValueError("expected a supported architecture and at least one kernel")
    selected = guards(kernels, specialize_zero)
    parts = [f".version {PTX_VERSION}", f".target {arch}", ".address_size 64"]
    for kernel in kernels:
        try:
            parts.append(entry(ir, kernel, optimize_ptx, selected.get(kernel.name)))
        except (ValueError, KeyError, IndexError, OverflowError) as exc:
            raise ValueError(f"cannot lower {kernel.name}: {exc}") from exc
    return "\n".join(parts) + "\n"
