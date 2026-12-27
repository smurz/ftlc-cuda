"""Build a PTX module from typed CUDA entry points and their FTLC bodies."""

from .cooperative import schedule
from .extensions import WORD_BYTES
from .ir import KernelBody, function, parse_blocks
from .loops import DEFAULT_UNROLL, UNROLL_WIDTHS, emit_block
from .optimize import optimize, stream_output
from .specialize import guards, version

ARCHITECTURES = ("sm_86", "sm_89", "sm_90", "sm_120")
PTX_VERSION = {"sm_120": "8.7"}  # Blackwell requires a newer PTX ISA.


def entry(ir, kernel, optimize_ptx, specialized, unroll, cooperative):
    body = KernelBody(parse_blocks(function(ir, kernel.signature)), kernel.inputs)
    code = []
    chosen = None
    for label, block in body.blocks.items():
        code.append(label + ":")
        code.extend(emit_block(body, label, block, unroll if optimize_ptx else 1))
    if optimize_ptx:
        code = optimize(code)
    if specialized:
        code = version(code, specialized)
    elif optimize_ptx and cooperative:
        code, chosen = schedule(body, code)
        if not chosen:
            code = stream_output(body, code)
    params = [f".param .{body.types[param.kind]} {param.symbol}"
              for param in kernel.inputs if not param.builtin]
    registers = [f".reg .{body.types[kind]} %v{name[1:]};" for name, kind in body.kinds.items()]
    registers.extend(f".reg .{kind} {name};" for name, kind in body.scratch.items())
    signature = f".visible .entry {kernel.name}(" + ", ".join(params) + ")"
    shared = [f".shared .align {WORD_BYTES} .b8 {p.symbol}[{p.shared_bytes}];"
              for p in kernel.inputs if p.shared_bytes]
    instructions = [*shared, ".reg .pred %cond;", *registers, *code]
    return "\n".join([signature, "{", *("    " + line for line in instructions), "}"]), chosen


def translate(ir, kernels, arch, optimize_ptx=True, specialize_zero=(),
              unroll=DEFAULT_UNROLL, cooperative=False, schedules=None):
    if arch not in ARCHITECTURES or not kernels:
        raise ValueError("expected a supported architecture and at least one kernel")
    if unroll not in UNROLL_WIDTHS:
        raise ValueError("invalid unroll width")
    selected = guards(kernels, specialize_zero)
    parts = [f".version {PTX_VERSION.get(arch, '7.8')}", f".target {arch}", ".address_size 64"]
    for kernel in kernels:
        try:
            code, chosen = entry(ir, kernel, optimize_ptx, selected.get(kernel.name), unroll, cooperative)
            parts.append(code)
            if chosen and schedules is not None:
                schedules[kernel.name] = chosen
        except (ValueError, KeyError, IndexError, OverflowError) as exc:
            raise ValueError(f"cannot lower {kernel.name}: {exc}") from exc
    return "\n".join(parts) + "\n"
