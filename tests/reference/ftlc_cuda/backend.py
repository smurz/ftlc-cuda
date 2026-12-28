"""Build a PTX module from typed CUDA entry points and their FTLC bodies."""

from . import ARCHITECTURES
from .cooperative import schedule
from .row_rules import STATISTICS
from .extensions import WORD_BYTES
from .columns import COLUMNS
from .ir import KernelBody, function, parse_blocks
from .loops import DEFAULT_UNROLL, UNROLL_WIDTHS, emit_block
from .optimize import optimize, stream_output
from .specialize import guards, version

PTX_VERSION = {"sm_120": "8.7"}  # Blackwell requires a newer PTX ISA.


# Ada trials favored retaining full scalar unrolling for small matrix shapes.
# Row schedules use the scalar loop for irregular shapes. Limit duplicated PTX.
ROW_UNROLL = 4
ROW_SCHEDULES = frozenset(("sparse_dot", "normalize_exp", "row_norm", "row_max",
                           "row_dot", "row_distance2", "row_l1", "row_max_abs"))


def automatic_unroll(arch, schedule_name):
    if schedule_name in COLUMNS:
        return 1  # The uniform column path already covers all lengths.
    if arch == "sm_89" and (schedule_name in ROW_SCHEDULES or schedule_name in STATISTICS):
        return ROW_UNROLL
    return DEFAULT_UNROLL


def entry(body, kernel, optimize_ptx, specialized, unroll, cooperative, arch, *, fused=False, tuning=None):
    fast, chosen = [], None
    if optimize_ptx and cooperative and not specialized and not fused:
        fast, chosen = schedule(body, [], tuning)
    if unroll is None:
        settings = (tuning or {}).get(chosen, {})
        unroll = settings.get("unroll", automatic_unroll(arch, chosen))
    code = []
    for label, block in body.blocks.items():
        code.append(label + ":")
        code.extend(emit_block(body, label, block, unroll if optimize_ptx else 1))
    if optimize_ptx:
        code = optimize(code)
    if specialized:
        code = version(code, specialized)
    elif chosen:
        code = fast + code
    elif optimize_ptx and cooperative:
        code = stream_output(body, code, fused_ada=fused and arch == "sm_89")
    return render(body, kernel, code), chosen


def render(body, kernel, code):
    params = [f".param .{body.types[param.kind]} {param.symbol}"
              for param in kernel.inputs if not param.builtin]
    registers = [f".reg .{body.types[kind]} %v{name[1:]};" for name, kind in body.kinds.items()]
    registers.extend(f".reg .{kind} {name};" for name, kind in body.scratch.items())
    signature = f".visible .entry {kernel.name}(" + ", ".join(params) + ")"
    shared = [f".shared .align {WORD_BYTES} .b8 {p.symbol}[{p.shared_bytes}];"
              for p in kernel.inputs if p.shared_bytes]
    instructions = [*shared, ".reg .pred %cond;", *registers, *code]
    return "\n".join([signature, "{", *("    " + line for line in instructions), "}"])


def translate(ir, kernels, arch, optimize_ptx=True, specialize_zero=(),
              unroll=DEFAULT_UNROLL, cooperative=False, schedules=None, fusions=(), tuning=None):
    if arch not in ARCHITECTURES or not kernels:
        raise ValueError("expected a supported architecture and at least one kernel")
    if unroll is not None and unroll not in UNROLL_WIDTHS:
        raise ValueError("invalid unroll width")
    if tuning is not None:
        from .tuning import validate
        validate({"arch": arch, "schedules": tuning}, arch)
        if not cooperative or not optimize_ptx:
            raise ValueError("tuning requires cooperative scheduling")
    selected = guards(kernels, specialize_zero)
    parts = [f".version {PTX_VERSION.get(arch, '7.8')}", f".target {arch}", ".address_size 64"]
    for kernel in kernels:
        try:
            body = KernelBody(parse_blocks(function(ir, kernel.signature)), kernel.inputs)
            code, chosen = entry(body, kernel, optimize_ptx, selected.get(kernel.name), unroll, cooperative, arch,
                                 tuning=tuning)
            parts.append(code)
            if chosen and schedules is not None:
                schedules[kernel.name] = chosen
        except (ValueError, KeyError, IndexError, OverflowError) as exc:
            raise ValueError(f"cannot lower {kernel.name}: {exc}") from exc
    if fusions:
        from .fusion import fuse
        from .normalize import NormalizedBody
        for kernel, body in fuse(ir, kernels, fusions):
            if isinstance(body, NormalizedBody):
                code = render(body, kernel, body.lower(cooperative, tuning))
            else:
                code, _ = entry(body, kernel, optimize_ptx, (), unroll, cooperative, arch, fused=True)
            parts.append(code)
    return "\n".join(parts) + "\n"
