"""Version a kernel for null pointers and disabled integer flags, preserving its full ABI."""

import re

from .ir import KernelBody


def discover(kernels):
    """Only consider a direct, uniform truth test of an integer or pointer argument."""
    return [f"{kernel.name}.{p.name}" for kernel in kernels for p in kernel.inputs
            if not p.builtin and p.kind in {"i32", "i64"}
            and re.search(rf"\bif\s*\(\s*!?\s*{p.name}\s*\)", kernel.body)]


def guards(kernels, requested):
    params = {f"{kernel.name}.{p.name}": (kernel.name, p)
              for kernel in kernels for p in kernel.inputs if not p.builtin}
    selected = {}
    for key in requested:
        if key not in params:
            raise ValueError(f"unknown kernel parameter {key}")
        name, param = params[key]
        if param.kind not in {"i32", "i64"}:
            raise ValueError(f"zero specialization requires an integer or pointer: {key}")
        args = selected.setdefault(name, [])
        if param in args:
            raise ValueError(f"duplicate specialization {key}")
        args.append(param)
    return selected


def version(code, params):
    """All threads see identical by-value arguments. Test each before taking the fast path."""
    prefix, replacements = [], {}
    for param in params:
        width = KernelBody.types[param.kind]
        reg = f"%check_{param.symbol}"
        prefix.extend([f".reg .{width} {reg};", f"ld.param.{width} {reg}, [{param.symbol}];",
                       f"setp.ne.{width} %cond, {reg}, 0;", "@%cond bra.uni generic;"])
        replacements[param.symbol] = width

    fast, folded = [], set()
    for line in code:
        match = re.fullmatch(r"ld\.param\.(\w+) (%v\d+), \[(p\d+)\];", line)
        if match and match[3] in replacements:
            width, dst, symbol = match.groups()
            if width != replacements[symbol]:
                raise ValueError(f"wrong load width for {symbol}")
            line = f"mov.{width} {dst}, 0;"
            folded.add(symbol)
        # The two mutually exclusive regions may reuse registers but must have distinct labels.
        fast.append(re.sub(r"\bb(\d+)(?=[:;])", r"fast_b\1", line))
    if folded != replacements.keys():
        raise ValueError("cannot specialize an unused parameter")
    return [*prefix, *fast, "generic:", *code]
