"""Guard a single, flat NVCC PTX entry without changing its argument list."""

import re

MODULE = re.compile(r"(?P<head>[^{}]*?\.visible\s+\.entry\s+(?P<name>\w+)\s*"
                    r"\((?P<args>[^()]*)\)\s*\{)(?P<body>[^{}]*)\}\s*", re.S)
PARAM = re.compile(r"\.param\s+\.(u32|u64|f32|f64)\s+(?:\.ptr\s+\.align\s+\d+\s+)?(\w+)")
LOAD = re.compile(r"ld\.param\.([bu]32|[bu]64)\s+(%\w+),\s*\[(\w+)\];")
LABEL = re.compile(r"(\$L__\w+):")


def guarded_ptx(text, arch, keys):
    clean = re.sub(r"//[^\n]*", "", text)
    module = MODULE.fullmatch(clean)
    if (not module or not keys or clean.count(".entry") != 1 or "ftlc_" in clean
            or not re.search(rf"(?m)^\s*\.target\s+{arch}\s*$", clean)):
        raise ValueError("expected one flat PTX entry, matching target and explicit zero guards")
    args = []
    for raw in module["args"].split(","):
        param = PARAM.fullmatch(raw.strip())
        if not param:
            raise ValueError(f"unsupported parameter: {raw}")
        args.append(param.groups())
    selected = {}
    declarations = [".reg .pred %ftlc_test;"]
    guards = []
    for key in keys:
        name, _, index = key.partition(".")
        if name != module["name"] or not index.isdecimal() or int(index) >= len(args):
            raise ValueError("NVCC PTX guards require ENTRY.zero_based_index")
        kind, param = args[int(index)]
        if kind not in ("u32", "u64") or param in selected:
            raise ValueError(f"invalid or duplicate guard {key}")
        selected[param] = kind
        register = f"%ftlc_arg{index}"
        declarations.append(f".reg .{kind} {register};")
        guards.extend([f"ld.param.{kind} {register}, [{param}];",
                       f"setp.ne.{kind} %ftlc_test, {register}, 0;",
                       "@%ftlc_test bra.uni ftlc_generic;"])
    code, fast, folded = [], [], set()
    for line in map(str.strip, module["body"].splitlines()):
        if not line:
            continue
        if line.startswith(".reg ") and not code:
            declarations.append(line)
            continue
        if (line.startswith(".") or re.search(r"\b(?:call|brx|bar|trap|exit)\b", line)
                or (not LABEL.fullmatch(line) and (not line.endswith(";") or line.count(";") != 1))):
            raise ValueError(f"unsupported PTX statement: {line}")
        code.append(line)
        load = LOAD.fullmatch(line)
        if load and load[3] in selected and selected[load[3]][1:] == load[1][1:]:
            folded.add(load[3])
            line = f"mov.{load[1]} {load[2]}, 0;"
        elif any(re.search(rf"\b{param}\b", line) for param in selected):
            raise ValueError("unsupported access to a guarded PTX parameter")
        fast.append(line.replace("$L__", "$L__ftlc_"))
    if folded != selected.keys() or not code or code[-1] != "ret;":
        raise ValueError("expected live parameters and a terminal return")
    return "\n".join([module["head"], *declarations, *guards, *fast, "ftlc_generic:", *code, "}", ""])
