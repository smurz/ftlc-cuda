"""Instruction selection for the scalar SSA registers emitted by the IR translator."""

import re
from collections import Counter

# Only %v registers are SSA values. A phi has one assignment per incoming edge.
REGISTER = re.compile(r"%v\d+\b")
DEST = re.compile(r"(?:@!?%\w+ )?[\w.]+ (%v\d+)[,;]")
EXTEND = re.compile(r"cvt\.u64\.u32 (%v\d+), (%v\d+);")
SHIFT = re.compile(r"shl\.b64 (%v\d+), (%v\d+), (\d+);")
MASK = re.compile(r"(?:and\.b32|shr\.u32) (%v\d+), (%v\d+), \d+;")
BOOL = re.compile(r"selp\.u32 (%v\d+), 1, 0, %cond;")
WORD_BITS = 32  # mul.wide.u32 takes a 32-bit unsigned multiplier.


def lower_addresses(lines, assignments):
    """The product of a zero-extended index and a constant stride fits in 64 bits."""
    extended = {}
    for line in lines:
        if match := EXTEND.fullmatch(line):
            if assignments[match[1]] == assignments[match[2]] == 1:
                extended[match[1]] = match[2]
        elif match := SHIFT.fullmatch(line):
            dst, base, shift = match.groups()
            if base in extended and int(shift) < WORD_BITS:
                # Keep the conversion for other uses. ptxas removes dead conversions.
                line = f"mul.wide.u32 {dst}, {extended[base]}, {1 << int(shift)};"
        yield line


def shorten_masks(lines, assignments):
    """Recompute immediate bit tests at their uses instead of carrying a flag across loops."""
    recipes = {}
    for line in lines:
        if m := MASK.fullmatch(line):
            dst, src = m.groups()
            # A phi source can be overwritten during a parallel copy. Never delay it.
            if assignments[src] == assignments[dst] == 1 and src not in recipes:
                recipes[dst] = line
                continue
        for value in dict.fromkeys(REGISTER.findall(line)):
            if value in recipes:
                yield recipes[value]
        yield line


def reuse_predicates(lines):
    """selp materializes a Boolean but leaves the source predicate intact."""
    previous = None
    for line in lines:
        if previous is None or line != f"setp.ne.u32 %cond, {previous}, 0;":
            yield line
        match = BOOL.fullmatch(line)
        previous = match[1] if match else None


def stream_output(body, code, *, fused_ada=False):
    """Retain inputs for acyclic maps and compiler-generated map reductions."""
    visited = set()
    for label in body.blocks:
        if not body.predecessors[label].issubset(visited):
            if not fused_ada:
                return code
            # Only a verified terminal partial sum creates a cycle in a fused entry.
            # Cooperative mode permits the assembler to contract adjacent FP32 ops.
            code = [line.replace("mul.rn.f32 ", "mul.f32 ").replace("add.rn.f32 ", "add.f32 ")
                    for line in code]
            break
        visited.add(label)
    reads = [i for i, line in enumerate(code) if line.startswith("ld.global.")]
    writes = [i for i, line in enumerate(code) if line.startswith("st.global.")]
    # A third stream can evict two reusable input streams from L2 on Ada.
    if len(reads) < 2 or len(writes) != 1:
        return code
    targets = set(writes)
    if fused_ada:
        # The Ada pilot favored retaining two input streams across repeated calls.
        retained = 2
        targets.update(reads[:-retained])
    # Keep a conditionally fetched payload in cache ahead of its dense mask.
    if any(line.startswith("setp.") and ".f32 " in line for line in code[reads[0]:reads[1]]):
        targets.add(reads[0])
    hinted = code.copy()
    for index in targets:
        op, args = code[index].removesuffix(";").split(" ", 1)
        opcode = op.replace(".global.", ".global.L2::cache_hint.")
        hinted[index] = f"{opcode} {args}, %stream_policy;"
    hint = "createpolicy.fractional.L2::evict_first.b64 %stream_policy, 1.0;"
    return [".reg .b64 %stream_policy;", hinted[0], hint, *hinted[1:]]


def optimize(lines):
    assignments = Counter(m[1] for line in lines if (m := DEST.match(line)))
    addresses = lower_addresses(lines, assignments)
    return list(reuse_predicates(shorten_masks(addresses, assignments)))
