"""Strict file-scope declarations and block-local scratch storage."""

import re

IDENTIFIER = r"[A-Za-z_]\w*"
FIELD = rf"(?:float|int|unsigned|uint32_t|int32_t)\s+{IDENTIFIER}\s*;\s*"
STRUCT = re.compile(rf"\s*struct\s+({IDENTIFIER})\s*\{{\s*(?:{FIELD})+\}}\s*;")
HELPER = re.compile(
    rf"\s*(template\s*<\s*(?:class|typename)\s+{IDENTIFIER}\s*>\s*)?"
    rf"__device__\s+(?:(?:__forceinline__|inline)\s+)?"
    rf"({IDENTIFIER}\s+{IDENTIFIER}\s*\([^()]*\)\s*\{{[^{{}}]*\}})")
SHARED = re.compile(rf"\s*__shared__\s+(float|int|unsigned)\s+({IDENTIFIER})\s*\[\s*([1-9]\d*)\s*\]\s*;")
SYNC = re.compile(r"\b__syncthreads\s*\(\s*\)\s*;")
WORD_BYTES = 4  # All supported shared elements and record fields are 32-bit.


def declarations(source, forbidden):
    pos, definitions, records = 0, [], set()
    while True:
        if match := STRUCT.match(source, pos):
            name = match[1]
            if name in records or forbidden.search(match[0]) or name in ("__half", "__nv_bfloat16"):
                raise ValueError(f"reserved or duplicate struct {name}")
            records.add(name)
            definitions.append(match[0])
        elif match := HELPER.match(source, pos):
            template, function = match.groups("")
            if forbidden.search(function) or re.search(r"\b(?:long|threadIdx|blockIdx|gridDim|blockDim|__half|__nv_bfloat16)\b", function):
                raise ValueError("unsupported device helper")
            definitions.append(template + "__attribute__((always_inline)) inline " + function)
        else:
            return pos, "\n".join(definitions), records
        pos = match.end()


def check_storage(inputs, body):
    # Raw arithmetic on the host adapter's unsigned-short aliases would have the wrong semantics.
    for p in inputs:
        for storage, read, write in (("__half", "__half2float", "__float2half_rn"),
                                     ("__nv_bfloat16", "__bfloat162float", "__float2bfloat16_rn")):
            if not re.search(rf"\b{storage}\b", p.declaration):
                continue
            element = rf"\b{p.name}\s*\[[^\[\];]+\]"
            rest = re.sub(rf"\b{read}\s*\(\s*{element}\s*\)", "", body)
            # Leave the source expression visible to the raw-use check.
            rest = re.sub(rf"{element}\s*=\s*{write}\s*\(([^();]+)\)\s*;", r"\1;", rest)
            if re.search(rf"\b{p.name}\b", rest):
                raise ValueError("16-bit storage requires explicit conversion intrinsics")
    if re.search(r"\b(?:__half|__nv_bfloat16)\b", body):
        raise ValueError("16-bit types are supported only as storage pointers")


def scratch(body, reserved):
    arrays = []
    while match := SHARED.match(body):
        kind, name, count = match.groups()
        if name in reserved or name.startswith("ftlc_"):
            raise ValueError(f"duplicate or reserved shared array {name}")
        reserved.add(name)
        arrays.append((kind, name, int(count) * WORD_BYTES))
        body = body[match.end():]
    if arrays:
        for _, name, _ in arrays:
            if re.search(rf"\b{name}\b(?!\s*\[)", body) or re.search(rf"&\s*\(?\s*{name}\b", body):
                raise ValueError("shared arrays support only indexed scalar access")
        if re.search(r"\b(?:atomic\w+|sizeof)\b", body):
            raise ValueError("shared array aliases and atomics are unsupported")
    return arrays, body
