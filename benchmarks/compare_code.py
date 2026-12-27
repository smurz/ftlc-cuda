"""Compare entry text in the original corpus, excluding metadata and padding between sections."""

import argparse
from pathlib import Path
from struct import Struct

from .cases import cases
from .report import require
from .run import image

# CUDA toolchain CUBINs in this project use little-endian ELF64.
HEADER = Struct("<16sHHIQQQIHHHHHH")
SECTION = Struct("<IIQQQQIIQQ")


def sections(blob):
    identity, _, _, _, _, _, table, _, _, _, _, stride, count, strings = HEADER.unpack_from(blob)
    require(identity.startswith(b"\x7fELF\x02\x01"), "expected little-endian ELF64")
    require(stride == SECTION.size and 0 < strings < count and table + stride * count <= len(blob),
            "invalid section table")

    def header(i):
        return SECTION.unpack_from(blob, table + stride * i)

    def contents(i):
        offset, length = header(i)[4:6]
        require(length > 0 and offset + length <= len(blob), "empty or truncated section")
        return blob[offset:offset + length]

    names = contents(strings)
    entries = {}
    for i in range(count):
        start = header(i)[0]
        stop = names.index(b"\0", start)
        name = names[start:stop].decode("ascii")
        if name.startswith(".text."):
            require(name not in entries, "duplicate text section")
            entries[name] = contents(i)
    require(entries, "missing code")
    return entries


def compare(build, arch):
    sources = {}
    for case in cases("edge", 0):
        sources.setdefault(case.source, set()).add(case.entry)
    require(sources, "empty corpus")
    for source, entries in sources.items():
        stock, ftlc = (sections(image(build, arch, source, arm)[0]) for arm in ("stock", "ftlc"))
        for entry in sorted(entries):
            key = ".text." + entry
            yield entry, stock[key], ftlc[key]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--arch", default="sm_89")
    args = parser.parse_args()
    rows = list(compare(args.build, args.arch))
    print("entry stock_bytes ftlc_bytes identical_text")
    for name, stock, ftlc in rows:
        print(name, len(stock), len(ftlc), stock == ftlc)
