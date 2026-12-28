"""Compare PTX Compiler API and ptxas on the same CUDA corpus, without a GPU."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from struct import Struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.native import ARCHITECTURES, compiler

ELF = Struct("<16sHHIQQQIHHHHHH")
SECTION = Struct("<IIQQQQIIQQ")
PROGRAM = Struct("<IIQQQQQQ")
EM_CUDA, SHT_NOBITS, SHF_ALLOC = 190, 8, 2
TOOL_NOTE = ".note.nv.tkinfo"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def describe(data):
    """Compare layout-independent parts and verify load alignment against actual bytes."""
    header = ELF.unpack_from(data)
    require(data.startswith(b"\x7fELF\x02\x01") and header[2] == EM_CUDA, "expected CUDA ELF64")
    require(header[9] == PROGRAM.size and header[11] == SECTION.size, "unexpected ELF record sizes")
    sections = [SECTION.unpack_from(data, header[6] + i * SECTION.size) for i in range(header[12])]

    def content(section):
        if section[1] == SHT_NOBITS:
            return b""
        offset, size = section[4:6]
        require(offset + size <= len(data), "truncated section")
        return data[offset:offset + size]

    names = content(sections[header[13]])
    pieces = {}
    for section in sections:
        start = section[0]
        name = names[start:names.index(b"\0", start)].decode()
        require(name not in pieces, f"duplicate section {name}")
        size = None if name == TOOL_NOTE else section[5]
        pieces[name] = (section[:4], size, section[6:], content(section))

    allocated = {i for i, s in enumerate(sections) if s[2] & SHF_ALLOC and s[1] != SHT_NOBITS and s[5]}
    programs = []
    for i in range(header[10]):
        entry = PROGRAM.unpack_from(data, header[5] + i * PROGRAM.size)
        if entry[0] == 1 and entry[5] and entry[2] != header[5]:  # file-backed PT_LOAD
            # Hopper and newer may put constants in a separate read-only segment.
            pos, end = entry[2], entry[2] + entry[5]
            indices = sorted((i for i in allocated if pos <= sections[i][4] < end), key=lambda i: sections[i][4])
            allocated.difference_update(indices)
            block = [(sections[i][4], sections[i][5], sections[i][8]) for i in indices]
            require(block and block[0][0] == pos, "unexpected start of load segment")
            for offset, size, align in block:
                require(align and offset == (pos + align - 1) // align * align, "bad alignment")
                require(not any(data[pos:offset]), "nonzero load padding")
                pos = offset + size
            require(entry[5] == entry[6] == pos - entry[2], "bad load size")
            programs.append((entry[:2], entry[3:5], entry[7], indices))
        else:
            programs.append((entry[:2], entry[3:]))
    require(not allocated, "unmapped file-backed sections")
    return (header[:5], header[7:], programs), pieces


def tool_identity(note, arch):
    match = re.search(rb"\x00ptxas\x00(Cuda compilation tools,[^\x00]+)\x00Build [^\x00]+\x00([^\x00]+)\x00", note)
    require(b"NVIDIA Corp\0" in note and match and arch.encode() in match[2], "invalid toolkit note")
    return match.groups()


def compare(reference, image, arch):
    header, expected = describe(reference)
    actual, sections = describe(image)
    require(header == actual and list(expected) == list(sections), "different ELF layout or section inventory")
    code = {}
    for name, record in expected.items():
        other = sections[name]
        require(record[:-1] == other[:-1], f"different attributes of {name}")
        if name == TOOL_NOTE:
            require(tool_identity(record[-1], arch) == tool_identity(other[-1], arch), "different tools or flags")
            continue
        require(record[-1] == other[-1], f"different bytes in {name}")
        if name.startswith(".text."):
            require(record[-1], "empty kernel")
            code[name] = sha256(record[-1]).hexdigest()
    require(code and TOOL_NOTE in sections, "incomplete image")
    return code


def check(arch, flags, files, driver, log):
    common = [driver, "--batch", "--cooperative", "-O3", "-arch=" + arch, *flags, *files]
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for name, backend, jobs in (("cli", "ptxas", 1), ("api", "api", 1), ("parallel", "api", 4)):
            subprocess.run([*common, "--assembler", backend, "-j", str(jobs), "-o", name],
                           cwd=work, check=True)
        entries = 0
        for source in files:
            name = source.with_suffix(".cubin").name
            cli, api, parallel = [(work / arm / name).read_bytes() for arm in ("cli", "api", "parallel")]
            require(api == parallel, f"non-deterministic batch output for {name}")
            try:
                code = compare(cli, api, arch)
            except ValueError as error:
                raise ValueError(f"{arch} {name}: {error}") from error
            entries += len(code)
            print(json.dumps(dict(arch=arch, source=source.name, options=flags, text=code,
                                  ptxas=sha256(cli).hexdigest(), api=sha256(api).hexdigest())),
                  file=log, flush=True)
        print(arch, flags, len(files), "modules,", entries, "matching code sections")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="fresh JSONL log")
    parser.add_argument("--arch", nargs="+", choices=ARCHITECTURES, default=ARCHITECTURES)
    args = parser.parse_args()
    sources = sorted((ROOT / "examples").rglob("*.cu"))
    require(sources, "no CUDA examples")
    with args.out.open("x") as log:
        for target in args.arch:
            for options in ([], ["--unroll", "1"]):
                check(target, options, sources, compiler(), log)
