"""Cross-check a complete toolchain matrix and its assembler resource reports."""

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ftlc_cuda.backend import ARCHITECTURES
from ftlc_cuda.source import parse


def verify(directory, targets, nvcc_guard=False):
    modules = {p.name: p for p in (ROOT / "examples").glob("*.cu")}
    if not modules or not targets or len(set(targets)) != len(targets):
        raise ValueError("empty input or duplicate target")
    missing = set()
    for name in modules:
        tools = ["ftlc", "nvcc", "stock"]
        if name == "optional_bias.cu":
            tools.append("guarded")
            if nvcc_guard:
                tools.append("nvguard")
        missing.update((name, arch, key) for arch in targets for key in tools)
    entries, images, spills, registers = Counter(), Counter(), Counter(), Counter()
    for line in (directory / "build.jsonl").read_text().splitlines():
        row = json.loads(line)
        name, arch, key = row["kernel_file"], row["arch"], row["tool"]
        missing.remove((name, arch, key))
        source = modules[name]
        if row["source_sha256"] != sha256(source.read_bytes()).hexdigest():
            raise ValueError(f"source changed: {name}")
        prefix = directory / arch / source.stem / key
        binary = prefix.with_suffix(".cubin").read_bytes()
        if (not binary.startswith(b"\x7fELF") or row["sha256"] != sha256(binary).hexdigest()
                or not math.isfinite(row["seconds"]) or row["seconds"] <= 0):
            raise ValueError(f"invalid build: {prefix}")
        log = prefix.with_suffix(".log").read_text()
        names = re.findall(r"Compiling entry function '([^']+)' for '" + arch + "'", log)
        counts = re.findall(r"Used (\d+) registers", log)
        traffic = re.findall(r"(\d+) bytes spill stores, (\d+) bytes spill loads", log)
        expected = [kernel.name for kernel in parse(source.read_text())]
        if (sorted(names) != sorted(expected) or len(counts) != len(names) or len(traffic) != len(names)
                or any(int(n) <= 0 for n in counts) or re.search(r"FAIL|DIFFERS|fatal|error\s*:", log, re.I)):
            raise ValueError(f"missing resources or failed compilation: {prefix}")
        images[arch] += 1
        entries[arch] += len(names)
        registers[arch] = max(registers[arch], *map(int, counts))
        spills[arch] += sum(bool(int(a) or int(b)) for a, b in traffic)
    if missing:
        raise ValueError(f"missing builds: {sorted(missing)}")
    for arch in targets:
        print(arch, images[arch], "images,", entries[arch], "entries, max", registers[arch],
              "registers,", spills[arch], "entries with spills")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--arch", nargs="+", choices=ARCHITECTURES, default=ARCHITECTURES)
    parser.add_argument("--nvcc-guard", action="store_true")
    args = parser.parse_args()
    verify(args.directory, args.arch, args.nvcc_guard)
