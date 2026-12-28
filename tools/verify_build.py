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
sys.path.insert(0, str(ROOT / "tests/reference"))
from ftlc_cuda.backend import ARCHITECTURES
from ftlc_cuda.source import parse


# The complete example build must exercise all 40 rules in cooperative mode.
SCHEDULES = dict(block_reverse="reverse_tile", block_scan="inclusive_scan", csr_spmv="sparse_dot",
                 row_dot="row_dot", row_distance2="row_distance2", row_l1="row_l1",
                 row_max_abs="row_max_abs", partial_sums="strided_sum", histogram="histogram",
                 matmul="matmul", matvec="matvec", row_norm2="row_norm", row_max="row_max",
                 softmax="normalize_exp", transpose="transpose")
SCHEDULES.update({name: name for name in (
    "row_l1_distance", "row_linf_distance", "row_abs_dot", "row_relu_sum", "row_relu_norm2",
    "row_moment3", "row_moment4", "row_weighted_norm2", "row_sum_min", "row_sum_max",
    "column_norm2", "column_dot", "column_distance2",
    "column_l1", "column_max_abs", "column_l1_distance",
    "column_linf_distance", "column_abs_dot", "column_relu_sum",
    "column_relu_norm2", "column_moment3", "column_moment4",
    "column_weighted_norm2", "column_sum_min", "column_sum_max")})


def verify(directory, targets, nvcc_guard=False, cooperative=False):
    examples = ROOT / "examples"
    modules = {p.relative_to(examples).as_posix(): p for folder in (examples, examples / "extra")
               for p in folder.glob("*.cu")}
    if not modules or not targets or len(set(targets)) != len(targets):
        raise ValueError("empty input or duplicate target")
    missing = set()
    pending = {arch: SCHEDULES.copy() for arch in targets} if cooperative else {}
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
        prefix = directory / arch / Path(name).with_suffix("") / key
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
        if cooperative and key == "ftlc":
            chosen = re.findall(r"^cooperative schedule (\w+) -> (\w+)$", log, re.MULTILINE)
            if "--cooperative" not in row["options"] or "--fallback-nvcc" in row["options"]:
                raise ValueError(f"wrong compilation flags: {prefix}")
            for entry, rule in chosen:
                if entry not in names or pending[arch].pop(entry, None) != rule:
                    raise ValueError(f"unexpected cooperative lowering: {prefix}, {entry} -> {rule}")
        images[arch] += 1
        entries[arch] += len(names)
        registers[arch] = max(registers[arch], *map(int, counts))
        spills[arch] += sum(bool(int(a) or int(b)) for a, b in traffic)
    if missing:
        raise ValueError(f"missing builds: {sorted(missing)}")
    for arch, rules in pending.items():
        if rules:
            raise ValueError(f"missing schedules for {arch}: {sorted(rules)}")
    for arch in targets:
        print(arch, images[arch], "images,", entries[arch], "entries, max", registers[arch],
              "registers,", spills[arch], "entries with spills")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--arch", nargs="+", choices=ARCHITECTURES, default=ARCHITECTURES)
    parser.add_argument("--nvcc-guard", action="store_true")
    parser.add_argument("--cooperative", action="store_true", help="require every guarded schedule")
    args = parser.parse_args()
    verify(args.directory, args.arch, args.nvcc_guard, args.cooperative)
