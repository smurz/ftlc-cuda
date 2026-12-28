"""Verify alternating single-file or full-batch compiler timings against a measured FTLC build."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import re
from statistics import median
import sys

from time_compile import DEFAULT_PAIRS, ORDER_SEED, ROOT, file_summary

sys.path.insert(0, str(ROOT))
from benchmarks.native import compiler, FTLC_SHA256

BATCH_GOAL = 12.0  # Serial 0.9 target, no cached intermediates.
PARALLEL_GOAL = 7.0  # Matched four-worker builds.
PARALLEL_JOBS = 4
FILE_GOAL = 4.0  # Separate CLI invocations per translation unit.
MODULES = 17  # Original example corpus.
TOOLS = ("ftlc", "nvcc")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def inventory(directory, sources):
    selected = directory.glob("*.cu") if sources else directory.iterdir()
    return {f.name: sha256(f.read_bytes()).hexdigest() for f in selected if f.is_file()}


def verify(directory, build, jobs=1, unroll=None):
    config = json.loads((directory / "config.json").read_text())
    rows = iter(json.loads(line) for line in (directory / "samples.jsonl").read_text().splitlines())
    sources = inventory(ROOT / "examples", True)
    names = sorted(sources)
    tools = config["tools"]
    count = config["pairs"]
    arch = config["arch"]
    require(isinstance(config["batch"], bool) and count >= DEFAULT_PAIRS and count % 2 == 0,
            "need balanced trials")
    require(jobs > 0 and config.get("jobs", 1) == jobs and (config["batch"] or jobs == 1),
            "mismatched concurrency")
    require(len(names) == MODULES and config["sources"] == sources, "changed corpus")
    require(config["ftlc"] == FTLC_SHA256 and config["package"] == inventory(ROOT / "src", False)
            and config["driver"] == sha256(compiler().read_bytes()).hexdigest(),
            "changed compiler")
    flags = ["-O3", "--cooperative"]
    if unroll is not None:
        flags.extend(["--unroll", str(unroll)])
    require(tools["ftlc"][1:] == flags, "unexpected FTLC flags")
    require(tools["nvcc"][1:] == ["-std=c++20", "--cubin", "-O3"], "unexpected NVCC flags")
    require(config["nvcc"].strip() and config["python"].strip(), "missing tool versions")

    def read(tool):
        row = next(rows, {})
        require(row.get("tool") == tool and math.isfinite(row["ms"]) and row["ms"] > 0, "invalid sample")
        require(not re.search(r"FAIL|DIFFERS|fatal|error\s*:", row["log"], re.I), "compiler error")
        return row

    def check_ftlc(name, digest):
        binary = (build / arch / Path(name).stem / "ftlc.cubin").read_bytes()
        require(binary.startswith(b"\x7fELF") and sha256(binary).hexdigest() == digest,
                f"FTLC image mismatch for {name}")

    if config["batch"]:
        result = batches(names, tools, count, arch, read, check_ftlc, jobs)
        goal = {1: BATCH_GOAL, PARALLEL_JOBS: PARALLEL_GOAL}.get(jobs)
    else:
        result = individual(names, tools, count, arch, read, check_ftlc)
        goal = FILE_GOAL
    require(next(rows, None) is None, "extra sample")
    require(result == json.loads((directory / "summary.json").read_text()), "summary mismatch")
    print(json.dumps(result, indent=2))
    if goal is None:
        print(f"Separate {jobs}-job comparison, excluded from the serial gates")
        require(result["paired_total"] > 1, "parallel build did not improve on NVCC")
    else:
        require(result["paired_total"] >= goal, "compilation target missed")


def individual(names, tools, count, arch, read, check_ftlc):
    rng = random.Random(ORDER_SEED)
    samples = {name: [] for name in names}
    digests = {}
    for i in range(-1, count):
        rng.shuffle(names)
        for name in names:
            pair = {}
            for tool in (TOOLS if i % 2 == 0 else reversed(TOOLS)):
                row = read(tool)
                cmd = [*tools[tool], "-arch=" + arch, name, "-o", tool + ".cubin"]
                require(row["file"] == name and row["pair"] == i and row["command"] == cmd,
                        "altered file or order")
                digest = row["sha256"]
                require(re.fullmatch("[0-9a-f]{64}", digest) and
                        digests.setdefault((tool, name), digest) == digest, "changed image")
                if i < 0 and tool == "ftlc":
                    check_ftlc(name, digest)
                pair[tool] = row["ms"]
            if i >= 0:
                samples[name].append(pair)
    return file_summary(samples)


def batches(names, tools, count, arch, read, check_ftlc, jobs):
    expected = {tool: {} for tool in TOOLS}
    for name in names:
        for tool in TOOLS:
            row = read(tool)
            require(row["command"] == [*tools[tool], "-arch=" + arch, name, "-o", tool + ".cubin"],
                    "unexpected reference command")
            digest = row["sha256"]
            stem = Path(name).stem
            require(row["file"] == name and re.fullmatch("[0-9a-f]{64}", digest), "bad reference")
            if tool == "ftlc":
                check_ftlc(name, digest)
            expected[tool][stem + ".cubin"] = digest

    rng = random.Random(ORDER_SEED)
    samples = {tool: [] for tool in TOOLS}
    for i in range(-1, count):
        rng.shuffle(names)
        for tool in (TOOLS if i % 2 == 0 else reversed(TOOLS)):
            row = read(tool)
            options = ["--batch", "-o", "images"] if tool == "ftlc" else []
            command = [*tools[tool], "-arch=" + arch, *options, *names]
            if jobs > 1:
                if tool == "ftlc":
                    command.extend(["--jobs", str(jobs)])
                else:
                    command = [[*tools[tool], "-arch=" + arch, name] for name in names]
            require(row["pair"] == i and row["command"] == command, "altered batch or order")
            require(row["images"] == expected[tool], "missing or altered image")
            if i >= 0:
                samples[tool].append(row["ms"])
    ratios = [n / f for n, f in zip(samples["nvcc"], samples["ftlc"], strict=True)]
    return dict(median_ms={k: median(v) for k, v in samples.items()}, paired_total=median(ratios),
                files=len(names), speedups=ratios)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--build", required=True, type=Path)
    parser.add_argument("--unroll", type=int, choices=(1, 2, 4, 8, 16, 32), help="require this ablation")
    parser.add_argument("--jobs", type=int, default=1, help="expected concurrency for a parallel comparison")
    args = parser.parse_args()
    verify(args.directory, args.build, args.jobs, args.unroll)
