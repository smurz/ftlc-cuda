"""Verify alternating full-batch compiler timings against a measured FTLC build."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import re
from statistics import median
import sys

from time_compile import DEFAULT_PAIRS, ORDER_SEED, ROOT

sys.path.insert(0, str(ROOT))
from ftlc_cuda.cli import FTLC_SHA256

MIN_SPEEDUP = 5.0  # Lower bound of the 0.5 compilation target.
MODULES = 17  # Original example corpus.
TOOLS = ("ftlc", "nvcc")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def inventory(directory, sources):
    selected = directory.glob("*.cu") if sources else directory.iterdir()
    return {f.name: sha256(f.read_bytes()).hexdigest() for f in selected if f.is_file()}


def verify(directory, build):
    config = json.loads((directory / "config.json").read_text())
    rows = iter(json.loads(line) for line in (directory / "samples.jsonl").read_text().splitlines())
    sources = inventory(ROOT / "examples", True)
    names = sorted(sources)
    tools = config["tools"]
    count = config["pairs"]
    arch = config["arch"]
    require(config["batch"] and count >= DEFAULT_PAIRS and count % 2 == 0, "need balanced batch trials")
    require(len(names) == MODULES and config["sources"] == sources, "changed corpus")
    require(config["ftlc"] == FTLC_SHA256 and config["package"] == inventory(ROOT / "ftlc_cuda", False),
            "changed compiler")
    require(tools["ftlc"][1:] == ["-m", "ftlc_cuda", "-O3", "--cooperative"], "unexpected FTLC flags")
    require(tools["nvcc"][1:] == ["-std=c++20", "--cubin", "-O3"], "unexpected NVCC flags")
    require(config["nvcc"].strip() and config["python"].strip(), "missing tool versions")

    def read(tool):
        row = next(rows, {})
        require(row.get("tool") == tool and math.isfinite(row["ms"]) and row["ms"] > 0, "invalid sample")
        require(not re.search(r"FAIL|DIFFERS|fatal|error\s*:", row["log"], re.I), "compiler error")
        return row

    expected = {tool: {} for tool in TOOLS}
    for name in names:
        for tool in TOOLS:
            row = read(tool)
            digest = row["sha256"]
            stem = Path(name).stem
            require(row["file"] == name and re.fullmatch("[0-9a-f]{64}", digest), "bad reference")
            if tool == "ftlc":
                binary = (build / arch / stem / "ftlc.cubin").read_bytes()
                require(binary.startswith(b"\x7fELF") and sha256(binary).hexdigest() == digest,
                        f"FTLC image mismatch for {name}")
            expected[tool][stem + ".cubin"] = digest

    rng = random.Random(ORDER_SEED)
    samples = {tool: [] for tool in TOOLS}
    for i in range(-1, count):
        rng.shuffle(names)
        for tool in (TOOLS if i % 2 == 0 else reversed(TOOLS)):
            row = read(tool)
            options = ["--batch", "-o", "images"] if tool == "ftlc" else []
            command = [*tools[tool], "-arch=" + arch, *options, *names]
            require(row["pair"] == i and row["command"] == command, "altered batch or order")
            require(row["images"] == expected[tool], "missing or altered image")
            if i >= 0:
                samples[tool].append(row["ms"])
    require(next(rows, None) is None, "extra sample")
    ratios = [n / f for n, f in zip(samples["nvcc"], samples["ftlc"], strict=True)]
    result = dict(median_ms={k: median(v) for k, v in samples.items()}, paired_total=median(ratios),
                  files=len(names), speedups=ratios)
    require(result == json.loads((directory / "summary.json").read_text()), "summary mismatch")
    print(json.dumps(result, indent=2))
    require(result["paired_total"] >= MIN_SPEEDUP, "compilation target missed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--build", required=True, type=Path)
    args = parser.parse_args()
    verify(args.directory, args.build)
