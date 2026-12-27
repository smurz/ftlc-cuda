"""Time sequential .cu to CUBIN CLI pairs on a warm local filesystem. No GPU required."""

import argparse
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import random
import shutil
from statistics import geometric_mean, median
import subprocess
import sys
import tempfile
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
ORDER_SEED = 20261227  # Repeat the same shuffled source order across machines.
DEFAULT_PAIRS = 6  # Three rounds per compiler order, excluding one warm-up per file.
MS_PER_SECOND = 1000


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def sample(work, env, command, dest):
    dest.unlink(missing_ok=True)
    start = perf_counter()
    process = subprocess.run(command, cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    ms = (perf_counter() - start) * MS_PER_SECOND
    if process.returncode or not isfinite(ms) or ms <= 0 or not dest.read_bytes().startswith(b"\x7fELF"):
        raise RuntimeError((command, process.stdout.decode(errors="replace")))
    return dict(ms=ms, sha256=digest(dest), log=process.stdout.decode(errors="replace"))


def benchmark(args, work, log):
    sources = sorted((ROOT / "examples").glob("*.cu"))
    if not sources or args.pairs <= 0 or args.pairs % 2:
        raise ValueError("expected examples and a positive even pair count")
    for f in sources:
        shutil.copyfile(f, work / f.name)
    shutil.copytree(ROOT / "ftlc_cuda", work / "ftlc_cuda", ignore=shutil.ignore_patterns("__pycache__"))
    binary = os.environ.get("FTLC", "ftlc")
    shutil.copyfile(binary if Path(binary).is_file() else shutil.which(binary), work / "ftlc")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", FTLC=str(work / "ftlc"))
    env.pop("PYTHONPATH", None)
    tools = {"ftlc": [sys.executable, "-m", "ftlc_cuda", "-O3"],
             "nvcc": [os.getenv("NVCC", "nvcc"), "-std=c++20", "--cubin", "-O3"]}
    if args.cooperative:
        tools["ftlc"].append("--cooperative")
    if args.no_fmad:
        tools["nvcc"].append("--fmad=false")
    version = subprocess.check_output([tools["nvcc"][0], "--version"], text=True, env=env)
    metadata = dict(nvcc=version, python=sys.version, tools=tools, arch=args.arch, pairs=args.pairs,
                    sources={f.name: digest(f) for f in sources}, ftlc=digest(work / "ftlc"),
                    package={f.name: digest(f) for f in (work / "ftlc_cuda").iterdir() if f.is_file()})
    (args.out / "config.json").write_text(json.dumps(metadata, indent=2))
    rng = random.Random(ORDER_SEED)
    images, runs = {}, {f.name: [] for f in sources}
    for i in range(-1, args.pairs):
        rng.shuffle(sources)
        start = perf_counter()
        for f in sources:
            pair = {}
            for key in (list(tools) if i % 2 == 0 else list(reversed(tools))):
                cmd = [*tools[key], "-arch=" + args.arch, f.name, "-o", key + ".cubin"]
                row = sample(work, env, cmd, work / cmd[-1])
                print(json.dumps(dict(file=f.name, pair=i, tool=key, **row)), file=log, flush=True)
                if images.setdefault((f.name, key), row["sha256"]) != row["sha256"]:
                    raise ValueError(f"inconsistent binary for {key} {f.name}")
                pair[key] = row["ms"]
            if i >= 0:
                runs[f.name].append(pair)
        print("warm-up" if i < 0 else f"pair {i}", round(perf_counter()-start, 2), "s", flush=True)
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--arch", default="sm_89")
    parser.add_argument("--pairs", type=int, default=DEFAULT_PAIRS)
    parser.add_argument("--cooperative", action="store_true", help="measure cooperative FTLC lowering")
    parser.add_argument("--no-fmad", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as temp, (args.out / "samples.jsonl").open("x") as file:
        runs = benchmark(args, Path(temp), file)
    ratios = []
    for name, rows in runs.items():
        ratio = median(r["nvcc"] / r["ftlc"] for r in rows)
        ratios.append(ratio)
        print(name, f"{ratio:.3f}x")
    totals = {key: [sum(rows[i][key] for rows in runs.values()) for i in range(args.pairs)]
              for key in ("nvcc", "ftlc")}
    combined = median(a/b for a, b in zip(totals["nvcc"], totals["ftlc"], strict=True))
    result = dict(median_ms={k: median(t) for k, t in totals.items()}, paired_total=combined,
                  file_geomean=geometric_mean(ratios), files=len(ratios))
    (args.out / "summary.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
