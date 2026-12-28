"""Time serial or matched-concurrency .cu to CUBIN CLI pairs on a warm local filesystem. No GPU required."""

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
    return dict(ms=ms, command=command, sha256=digest(dest), log=process.stdout.decode(errors="replace"))


def prepare(args, work):
    sources = sorted((ROOT / "examples").glob("*.cu"))
    if not sources or args.pairs <= 0 or args.pairs % 2:
        raise ValueError("expected examples and a positive even pair count")
    for f in sources:
        shutil.copyfile(f, work / f.name)
    sys.path.insert(0, str(ROOT))
    from benchmarks.native import compiler
    native = work / "ftlc-cuda"
    shutil.copy2(compiler(), native)
    native.chmod(0o500)
    binary = os.environ.get("FTLC", "ftlc")
    shutil.copyfile(binary if Path(binary).is_file() else shutil.which(binary), work / "ftlc")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", FTLC=str(work / "ftlc"))
    env.pop("PYTHONPATH", None)
    tools = {"ftlc": [str(native), "-O3"],
             "nvcc": [os.getenv("NVCC", "nvcc"), "-std=c++20", "--cubin", "-O3"]}
    if args.cooperative:
        tools["ftlc"].append("--cooperative")
    if getattr(args, "unroll", None) is not None:
        tools["ftlc"].extend(["--unroll", str(args.unroll)])
    if args.no_fmad:
        tools["nvcc"].append("--fmad=false")
    version = subprocess.check_output([tools["nvcc"][0], "--version"], text=True, env=env)
    metadata = dict(nvcc=version, python=sys.version, tools=tools, arch=args.arch, pairs=args.pairs,
                    sources={f.name: digest(f) for f in sources}, ftlc=digest(work / "ftlc"),
                    driver=digest(native), package={f.name: digest(f) for f in (ROOT / "src").iterdir() if f.is_file()})
    metadata["batch"] = args.batch
    metadata["jobs"] = args.jobs
    (args.out / "config.json").write_text(json.dumps(metadata, indent=2))
    return sources, env, tools


def benchmark(args, work, log):
    sources, env, tools = prepare(args, work)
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


def run_batch(command, folder, env, jobs):
    def run(cmd):
        return subprocess.run(cmd, cwd=folder, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

    if jobs == 1:
        return [run(command)]
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(run, command))


def batch_benchmark(args, work, log):
    """Use the same file concurrency limit on both sides. Compare with serial images."""
    sources, env, tools = prepare(args, work)
    arch = "-arch=" + args.arch
    expected = {}
    for source in sources:
        for key, tool in tools.items():
            dest = work / (key + ".cubin")
            row = sample(work, env, [*tool, arch, source.name, "-o", dest.name], dest)
            expected[key, source.name] = row["sha256"]
            print(json.dumps(dict(file=source.name, tool=key, **row)), file=log, flush=True)

    rng = random.Random(ORDER_SEED)
    runs = []
    for i in range(-1, args.pairs):
        rng.shuffle(sources)
        elapsed = {}
        for key in (list(tools) if i % 2 == 0 else list(reversed(tools))):
            # NVCC writes one CUBIN per source in the current directory.
            folder = work / f"{key}-{i}"
            folder.mkdir()
            names = [source.name for source in sources]
            for name in names:
                shutil.copyfile(work / name, folder / name)
            if key == "ftlc":
                options, output = ["--batch", "-o", "images"], folder / "images"
            else:
                options, output = [], folder
            command = [*tools[key], arch, *options, *names]
            processes = 1
            if args.jobs > 1:
                if key == "ftlc":
                    command.extend(["--jobs", str(args.jobs)])
                else:
                    processes = args.jobs
                    command = [[*tools[key], arch, name] for name in names]
            start = perf_counter()
            procs = run_batch(command, folder, env, processes)
            ms = (perf_counter() - start) * MS_PER_SECOND
            images = {f.name: digest(f) for f in output.glob("*.cubin")}
            print(json.dumps(dict(pair=i, tool=key, command=command, ms=ms, images=images,
                                  log="\n".join(p.stdout.decode(errors="replace") for p in procs))),
                  file=log, flush=True)
            reference = {f.stem + ".cubin": expected[key, f.name] for f in sources}
            if any(p.returncode for p in procs) or images != reference or not isfinite(ms) or ms <= 0:
                raise ValueError(f"failed or changed {key} batch {i}, see samples.jsonl")
            elapsed[key] = ms
        print("warm-up" if i < 0 else f"pair {i}", elapsed, flush=True)
        if i >= 0:
            runs.append(elapsed)
    speedups = [r["nvcc"] / r["ftlc"] for r in runs]
    return dict(median_ms={k: median(r[k] for r in runs) for k in tools},
                paired_total=median(speedups), files=len(sources), speedups=speedups)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--arch", default="sm_89")
    parser.add_argument("--pairs", type=int, default=DEFAULT_PAIRS)
    parser.add_argument("--cooperative", action="store_true", help="measure cooperative FTLC lowering")
    parser.add_argument("--unroll", type=int, choices=(1, 2, 4, 8, 16, 32), help="separate loop ablation")
    parser.add_argument("--batch", action="store_true", help="time one complete build")
    parser.add_argument("--jobs", type=int, default=1, help="limit concurrent sources in both batch builds")
    parser.add_argument("--no-fmad", action="store_true")
    args = parser.parse_args()
    if args.jobs < 1 or (not args.batch and args.jobs != 1):
        parser.error("parallel timing requires --batch and a positive job count")
    args.out.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as temp, (args.out / "samples.jsonl").open("x") as file:
        if args.batch:
            result = batch_benchmark(args, Path(temp), file)
        else:
            result = file_summary(benchmark(args, Path(temp), file))
    (args.out / "summary.json").write_text(json.dumps(result, indent=2))
    print(result)


def file_summary(runs):
    ratios = []
    for name, rows in runs.items():
        ratio = median(r["nvcc"] / r["ftlc"] for r in rows)
        ratios.append(ratio)
        print(name, f"{ratio:.3f}x")
    totals = {key: [sum(r[key] for r in pair) for pair in zip(*runs.values(), strict=True)]
              for key in ("nvcc", "ftlc")}
    combined = median(a/b for a, b in zip(totals["nvcc"], totals["ftlc"], strict=True))
    return dict(median_ms={k: median(t) for k, t in totals.items()}, paired_total=combined,
                file_geomean=geometric_mean(ratios), files=len(ratios))


if __name__ == "__main__":
    main()
