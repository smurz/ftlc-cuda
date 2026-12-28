"""Build equivalent pipeline CUBINs and record alternating cold CLI invocations."""

import argparse
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter

from . import SUITES
from ..native import compiler

ROOT = Path(__file__).resolve().parents[2]
MODULE = "elementwise.cu"
TOOLS = ("ftlc", "stock")
ROUNDS = 6  # Three trials per order and a separate warm-up.
MS_PER_SECOND = 1000


def digest(data):
    return sha256(data).hexdigest()


def sources(suite="fusion"):
    base = (ROOT / "examples" / MODULE).read_bytes()
    manual = "manual.cu"
    if suite in ("map-reduce", "indexed"):
        base += b"\n" + (ROOT / "examples/grid_stride.cu").read_bytes()
        manual = "manual_reduction.cu"
    if suite == "indexed":
        base += b"\n" + (ROOT / "examples/indexed.cu").read_bytes()
        manual = "manual_indexed.cu"
    if suite == "normalized":
        for source in ("indexed", "softmax"):
            base += b"\n" + (ROOT / "examples" / (source + ".cu")).read_bytes()
        manual = "manual_normalized.cu"
    return dict(ftlc=base, stock=base + b"\n" + Path(__file__).with_name(manual).read_bytes())


def options(arch, suite="fusion"):
    flags = [arg for key, stages in SUITES[suite].items() for arg in ("--fuse", key + "=" + ",".join(stages))]
    return dict(ftlc=["-O3", "--cooperative", *flags, "-arch=" + arch],
                stock=["-std=c++20", "--cubin", "-O3", "-arch=" + arch])


def order(i):
    return TOOLS if i % 2 == 0 else TOOLS[::-1]


def build(out, arch, timed, suite="fusion"):
    out.mkdir(parents=True)
    data, flags = sources(suite), options(arch, suite)
    tools = dict(ftlc="./ftlc-cuda", stock=os.environ.get("NVCC", "nvcc"))
    config = dict(suite=suite, arch=arch, inputs={k: digest(v) for k, v in data.items()}, flags=flags, binaries={},
                  tools=tools, python=sys.version, rounds=ROUNDS if timed else 0)
    with tempfile.TemporaryDirectory() as folder, (out / "samples.jsonl").open("x") as log:
        work = Path(folder)
        shutil.copy2(compiler(), work / "ftlc-cuda")
        (work / "ftlc-cuda").chmod(0o500)
        config["driver_sha256"] = digest((work / "ftlc-cuda").read_bytes())
        shutil.copyfile(os.environ["FTLC"], work / "ftlc")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", FTLC=str(work / "ftlc"))
        env.pop("PYTHONPATH", None)
        config["nvcc"] = subprocess.check_output([tools["stock"], "--version"], env=env, text=True)
        for i in range(-1, config["rounds"]):
            for key in order(i):
                (work / MODULE).write_bytes(data[key])
                target = work / (key + ".cubin")
                target.unlink(missing_ok=True)
                cmd = [tools[key], *flags[key], MODULE, "-o", target.name]
                start = perf_counter()
                proc = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True)
                elapsed = (perf_counter() - start) * MS_PER_SECOND
                diagnostic = proc.stdout + proc.stderr
                if proc.returncode or diagnostic.strip():
                    raise ValueError(f"compiler failed or produced diagnostics: {key} {diagnostic}")
                binary = target.read_bytes()
                if not binary.startswith(b"\x7fELF") or not isfinite(elapsed) or elapsed <= 0:
                    raise ValueError("invalid build")
                checksum = digest(binary)
                if i == -1:
                    (out / target.name).write_bytes(binary)
                    config["binaries"][key] = checksum
                elif checksum != config["binaries"][key]:
                    raise ValueError("image changed")
                print(json.dumps(dict(pair=i, tool=key, command=cmd, sha256=checksum, ms=elapsed)),
                      file=log, flush=True)
        # Inspect the same lowering outside both compiler clocks.
        (work / MODULE).write_bytes(data["ftlc"])
        subprocess.run([tools["ftlc"], *flags["ftlc"], "--ptx", MODULE, "-o", str(out / "device.ptx")],
                       cwd=work, env=env, check=True)
    (out / "build.json").write_text(json.dumps(config, indent=2))
    verify(out, timed)


def verify(out, timed=False):
    config = json.loads((out / "build.json").read_text())
    arch = config["arch"]
    suite = config.get("suite", "fusion")
    if (config["inputs"] != {k: digest(v) for k, v in sources(suite).items()} or config["flags"] != options(arch, suite)
            or config["rounds"] not in (0, ROUNDS) or (timed and config["rounds"] != ROUNDS)):
        raise ValueError("changed inputs, flags or round count")
    for key in TOOLS:
        binary = (out / (key + ".cubin")).read_bytes()
        if not binary.startswith(b"\x7fELF") or digest(binary) != config["binaries"][key]:
            raise ValueError("missing or altered image")
    ptx = (out / "device.ptx").read_text()
    for key, stages in SUITES[suite].items():
        body = ptx.split(".visible .entry " + key + "(")[1].split("}")[0]
        reads = 3 if "squared_error" in stages else 2  # Two mix inputs and an optional target.
        reads += stages.count("gather") + stages.count("scatter")
        writes = 1
        if stages[-1] == "softmax":
            from tests.reference.ftlc_cuda.warp import DENSE_GROUP, DENSE_LIMIT, NARROW_LIMIT
            # Both warp paths and the three traversals of the scalar fallback.
            fragments = (NARROW_LIMIT + DENSE_LIMIT) // DENSE_GROUP
            reads *= fragments + 3
            writes += fragments
        if body.count("st.global.") != writes or body.count("ld.global.") != reads:
            raise ValueError("unexpected memory traffic for " + key)
    rows = iter(json.loads(line) for line in (out / "samples.jsonl").read_text().splitlines())
    samples = {key: [] for key in TOOLS}
    for i in range(-1, config["rounds"]):
        for key in order(i):
            row = next(rows)
            cmd = [config["tools"][key], *options(arch, suite)[key], MODULE, "-o", key + ".cubin"]
            if (row["command"] != cmd or (row["pair"], row["tool"]) != (i, key)
                    or row["sha256"] != config["binaries"][key] or not isfinite(row["ms"]) or row["ms"] <= 0):
                raise ValueError("invalid compilation sample")
            if i >= 0:
                samples[key].append(row["ms"])
    if next(rows, None) is not None:
        raise ValueError("extra sample")
    if timed:
        ratios = [a / b for a, b in zip(samples["stock"], samples["ftlc"], strict=True)]
        print({key: median(s) for key, s in samples.items()}, "ms", median(ratios), "x")
    return config


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arch", default="sm_89")
    parser.add_argument("--time", action="store_true", help="measure six compiler pairs")
    parser.add_argument("--suite", choices=SUITES, default="fusion")
    args = parser.parse_args()
    build(args.out.resolve(), args.arch, args.time, args.suite)
