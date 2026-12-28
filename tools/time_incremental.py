"""Pair clean and warm FTLC batch invocations on unchanged sources. No NVCC score."""

import argparse
import json
from math import isfinite
from pathlib import Path
import random
from statistics import median
import subprocess
import tempfile
from time import perf_counter

from time_compile import DEFAULT_PAIRS, MS_PER_SECOND, ORDER_SEED, digest, prepare


def measure(args, work, log):
    sources, env, tools = prepare(args, work)
    if not sources:
        raise ValueError("empty batch")
    expected = {src.stem + ".cubin": digest(args.build / args.arch / src.stem / "ftlc.cubin")
                for src in sources}
    rng = random.Random(ORDER_SEED)
    pairs = []
    modes = ("clean", "warm")
    for number in range(-1, args.pairs):
        rng.shuffle(sources)
        elapsed = {}
        for mode in (modes if number % 2 == 0 else reversed(modes)):
            output = work / f"{mode}-{number}"
            cmd = [*tools["ftlc"], "-arch=" + args.arch, "--batch", "-o", output.name,
                   *(s.name for s in sources)]
            if mode == "warm":
                cmd += ["--cache-dir", "reuse"]
            start = perf_counter()
            result = subprocess.run(cmd, cwd=work, env=env, capture_output=True, text=True)
            ms = MS_PER_SECOND * (perf_counter() - start)
            images = {p.name: digest(p) for p in output.glob("*.cubin")}
            print(json.dumps(dict(pair=number, mode=mode, cmd=cmd, images=images, ms=ms,
                                  stdout=result.stdout, stderr=result.stderr)), file=log, flush=True)
            if (result.returncode or result.stdout or result.stderr or images != expected
                    or not isfinite(ms) or ms <= 0):
                raise ValueError("invalid incremental build, see samples.jsonl")
            elapsed[mode] = ms
        if number >= 0:
            pairs.append(elapsed)
    return dict(median_ms={key: median(r[key] for r in pairs) for key in modes},
                paired_total=median(r["clean"] / r["warm"] for r in pairs), files=len(sources))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", default="sm_89")
    parser.add_argument("--build", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.set_defaults(cooperative=True, no_fmad=False, jobs=1, batch=True, pairs=DEFAULT_PAIRS)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as tmp, (args.out / "samples.jsonl").open("x") as log:
        summary = measure(args, Path(tmp), log)
    text = json.dumps(summary, indent=2)
    (args.out / "summary.json").write_text(text)
    print(text)
