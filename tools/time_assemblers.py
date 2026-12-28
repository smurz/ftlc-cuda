"""Time a released PTXAS driver against the API build on the original serial batch."""

import argparse
import json
import os
from pathlib import Path
import random
from statistics import median
import subprocess
import tempfile
from time import perf_counter

from compare_assemblers import ROOT, compare, compiler, require
from time_compile import DEFAULT_PAIRS, MS_PER_SECOND, ORDER_SEED, digest

ARCH = "sm_89"
RELEASE_SHA = "d9555a724b72239f09082d839546a79b0a77dc4d9da126eb54f2e049a5bb1f3a"  # Linux 0.8.0


def measure(release, log, work):
    candidate = compiler()
    require(digest(release) == RELEASE_SHA, "expected the released 0.8.0 binary")
    sources = sorted((ROOT / "examples").glob("*.cu"))
    require(len(sources) == 17, "incomplete corpus")
    tools = {"release": [str(release.resolve())], "api": [str(candidate), "--assembler", "api"]}
    print(json.dumps(dict(drivers={key: digest(Path(cmd[0])) for key, cmd in tools.items()},
                          sources={f.name: digest(f) for f in sources})), file=log)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
    for key in ("FTLC", "PTXAS"):
        if key in env and Path(env[key]).is_file():
            env[key] = str(Path(env[key]).resolve())
    rng = random.Random(ORDER_SEED)
    times, expected = [], {}
    for trial in range(-1, DEFAULT_PAIRS):
        rng.shuffle(sources)
        images, elapsed = {}, {}
        for arm in (list(tools) if trial % 2 == 0 else list(reversed(tools))):
            dest = work / f"{trial}-{arm}"
            cmd = [*tools[arm], "--batch", "-O3", "--cooperative", "-arch=" + ARCH, "-o", str(dest),
                   *map(str, sources)]
            start = perf_counter()
            result = subprocess.run(cmd, env=env, capture_output=True, check=True)
            elapsed[arm] = (perf_counter() - start) * MS_PER_SECOND
            require(elapsed[arm] > 0, "invalid timer")
            hashes = {f.name: digest(f) for f in dest.iterdir()}
            require(len(hashes) == len(sources) and hashes == expected.setdefault(arm, hashes),
                    "inconsistent batch")
            images[arm] = dest
            print(json.dumps(dict(trial=trial, arm=arm, command=cmd, ms=elapsed[arm], images=hashes,
                                  log=result.stderr.decode())), file=log, flush=True)
        if trial < 0:
            for src in sources:
                name = src.with_suffix(".cubin").name
                compare((images["release"] / name).read_bytes(), (images["api"] / name).read_bytes(), ARCH)
        else:
            times.append(elapsed)
    return dict(median_ms={k: median(t[k] for t in times) for k in tools},
                paired_total=median(t["release"] / t["api"] for t in times))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    with (args.out / "samples.jsonl").open("x") as log, tempfile.TemporaryDirectory() as tmp:
        result = measure(args.release, log, Path(tmp))
    (args.out / "summary.json").write_text(json.dumps(result, indent=2))
    print(result)
    require(result["paired_total"] > 1, "API build did not improve on the release")
