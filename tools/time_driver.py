"""Time clean C17 driver builds and check the PTX emitted by each executable."""

import argparse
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

from time_compile import DEFAULT_PAIRS, MS_PER_SECOND, ROOT, digest

sys.path.insert(0, str(ROOT))
from benchmarks.native import FTLC_SHA256


def measure(work, out):
    shutil.copytree(ROOT / "src", work / "src")
    shutil.copyfile(ROOT / "Makefile", work / "Makefile")
    path = os.environ.get("FTLC", "ftlc")
    frontend = work / "ftlc"
    shutil.copyfile(path if Path(path).is_file() else shutil.which(path), frontend)
    if digest(frontend) != FTLC_SHA256:
        raise ValueError("expected the pinned Linux FTLC release")
    frontend.chmod(0o500)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", FTLC=str(frontend))
    compilers = {"ftlc": str(frontend), "gcc": shutil.which("gcc")}
    versions = {name: subprocess.check_output([exe, "--version"], text=True).splitlines()[0]
                for name, exe in compilers.items()}
    sources = {p.name: digest(p) for p in (work / "src").iterdir() if p.is_file()}
    config = dict(versions=versions, sources=sources, makefile=digest(work / "Makefile"),
                  pairs=DEFAULT_PAIRS, frontend=digest(frontend))
    (out / "config.json").write_text(json.dumps(config, indent=2))
    example = ROOT / "examples" / "softmax.cu"
    executable, ptx = work / "driver", work / "softmax.ptx"
    pairs = []
    expected = None
    with (out / "samples.jsonl").open("x") as log:
        for pair in range(-1, DEFAULT_PAIRS):
            elapsed = {}
            for tool in (compilers if pair % 2 == 0 else reversed(compilers)):
                executable.unlink(missing_ok=True)
                command = ["make", "-B", "CC=" + compilers[tool], "CFLAGS=-O3 -std=c17", "OUTPUT=driver"]
                start = perf_counter()
                result = subprocess.run(command, env=env, cwd=work, text=True, capture_output=True)
                ms = (perf_counter() - start) * MS_PER_SECOND
                if result.returncode or not isfinite(ms) or ms <= 0:
                    raise ValueError((command, result.stderr))
                ptx.unlink(missing_ok=True)
                subprocess.run([executable, example, "--cooperative", "--ptx", "-o", ptx],
                               env=env, cwd=work, check=True)
                value = digest(ptx)
                print(json.dumps(dict(pair=pair, tool=tool, command=command, ms=ms, log=result.stdout,
                                      warnings=result.stderr, binary=digest(executable), ptx=value)),
                      file=log, flush=True)
                if expected is None:
                    expected = value
                if expected != value or "ftlc_scalar:" not in ptx.read_text():
                    raise ValueError("inconsistent softmax PTX or missing cooperative path")
                elapsed[tool] = ms
            if pair >= 0:
                pairs.append(elapsed)
    return dict(median_ms={k: median(r[k] for r in pairs) for k in compilers},
                paired_total=median(r["gcc"] / r["ftlc"] for r in pairs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    with tempfile.TemporaryDirectory() as directory:
        summary = measure(Path(directory), args.out)
    text = json.dumps(summary, indent=2)
    (args.out / "summary.json").write_text(text)
    print(text)
