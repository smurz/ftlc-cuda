"""Compile a bounded search on Linux and select an opt-in profile on the target GPU."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import geometric_mean, median
import subprocess

from .native import ARCHITECTURES, compiler
from tests.reference.ftlc_cuda.tuning import validate

ROOT = Path(__file__).resolve().parents[1]
# Each bundle tests one setting per independent schedule. Other rules keep their defaults.
ENTRIES = {"csr_spmv": ("csr_spmv", "sparse_dot"), "grid_stride": ("grid_stride", "strided_sum"),
           "matvec": ("matrix", "matvec"), "matmul": ("matrix", "matmul"), "softmax": ("softmax", "normalize_exp")}
TRIALS = {
    "default": {},
    "compact": {"sparse_dot": dict(group=8, depth=8), "strided_sum": dict(depth=8),
                "matvec": dict(fragments=2, unroll=16), "matmul": dict(depth=4, unroll=16),
                "normalize_exp": dict(group=4)},
    "wide": {"sparse_dot": dict(group=32, depth=4), "strided_sum": dict(depth=32),
             "matvec": dict(fragments=4), "matmul": dict(depth=16), "normalize_exp": dict(group=16)},
    "balanced": {"sparse_dot": dict(group=16, depth=6), "matvec": dict(fragments=2),
                 "matmul": dict(depth=4)},
}
MIN_GAIN = 1.03  # Reject marginal improvements in this short search.
MIN_RATIO = 1 / 1.05  # Cap the slowdown of any included size at five percent.
SEEDS = (820219, 832507)  # Independent search and confirmation inputs.
REPEATS = 3  # Complete rotations and reverse rotations, per input seed.
DEFAULT_SIZES = ("edge", "small", "large")


def write(path, value):
    with path.open("x", encoding="utf8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def inventory(folder):
    sources = sorted({source for source, _ in ENTRIES.values()})
    return dict(inputs={name: digest(ROOT / "examples" / (name + ".cu")) for name in sources},
                images={f"{trial}/{name}": digest(folder / trial / (name + ".cubin"))
                        for trial in TRIALS for name in sources})


def build(folder, arch):
    folder.mkdir(parents=True)
    sources = sorted({source for source, _ in ENTRIES.values()})
    for trial, settings in TRIALS.items():
        profile = folder / (trial + ".json")
        write(profile, {"arch": arch, "schedules": settings})
        cmd = [str(compiler()), "--cooperative", "--batch", "--tuning-profile",
               str(profile), "-arch=" + arch, "-o", str(folder / trial), "-v"]
        with (folder / (trial + ".log")).open("x") as log:
            subprocess.run([*cmd, *(f"examples/{name}.cu" for name in sources)], check=True,
                           cwd=ROOT, stdout=log, stderr=log)
        chosen = (folder / (trial + ".log")).read_text()
        for _, rule in ENTRIES.values():
            if " -> " + rule + "\n" not in chosen:
                raise ValueError(f"schedule {rule} missing in {trial}")
    write(folder / "manifest.json", dict(arch=arch, trials=TRIALS, **inventory(folder)))


def check(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    arch = manifest["arch"]
    if arch not in ARCHITECTURES or manifest != dict(arch=arch, trials=TRIALS, **inventory(folder)):
        raise ValueError("changed trial inputs or compiler output")
    for name, settings in TRIALS.items():
        if validate(json.loads((folder / (name + ".json")).read_text()), arch) != settings:
            raise ValueError("changed trial profile")
    return arch


def measure(driver, case, images):
    from .buffers import Buffers
    from .run import DEFAULT_BATCH, orders

    with ExitStack() as stack:
        buffers = Buffers(driver, stack, case)
        graphs = {}
        for name, image in images.items():
            function = driver.function(stack, image, case.entry)
            buffers.reset()
            driver.launch(function, case, buffers.params)
            driver.call("cuStreamSynchronize", driver.stream)
            buffers.verify(1)
            graph = driver.graph(stack, function, case, buffers.params, DEFAULT_BATCH)
            buffers.reset()
            driver.measure(graph, DEFAULT_BATCH)
            buffers.verify(DEFAULT_BATCH)
            graphs[name] = graph

        count = REPEATS * 2 * len(images)
        samples = []
        for i, order in enumerate(orders(tuple(images), count)):
            result = {}
            for name in order:
                buffers.reset()
                us = driver.measure(graphs[name], DEFAULT_BATCH)
                if not math.isfinite(us) or us <= 0:
                    raise ValueError("invalid event time")
                result[name] = us
                if i == count - 1:
                    buffers.verify(DEFAULT_BATCH)
            samples.append(result)
    return samples


def pick(scores):
    """Choose by the first seed alone. A failed confirmation reverts to the default."""
    def accepted(values):
        return (values and all(math.isfinite(x) and x > 0 for x in values)
                and min(values) >= MIN_RATIO and geometric_mean(values) >= MIN_GAIN)

    names = [name for name, trials in scores.items() if accepted(trials[0])]
    if names:
        best = max(names, key=lambda name: geometric_mean(scores[name][0]))
        first, second = scores[best]
        if len(first) == len(second) and accepted(second):
            return best
    return "default"


def search(folder, out, sizes):
    from .cases import cases
    from .driver import Driver

    arch = check(folder)
    if not sizes or len(set(sizes)) != len(sizes):
        raise ValueError("expected unique workload sizes")
    out.mkdir(parents=True)
    ratios = {}
    with Driver() as driver, (out / "samples.jsonl").open("x") as log:
        if driver.arch != arch:
            raise ValueError("device does not match compiled trials")
        write(out / "run.json", dict(device=driver.name, driver=driver.version, sizes=sizes, seeds=SEEDS,
                                     build=digest(folder / "manifest.json")))
        for seed in SEEDS:
            for size in sizes:
                for case in cases(size, seed):
                    if case.name not in ENTRIES:
                        continue
                    source, rule = ENTRIES[case.name]
                    if case.source != source:
                        raise ValueError("unexpected workload")
                    images = {key: (folder / key / (source + ".cubin")).read_bytes()
                              for key, trial in TRIALS.items() if key == "default" or rule in trial}
                    rows = measure(driver, case, images)
                    print(json.dumps(dict(seed=seed, size=size, rule=rule, samples=rows)), file=log, flush=True)
                    ratios[seed, size, rule] = {name: median(r["default"] / r[name] for r in rows)
                                                for name in images if name != "default"}

    selected = {}
    report = {}
    for _, rule in ENTRIES.values():
        scores = {key: [[ratios[seed, size, rule][key] for size in sizes] for seed in SEEDS]
                  for key, trial in TRIALS.items() if rule in trial}
        winner = pick(scores)
        report[rule] = dict(scores=scores, selected=winner)
        if winner != "default":
            selected[rule] = TRIALS[winner][rule]
        print(rule, winner)
    write(out / "scores.json", report)
    write(out / "profile.json", dict(arch=arch, schedules=selected))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    compile_cmd = commands.add_parser("build")
    compile_cmd.add_argument("--arch", choices=ARCHITECTURES, required=True)
    compile_cmd.add_argument("--out", type=Path, required=True)
    tune = commands.add_parser("search")
    tune.add_argument("--gpu", action="store_true", required=True)
    tune.add_argument("--build", type=Path, required=True)
    tune.add_argument("--out", type=Path, required=True)
    tune.add_argument("--sizes", choices=DEFAULT_SIZES, nargs="+", default=DEFAULT_SIZES)
    args = parser.parse_args()
    if args.mode == "build":
        build(args.out.resolve(), args.arch)
    else:
        search(args.build, args.out, args.sizes)


if __name__ == "__main__":
    main()
