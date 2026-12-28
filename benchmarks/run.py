"""Run paired samples on CUDA device zero. Use an idle, exclusively available GPU."""

import argparse
from contextlib import ExitStack
import ctypes as ct
from hashlib import sha256
import json
import math
from pathlib import Path
import platform
import time

import numpy as np

from .buffers import Buffers
from .cases import SIZES
from .distances import SUITES
from .driver import Driver
from .fusion import SUITES as PIPELINE_SUITES

DEFAULT_PAIRS = 12  # Two full cycles of the six three-arm orders.
DEFAULT_BATCH = 64  # Amortize graph dispatch without saturating the update fixtures.
MAX_BATCH = 256  # Keep all repeated additions exactly representable.
DEFAULT_SEED = 20261227  # Reproduce the initial paired comparison.
ATTRS = {"registers": 4, "local_bytes": 3, "shared_bytes": 1}  # CUfunction_attribute


def orders(arms, count):
    # Rotate the first arm, pairing each order with its reverse.
    for i in range(count):
        shift = (i // 2) % len(arms) if len(arms) > 2 else 0
        order = arms[shift:] + arms[:shift]
        yield order[::-1] if i % 2 else order


def image(build, arch, source, arm):
    records = [json.loads(line) for line in (build / "build.jsonl").read_text().splitlines()]
    record, = [r for r in records if (r["kernel_file"], r["arch"], r["tool"]) ==
               (source + ".cu", arch, arm)]
    binary = (build / arch / source / (arm + ".cubin")).read_bytes()
    if not binary.startswith(b"\x7fELF") or sha256(binary).hexdigest() != record["sha256"]:
        raise ValueError(f"invalid image for {source} {arm}")
    if "source_sha256" in record:
        path = Path(__file__).resolve().parents[1] / "examples" / (source + ".cu")
        if sha256(path.read_bytes()).hexdigest() != record["source_sha256"]:
            raise ValueError(f"source changed for {source}")
    return binary, record


def resources(driver, kernel):
    result = {}
    for key, attr in ATTRS.items():
        value = ct.c_int()
        driver.call("cuFuncGetAttribute", ct.byref(value), attr, kernel)
        result[key] = value.value
    return result


def run_case(log, driver, case, size, args):
    key = size + "/" + case.name
    print(key, flush=True)
    arms = case.variants(args.reference, args.nvcc_guard)
    with ExitStack() as stack:
        buffers = Buffers(driver, stack, case)
        graphs, kernels = {}, {}
        log("case", key=key, arms=arms, grid=case.grid, block=case.block, source=case.source,
            entry=case.entry, outputs=case.expected.size)
        for arm in arms:
            code, record = image(args.build, driver.arch, case.source, arm)
            kernel = driver.function(stack, code, case.entry)
            kernels[arm] = kernel
            log("load", arm=arm, build=record, **resources(driver, kernel))
            buffers.reset()
            driver.launch(kernel, case, buffers.params)
            driver.call("cuStreamSynchronize", driver.stream)
            buffers.verify(1)
            log("direct", arm=arm)
        for arm, kernel in kernels.items():
            graph = driver.graph(stack, kernel, case, buffers.params, args.batch)
            graphs[arm] = graph
            buffers.reset()
            driver.measure(graph, args.batch)
            buffers.verify(args.batch)
            log("warm", arm=arm)
        if not args.check_only:
            for i, order in enumerate(orders(arms, args.pairs)):
                times = {}
                for arm in order:
                    buffers.reset()
                    us = driver.measure(graphs[arm], args.batch)
                    if not math.isfinite(us) or us <= 0:
                        raise ValueError("invalid event time")
                    times[arm] = us
                    if i == args.pairs - 1:
                        buffers.verify(args.batch)
                log("pair", index=i, order=order, us=times)
        log("verified", key=key)


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true", required=True)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sizes", choices=SIZES, nargs="+", default=list(SIZES))
    parser.add_argument("--suite", choices=(*SUITES, *PIPELINE_SUITES), default="original")
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--reference", choices=("nvcc", "stock"), default="nvcc")
    parser.add_argument("--nvcc-guard", action="store_true", help="use versioned stock PTX for affine")
    parser.add_argument("--pairs", type=int, default=DEFAULT_PAIRS)
    parser.add_argument("--batch", type=int, default=DEFAULT_BATCH)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.suite in PIPELINE_SUITES:
        from .fusion import CYCLE
        if (args.pairs <= 0 or args.pairs % CYCLE or args.batch != DEFAULT_BATCH
                or args.sizes != list(SIZES) or args.cases or args.nvcc_guard or args.reference != "stock"):
            parser.error(f"fusion requires all cases, stock NVCC, batch {DEFAULT_BATCH} and multiples of {CYCLE} pairs")
    elif args.pairs <= 0 or args.pairs % 6 or not (0 < args.batch <= MAX_BATCH):
        parser.error("need a positive multiple of six pairs and a batch of 1..256")
    if args.nvcc_guard and args.reference != "stock":
        parser.error("NVCC guards require the stock comparison")
    return args


def main():
    args = parse()
    if args.suite in PIPELINE_SUITES:
        from .fusion.measure import measure
        return measure(args, orders)
    cases = SUITES[args.suite]
    names = [case.name for case in cases("edge", args.seed)]
    selected = args.cases or names
    if (len(set(selected)) != len(selected) or set(selected) - set(names)
            or len(set(args.sizes)) != len(args.sizes)):
        raise ValueError("unknown or duplicate case/size")
    keys = [size + "/" + name for size in args.sizes for name in names if name in selected]
    with args.output.open("x", encoding="utf-8") as file:
        def log(event, **fields):
            print(json.dumps(dict(event=event, **fields), allow_nan=False), file=file, flush=True)

        try:
            with Driver() as driver:
                log("start", suite=args.suite, keys=keys, arch=driver.arch, device=driver.name, driver=driver.version,
                    python=platform.python_version(), numpy=np.__version__, time=time.time(),
                    reference=args.reference, nvcc_guard=args.nvcc_guard, batch=args.batch, seed=args.seed,
                    pairs=0 if args.check_only else args.pairs, check_only=args.check_only)
                for size in args.sizes:
                    for case in cases(size, args.seed):
                        if case.name in selected:
                            run_case(log, driver, case, size, args)
            log("complete", count=len(keys), time=time.time())
            print("Verified", len(keys), "cases")
        except BaseException as exc:
            log("FAIL", reason=repr(exc))
            raise


if __name__ == "__main__":
    main()
