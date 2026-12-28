"""Time complete FP32 map pipelines with and without fusion on identical allocations."""

from contextlib import ExitStack
from dataclasses import replace
import ctypes as ct
import json
from math import isfinite
import time

import numpy as np

from . import ARMS, PIPELINES, REDUCTIONS, SUITES
from .build import verify
from ..buffers import Buffers
from ..cases import Case, SIZES, STRIDE_BLOCKS, THREADS, ceildiv
from ..driver import Driver, PTR

ALPHA = 0.25  # Dyadic inputs keep contraction differences exact in this fixture.
RADIUS = 16  # Include values on both sides of the activation and clamp boundaries.
SCALE = 8  # The squared error still fits within the FP32 significand.
FILL = -9999.0  # Outside the range of each output.
FUSED = ("manual", "fused")


def fixture(size, seed, name):
    n = SIZES[size]
    rng = np.random.default_rng(seed)
    x, y, target = rng.integers(-RADIUS, RADIUS + 1, size=(3, n), dtype=np.int32).astype(np.float32) / SCALE
    reduction = name in REDUCTIONS
    stages = REDUCTIONS[name] if reduction else PIPELINES[name]
    slots = STRIDE_BLOCKS * THREADS if reduction else n
    inputs = dict(x=x, y=y, alpha=ALPHA)
    if "squared_error" in stages:
        inputs["target"] = target
    values = dict(inputs, dst=np.full(slots, FILL, np.float32), n=n)
    fused_args = list(values)
    expected = {}
    calls = []
    previous = None
    for stage in stages:
        out = "dst" if stage == stages[-1] else stage
        if out != "dst":
            values[out] = np.full(n, FILL, np.float32)
        if stage == "mix":
            args = ("x", "y", out, "alpha", "n")
            result = ALPHA * x + (1 - ALPHA) * y
        elif stage == "squared_error":
            args = (previous, "target", out, "n")
            result = np.square(expected[previous] - target)
        elif stage == "partial_sums":
            args = (previous, out, "n")
            padding = (-n) % slots
            terms = np.pad(expected[previous], (0, padding)).reshape(-1, slots)
            result = terms.sum(axis=0, dtype=np.float64).astype(np.float32)
        else:
            args = (previous, out, "n")
            if stage == "relu":
                result = np.maximum(expected[previous], 0)
            elif stage == "clamp_unit":
                result = np.clip(expected[previous], -1, 1)
            else:
                raise ValueError("unregistered stage")
        expected[out] = result
        calls.append((stage, args))
        previous = out
    positions = {label: i for i, label in enumerate(values)}
    case = Case(name, "elementwise", name, tuple(values.values()), positions["dst"], expected.pop("dst"),
                (ceildiv(n, THREADS), 1, 1))
    scratch = {positions[key]: array for key, array in expected.items()}
    plans = {}
    for arm in ARMS:
        plan = [(name, fused_args)] if arm in FUSED else calls
        plans[arm] = [(entry, [positions[key] for key in args]) for entry, args in plan]
    return case, scratch, plans


def geometry(case, entry):
    # Producers must cover all elements. Both terminal reductions own identical slots.
    if entry in REDUCTIONS or entry == "partial_sums":
        return replace(case, grid=(STRIDE_BLOCKS, 1, 1))
    return case


def run_case(driver, stack, images, args, log, size, name, orders):
    case, scratch, plans = fixture(size, args.seed, name)
    key = f"{size}/{name}"
    layout = {"partial_grid": geometry(case, name).grid} if name in REDUCTIONS else {}
    log("case", key=key, grid=case.grid, block=case.block, plans=plans, **layout)
    buffers = Buffers(driver, stack, case)
    graphs = {}

    def reset():
        buffers.reset()
        for index in scratch:
            driver.upload(*buffers.arrays[index])

    def check(arm, launches):
        # A fused launch must leave all eliminated temporary buffers untouched.
        buffers.verify(launches, intermediates=None if arm in FUSED else scratch)

    for arm in ARMS:
        binary = images["stock" if arm in ("stock", "manual") else "ftlc"]
        launches = []
        for entry, slots in plans[arm]:
            kernel = driver.function(stack, binary, entry)
            params = (PTR * len(slots))(*(ct.addressof(buffers.values[i]) for i in slots))
            launches.append((kernel, geometry(case, entry), params))
        reset()
        for launch in launches:
            driver.launch(*launch)
        driver.call("cuStreamSynchronize", driver.stream)
        check(arm, 1)
        graphs[arm] = driver.sequence_graph(stack, launches, args.batch)
        reset()
        driver.measure(graphs[arm], args.batch)
        check(arm, args.batch)
        log("checked", arm=arm)
    if not args.check_only:
        for i, order in enumerate(orders(ARMS, args.pairs)):
            times = {}
            for arm in order:
                reset()
                us = driver.measure(graphs[arm], args.batch)
                if not isfinite(us) or us <= 0:
                    raise ValueError("invalid chain duration")
                times[arm] = us
                if i == args.pairs - 1:
                    check(arm, args.batch)
            log("pair", index=i, order=order, us=times)
    log("verified", key=key)
    print(key, flush=True)


def measure(args, orders):
    build = verify(args.build)
    if args.suite != build.get("suite", "fusion"):
        raise ValueError("different pipeline suite")
    pipelines = SUITES[args.suite]
    images = {arm: (args.build / (arm + ".cubin")).read_bytes() for arm in build["binaries"]}
    with args.output.open("x", encoding="utf-8") as file:
        def log(event, **fields):
            print(json.dumps(dict(event=event, **fields), allow_nan=False), file=file, flush=True)

        try:
            with Driver() as driver:
                if driver.arch != build["arch"]:
                    raise ValueError("architecture mismatch")
                log("start", suite=args.suite, seed=args.seed, arch=driver.arch, device=driver.name,
                    driver=driver.version, build=build, batch=args.batch, check_only=args.check_only,
                    pairs=0 if args.check_only else args.pairs, time=time.time())
                for size in SIZES:
                    for name in pipelines:
                        with ExitStack() as stack:
                            run_case(driver, stack, images, args, log, size, name, orders)
            log("complete", count=len(SIZES) * len(pipelines), time=time.time())
        except BaseException as exc:
            log("FAIL", reason=repr(exc))
            raise
