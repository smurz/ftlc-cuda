"""Validate all arms and report paired speedups per complete pipeline."""

import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import geometric_mean, median

from . import ARMS, CYCLE, NORMALIZED, PARTIAL, SUITES
from .build import verify
from .measure import fixture, geometry, workloads
from ..report import ratio, require
from ..run import DEFAULT_BATCH, orders

GOAL = 1.30  # Versus the original sequence, confined to this separate experiment.
INDEXED_GOAL = 4.0  # Longer chains amortize the indirect loads over five or six launches.
CONFIRM_PAIRS = (24, 32)  # Three and four balanced cycles, respectively.
COMPARISONS = (("stock", "fused"), ("ftlc", "fused"), ("manual", "fused"), ("stock", "ftlc"))


def validate(records, config):
    stream = iter(records)

    def read(event, **expected):
        row = next(stream, {})
        require(row.get("event") == event and all(row.get(k) == v for k, v in expected.items()),
                f"invalid or missing {event}")
        return row

    suite = config.get("suite", "fusion")
    head = read("start", suite=suite, arch=config["arch"], build=config, batch=DEFAULT_BATCH)
    count = head["pairs"]
    require(count == 0 if head["check_only"] else count > 0 and count % CYCLE == 0, "invalid count")
    results = {}
    for size in workloads(suite, head['check_only']):
        for name in SUITES[suite]:
            key = f"{size}/{name}"
            case, _, plans = fixture(size, head["seed"], name)
            layout = {"partial_grid": list(geometry(case, name).grid)} if name in PARTIAL else {}
            if name in NORMALIZED:
                layout["row_grid"] = list(geometry(case, name).grid)
            read("case", key=key, grid=list(case.grid), block=list(case.block),
                 plans=json.loads(json.dumps(plans)), **layout)
            for arm in ARMS:
                read("checked", arm=arm)
            samples = []
            for i, order in enumerate(orders(ARMS, count)):
                times = read("pair", index=i, order=list(order))["us"]
                require(set(times) == set(ARMS) and all(isfinite(v) and v > 0 for v in times.values()),
                        "invalid times")
                samples.append(times)
            read("verified", key=key)
            results[key] = samples
    end = read("complete", count=len(results))
    require(results and end["time"] >= head["time"] and next(stream, None) is None, "invalid end")
    return head, results


def scores(rows):
    return [geometric_mean(median(ratio(t, a, b)) for t in rows.values()) for a, b in COMPARISONS]


def summarize(path, config):
    require(not (path.parent / "STOP").exists(), "contested session")
    head, rows = validate([json.loads(line) for line in path.read_text().splitlines()], config)
    print(head["device"], head["seed"], len(rows), "verified,", head["pairs"], "pairs")
    if not head["check_only"]:
        print("case", *ARMS, "us/chain", *(a + "/" + b for a, b in COMPARISONS))
        for key, samples in rows.items():
            times = [median(s[a] for s in samples) for a in ARMS]
            print(key, *(f"{v:.4f}" for v in times + scores({key: samples})))
        print("geomeans", *(f"{v:.6f}" for v in scores(rows)))
    return head, rows


def confirm(runs):
    require(len(runs) == len(CONFIRM_PAIRS), "need two runs")
    require(len({(h["device"], h["arch"], h["driver"]) for h, _ in runs}) == 1, "different GPUs")
    require(len({h["seed"] for h, _ in runs}) == len(runs), "duplicate seeds")
    require(tuple(h["pairs"] for h, _ in runs) == CONFIRM_PAIRS, "incorrect pair counts")
    goal = INDEXED_GOAL if runs[0][0]["suite"] in ("indexed", "normalized") else GOAL
    require(all(scores(rows)[0] >= goal for _, rows in runs), "pipeline target missed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("logs", nargs="+", type=Path)
    args = parser.parse_args()
    config = verify(args.build, timed=args.confirm)
    runs = [summarize(path, config) for path in args.logs]
    if args.confirm:
        confirm(runs)
