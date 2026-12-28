"""Require two complete, independently seeded runs of one cooperative build."""

import argparse
import json
from pathlib import Path
from statistics import median

from .cases import SIZES, cases
from .report import aggregate, ratio, require, validate
from .run import DEFAULT_BATCH, image, orders

MEDIAN_GOAL = 1.05  # At least half of the original cases should benefit.
GOAL = 1.35  # Minimum 0.7 full-corpus paired speedup against default NVCC.
CYCLE = 6  # One cycle contains all three-arm permutations and three two-arm reversals.
EXPECTED_ENTRIES = 30  # Frozen 0.2.0 corpus. Affine has four equally weighted subcases.


def checked_run(path, build):
    require(not (path.parent / "STOP").exists(), "discard a contested series")
    records = [json.loads(line) for line in path.read_text().splitlines()]
    head, rows = validate(records)
    require(head.get("suite", "original") == "original", "expected the original benchmark suite")
    require(head["reference"] == "stock" and not head["check_only"] and not head["nvcc_guard"],
            "expected plain FTLC and stock NVCC")
    require(head["batch"] == DEFAULT_BATCH and head["pairs"] >= 2 * CYCLE, "insufficient sampling")
    require(len({entry for _, entry, _ in rows}) == EXPECTED_ENTRIES, "incomplete entry set")
    launches = iter(row for row in records if row["event"] == "case")
    for size in SIZES:
        for case in cases(size, head["seed"]):
            launch = next(launches, {})
            key = size + "/" + case.name
            require(launch.get("key") == key and launch["outputs"] == case.expected.size
                    and launch["grid"] == list(case.grid) and launch["block"] == list(case.block),
                    f"missing or altered launch {key}")
    require(next(launches, None) is None, "extra launches")
    sources = {}
    for event in records:
        if event["event"] != "load":
            continue
        record = event["build"]
        source = Path(record["kernel_file"]).stem
        arm = event["arm"]
        _, original = image(build, head["arch"], source, arm)
        require(record == original, "build mismatch")
        options = record["options"]
        if arm == "stock":
            expected = ["-std=c++20", "--cubin", "-arch=" + head["arch"], "-Xptxas=-v", source + ".cu"]
            require(options == expected, "altered NVCC baseline")
        elif arm == "ftlc":
            require("--cooperative" in options and "--fallback-nvcc" not in options, "wrong FTLC route")
        require(sources.setdefault(source, record["source_sha256"]) == record["source_sha256"],
                "source mismatch")
    return head, rows


def by_order(rows, reference_first):
    split = []
    for key, name, samples in rows:
        arms = ("stock", "ftlc", "guarded") if "guarded" in samples[0] else ("stock", "ftlc")
        chosen = [s for s, order in zip(samples, orders(arms, len(samples)), strict=True)
                  if (order.index("stock") < order.index("ftlc")) == reference_first]
        split.append((key, name, chosen))
    return aggregate(split, "stock")


def statistics(rows):
    scores = [median(ratio(samples, "stock", "ftlc")) for _, _, samples in rows]
    omitted = []
    for i in range(0, len(rows[0][2]), CYCLE):
        group = [(key, name, t[:i] + t[i+CYCLE:]) for key, name, t in rows]
        omitted.append(aggregate(group, "stock"))
    return dict(speedup=aggregate(rows, "stock"), stock_first=by_order(rows, True),
                ftlc_first=by_order(rows, False), min_leave_one_cycle_out=min(omitted),
                cases=len(rows), faster=sum(r > 1 for r in scores), median_case=median(scores),
                at_least_median_goal=sum(r >= MEDIAN_GOAL for r in scores),
                sizes={size: aggregate([r for r in rows if r[0].startswith(size + "/")], "stock")
                       for size in SIZES})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", required=True, type=Path)
    parser.add_argument("logs", nargs=2, type=Path)
    args = parser.parse_args()
    reports, devices, seeds = [], set(), set()
    for path in args.logs:
        head, rows = checked_run(path, args.build)
        devices.add((head["device"], head["arch"], head["driver"]))
        seeds.add(head["seed"])
        reports.append(dict(seed=head["seed"], pairs=head["pairs"], **statistics(rows)))
    require(len(devices) == 1 and len(seeds) == 2, "need one device and two seeds")
    print(json.dumps(reports, indent=2))
    require(all(report["speedup"] >= GOAL for report in reports), "speedup target missed")
    require(all(report["median_case"] >= MEDIAN_GOAL for report in reports), "median target missed")


if __name__ == "__main__":
    main()
