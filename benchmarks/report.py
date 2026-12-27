"""Validate a complete run. Report paired ratios and equal weights per entry and size."""

import argparse
from collections import defaultdict
import json
from math import isfinite
from pathlib import Path
from statistics import geometric_mean, median

from .cases import SIZES
from .distances import SUITES
from .run import MAX_BATCH, orders


def require(valid, detail):
    if not valid:
        raise ValueError(detail)


def validate(records):
    stream = iter(records)

    def read(event, **fields):
        row = next(stream, {})
        require(row.get("event") == event and all(row.get(k) == v for k, v in fields.items()),
                f"expected {event} {fields}, got {row}")
        return row

    head = read("start")
    keys, count, ref = head["keys"], head["pairs"], head["reference"]
    require(keys and len(set(keys)) == len(keys), "missing or duplicate keys")
    require(ref in ("nvcc", "stock") and 0 < head["batch"] <= MAX_BATCH, "invalid settings")
    require((count == 0 if head["check_only"] else count > 0 and count % 6 == 0), "invalid pairs")
    cases = SUITES[head.get("suite", "original")]
    known = {case.name: case for case in cases("edge", head["seed"])}
    results = []
    for key in keys:
        size, name = key.split("/")
        require(size in SIZES and name in known, "unknown case")
        case = known[name]
        arms = case.variants(ref, head.get("nvcc_guard", False))
        info = read("case", key=key, arms=list(arms), entry=case.entry, source=case.source)
        require(info["outputs"] > 0 and min(*info["grid"], *info["block"]) > 0, "empty launch")
        for arm in arms:
            load = read("load", arm=arm)
            image = load["build"]
            require(image["tool"] == arm and image["arch"] == head["arch"] and
                    image["kernel_file"] == case.source + ".cu" and len(image["sha256"]) == 64
                    and isfinite(image["seconds"]) and image["seconds"] > 0, "invalid build")
            read("direct", arm=arm)
        for arm in arms:
            read("warm", arm=arm)
        samples = []
        for i, order in enumerate(orders(arms, count)):
            times = read("pair", index=i, order=list(order))["us"]
            require(set(times) == set(arms) and all(isfinite(t) and t > 0 for t in times.values()),
                    "invalid measurements")
            samples.append(times)
        read("verified", key=key)
        if samples:
            results.append((key, case.entry, samples))
    end = read("complete", count=len(keys))
    require(end["time"] >= head["time"] and not list(stream), "invalid completion")
    return head, results


def ratio(samples, baseline, candidate):
    return [t[baseline] / t[candidate] for t in samples]


def aggregate(results, ref):
    # Four affine inputs together get the same weight as one other entry at that size.
    groups = defaultdict(list)
    for key, entry, times in results:
        groups[key.split("/")[0], entry].append(median(ratio(times, ref, "ftlc")))
    return geometric_mean(geometric_mean(group) for group in groups.values())


def summarize(path):
    require(not (path.parent / "STOP").exists(), "discard a contested series")
    head, results = validate([json.loads(line) for line in path.read_text().splitlines()])
    ref = head["reference"]
    print(head.get("suite", "original"), head["device"], head["arch"], len(head["keys"]), "verified,", head["pairs"], "pairs")
    if not results:
        return
    print(f"case                      {ref:>8}_us  ftlc_us    ratio      MAD   wins   even    odd  guarded/plain speedup")
    for key, _, times in results:
        paired = ratio(times, ref, "ftlc")
        center = median(paired)
        mad = median(abs(x - center) for x in paired)
        baseline, candidate = (median(t[k] for t in times) for k in (ref, "ftlc"))
        extra = f"{median(ratio(times, 'ftlc', 'guarded')):7.3f}" if "guarded" in times[0] else ""
        if "nvguard" in times[0]:
            extra = f"{median(ratio(times, 'stock', 'nvguard')):7.3f} (NVCC)"
        print(f"{key:25} {baseline:11.3f} {candidate:8.3f} {center:8.3f} {mad:8.3f}"
              f" {sum(x > 1 for x in paired):6} {median(paired[::2]):6.3f} {median(paired[1::2]):6.3f}  {extra}")
    for size in SIZES:
        group = [r for r in results if r[0].startswith(size + "/")]
        if group:
            print(f"{size}: {aggregate(group, ref):.4f}x")
    print(f"entry/size geomean {ref}/ftlc: {aggregate(results, ref):.4f}x")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    summarize(parser.parse_args().input)
