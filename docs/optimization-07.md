# FTLC CUDA 0.7 development results

All comparisons use the 0.7 development tree. The
[0.6 evaluation](optimization-06.md) records the previous measurements.
The 17-file build, original 99 cases, ten new row operations and fused
reductions answer different questions. Each has its own denominator.

## Compilation

Linux x86-64 under WSL, Python 3.12, FTLC 0.4.26, CUDA Toolkit 13.4.2,
target `sm_89`. The benchmark shuffles the same 17 source files for
both tools, warms up once, and measures six alternating pairs without
reusing outputs. Each row reports the two median elapsed times and the
median of paired NVCC / FTLC ratios. Every FTLC CUBIN must match its
counterpart from the GPU build byte for byte.

| Source to CUBIN | NVCC | FTLC | Speedup |
| --- | ---: | ---: | ---: |
| One CLI per file, serial total | 4.856 s | 1.559 s | 3.138× |
| One batch, serial | 4.733 s | 0.600 s | 7.856× |
| Four jobs per compiler | 1.336 s | 0.261 s | 5.261× |

The original serial thresholds of 3× per file in aggregate and 7× for a
batch were both reached. Individual files still vary. For example,
`matrix.cu` measured 1.692×. Parallel builds use equal concurrency caps,
with a multithreaded FTLC command and one NVCC process per source.
Preliminary batches overlapped other host work and were discarded in
full. The reported serial and four-job batches had no competing build
or test processes in the host monitor samples.

The Linux driver now starts checking the first 8 MiB of its private
frontend while copying the remainder. It verifies the entire image
before executing that file. A failed fast copy triggers a full copy
and fresh verification. Reducing import costs and overlapping this
work preserves independent processes in the per-file experiment.

## Original GPU suite

The primary targets are a geometric mean of 1.35× and a median of
1.05× in each of two runs. The 30 original entries use the same
inputs, grid and block as stock NVCC. Each of four affine configurations
has a quarter of a vote per size in the geometric mean. The median uses
all 99 individual case ratios. The test uses warm CUDA Graphs with
64 repetitions per sample. This measures throughput on reused buffers
on one RTX 4080 Laptop GPU.

| Seed | Pairs | Edge | Small | Large | Overall | Median | At least 1.05× |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 701173 | 18 | 1.134× | 1.159× | 1.570× | 1.2731× | 1.0045× | 34/99 |
| 727021 | 24 | 1.126× | 1.153× | 1.570× | 1.2678× | 1.0024× | 34/99 |

**Both performance targets were missed.** The verifier returned nonzero.
All 99 cases in each run passed the correctness checks. Achieving the
median target requires 50 cases at or above 1.05×. The large histogram
was over 20× faster, while its smallest size was 0.955× and 0.948×.
The gain is concentrated in a subset of the workloads.

The cooperative CSR kernel now contracts the product and accumulation.
Keeping eight prefetched terms while using a fused multiply-add reduced
register use from 72 to 64 per thread. Halving the prefetch depth used
only 48 registers but regressed the paired ratios at all three sizes in
the development comparison. The matrix-vector schedule uses a 24-column
tile, reducing register use from 64 to 56. Its large case reached
2.108× and 2.100× against NVCC. Wider and narrower row subgroups and a
general L1 bypass did not consistently improve the targeted cases.

## Verification

The offline compiler suite ran 77 tests. Each of `sm_86`, `sm_89`,
`sm_90` and `sm_120` assembled 59 images with 134 entries across
the tools and references. All 25 schedules matched on each target.
The maximum register counts were 64, 64, 64 and 56 respectively.
No entry reported spills. Both fused reduction chains also assembled
on every target. Only `sm_89` was tested on hardware.

Both compilers passed 772 untimed GPU fixtures, including the original
272 and 500 new checks for the extra reductions. Tests include grids
covering only a prefix, widths around the selection boundaries, uneven
blocks and scalar fallback. No original case, reference implementation
or numerical tolerance was removed.

## Ten additional row operations

These kernels run on rows of width 33. The three input budgets are
the same as in the original suite. Each operation has an independent
NumPy reference with exactly representable inputs and intermediate
results. The table reports geometric means and the median over 30 cases.

| Seed | Pairs | Edge | Small | Large | Overall | Median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 701173 | 18 | 1.715× | 1.042× | 3.198× | 1.788× | 1.720× |
| 727021 | 24 | 1.709× | 1.041× | 3.258× | 1.796× | 1.711× |

All 30 point estimates exceeded parity in both runs. The smallest
differences were around one percent. These results describe the tested
width and data distribution. The row CUBINs were byte-identical before
and after the final CSR and matrix changes.

## Fused partial sums

The [pipeline ABI](fusion.md#fuse-a-grid-stride-sum) produces one result
per launched thread. Both reduction baselines use exactly the same
grid and summation order. The separate baselines write every intermediate
array. The two single-launch implementations must leave each of those
arrays untouched. The harness checks all outputs, guards and inputs.

| Seed | Pairs | Separate NVCC / fused FTLC | Separate FTLC / fused FTLC | Manual NVCC / fused FTLC |
| --- | ---: | ---: | ---: | ---: |
| 743019 | 24 | 3.111× | 2.982× | 1.034× |
| 785039 | 32 | 3.102× | 3.013× | 1.034× |

These are geometric means over two pipelines at three sizes. The
largest squared-error reduction measured 91.54 vs 73.66 µs on the
first seed and 90.98 vs 72.29 µs on the second, manual NVCC and
fused FTLC respectively. This one case accounts for the advantage
over the manual baseline. Several smaller cases ran slightly slower.
The experiment does not establish a benefit on fresh streaming inputs.

The first map-reduction lowering measured 0.972× and 0.974× against
manual NVCC. Allowing contraction and applying eviction hints to the
generated loop improved this in a development trial. The table uses
two new seeds after selecting that policy. A separate six-pair build
of the pipeline module measured 297.20 ms for NVCC and 112.77 ms for
FTLC, a median paired ratio of 2.579×. This module is outside the
17-file comparison.

## Reproduction

Use [the benchmark environment](benchmarks.md) and fresh output paths.
A failed performance threshold exits nonzero. Run each verifier separately.

```bash
python3 -B -m unittest discover -v
python3 -B tools/check_toolchain.py --out artifacts/build07 --arch sm_89 --cooperative --nvcc-guard
python3 -B tools/verify_build.py artifacts/build07 --arch sm_89 --cooperative --nvcc-guard
python3 -B tools/time_compile.py --cooperative --pairs 6 --out artifacts/files07
python3 -B tools/verify_timing.py artifacts/files07 --build artifacts/build07
python3 -B tools/time_compile.py --cooperative --batch --pairs 6 --out artifacts/batch07
python3 -B tools/verify_timing.py artifacts/batch07 --build artifacts/build07
python3 -B tools/time_compile.py --cooperative --batch --jobs 4 --pairs 6 --out artifacts/jobs07
python3 -B tools/verify_timing.py artifacts/jobs07 --jobs 4 --build artifacts/build07
python3 -B -m benchmarks.fusion.build --suite map-reduce --arch sm_89 --time --out artifacts/maps07
```

The following commands need a reserved, monitored GPU. Discard the full
session if another workload starts. Check correctness before timing.

```bash
python -B -m benchmarks.check_schedules --gpu --build artifacts/build07
python -B -m benchmarks.run --gpu --suite map-reduce --build artifacts/maps07 --reference stock --pairs 8 --check-only --output artifacts/check07.jsonl
python -B -m benchmarks.fusion.report --build artifacts/maps07 artifacts/check07.jsonl
python -B -m benchmarks.run --gpu --suite statistics --build artifacts/build07 --reference stock --pairs 18 --seed 701173 --output artifacts/rows07a.jsonl
python -B -m benchmarks.run --gpu --suite statistics --build artifacts/build07 --reference stock --pairs 24 --seed 727021 --output artifacts/rows07b.jsonl
python -B -m benchmarks.report artifacts/rows07a.jsonl
python -B -m benchmarks.report artifacts/rows07b.jsonl
python -B -m benchmarks.run --gpu --build artifacts/build07 --reference stock --pairs 18 --seed 701173 --output artifacts/gpu07a.jsonl
python -B -m benchmarks.run --gpu --build artifacts/build07 --reference stock --pairs 24 --seed 727021 --output artifacts/gpu07b.jsonl
python -B -m benchmarks.confirm --build artifacts/build07 artifacts/gpu07a.jsonl artifacts/gpu07b.jsonl
python -B -m benchmarks.run --gpu --suite map-reduce --build artifacts/maps07 --reference stock --pairs 24 --seed 743019 --output artifacts/maps07a.jsonl
python -B -m benchmarks.run --gpu --suite map-reduce --build artifacts/maps07 --reference stock --pairs 32 --seed 785039 --output artifacts/maps07b.jsonl
python -B -m benchmarks.fusion.report --build artifacts/maps07 --confirm artifacts/maps07a.jsonl artifacts/maps07b.jsonl
```
