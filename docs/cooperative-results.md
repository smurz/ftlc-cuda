# Cooperative CUDA schedules on Ada

The measured build uses FTLC 0.4.26 with `--cooperative`, CUDA Toolkit
13.4.2 (NVCC and ptxas 13.4.92) and stock NVCC device code generation.
Compilation ran on Linux x86-64 in WSL. Execution used one RTX 4080 Laptop
GPU, sm_89, on Windows with driver API 13030, Python 3.13.2 and NumPy 2.5.4.

## Runtime result

The target was at least 1.15x on **each** of two previously unused seeds.
All 17 example sources and the original 0.2.0 timing harness were unchanged.
Both compilers received the same sources, inputs, addresses, launch geometry
and graph length. Each comparison covered 30 distinct kernel entries on
three sizes. Four affine cases share the weight of one entry for each size.

| Seed | Pairs per case | Edge | Small | Large | Geometric mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| 780329 | 18 | 1.1192 | 1.1270 | 1.2920 | **1.1768** |
| 501928 | 24 | 1.1194 | 1.1287 | 1.2961 | **1.1787** |

Each score is a geometric mean of median paired NVCC / FTLC time ratios.
The two measurements include 4,158 paired observations. Median ratios
for the individual cases exceeded one in 56/99 and 60/99 cases. The median
case was 1.0008x and 1.0006x respectively. The gains are concentrated
in a few workloads. Neither the edge group nor the small group reached
1.15x on its own. The slowest case was the edge histogram at 0.955x
in both runs. As a sensitivity check, excluding just the large histogram
reduces the geometric means to 1.1395x and 1.1413x. The 25 entries
without cooperative transformations averaged 1.033x in both runs.

| Large input | NVCC us | FTLC us | First seed | Second seed |
| --- | ---: | ---: | ---: | ---: |
| Histogram | 396.224 | 19.086 | 20.752x | 20.761x |
| Softmax | 288.358 | 31.046 | 9.277x | 9.451x |
| Transpose | 81.294 | 25.767 | 3.136x | 3.120x |
| Inclusive block scan | 57.512 | 40.056 | 1.435x | 1.468x |
| CSR sparse matrix-vector product | 248.936 | 201.456 | 1.249x | 1.244x |

The times are per-arm medians for the first seed in microseconds.
The paired ratio uses the median of individual ratios, so it can
differ from the ratio of those two times.

The aggregate stayed above 1.176x when splitting by which compiler ran first
and when omitting one six-pair order cycle at a time. These checks describe
the sampled runs and do not quantify variation between different GPUs.

## Scope and correctness

The optional scheduling pass matched five entries and preserved the scalar
lowering of the remaining 25. It recognizes complete typed computation
patterns and binds their operands independently of function names. The
supported syntax is narrow. The compiler does not automatically optimize
every mathematically equivalent formulation.

* A histogram block accumulates a private shared counter table before
  merging it into the original bins. The unsigned sum includes the previous
  contents of the destination. The order of intermediate updates changes.
* A transpose stages a padded tile in shared memory for contiguous reads
  and writes. Non-square thread blocks keep the ordinary lowering.
* Inclusive scan combines local warp scans with a shared table of warp
  totals. The original grid and block boundaries are preserved.
* CSR distributes products across lanes in a warp and broadcasts row
  offsets from registers. Mixed row lengths include 127, 128 and 129.
  No conclusion about a specific threshold in another kernel follows.
* Stable softmax distributes a row across eight lanes for widths through
  64. It reuses the exponentials and multiplies by a shared reciprocal.

Only use this mode when inputs are immutable and disjoint from independent
outputs. No thread or external observer may depend on intermediate atomic
updates. Floating-point reductions may be reassociated. This can affect
rounding, especially with cancellation. NVCC is the default compiler
baseline on the original program. The schedules change how the algorithm
is parallelized. The measured gain includes those changes.

All 99 cases in each run passed the original independent numerical checks.
The tests use exact values for most kernels and relative tolerance 2e-6
with zero absolute tolerance for softmax. Input and guard bytes were checked.
A separate 32-case run covered irregular sizes, partial grids, counter
wraparound and fallback routes. It did not contribute to timing.
Only runs with clean local GPU and queue monitoring were counted. Polling
cannot rule out every short interruption.

## Compilation and packaging

Six alternating passes over 17 files on a warm local Linux filesystem
gave median pass times of 2.297 s for cooperative FTLC and 4.811 s for
stock NVCC. The median paired speedup was 2.092x. FTLC won 102/102
file pairs. These figures include both the frontend and CUBIN assembly.
See the [benchmark protocol](benchmarks.md) for the timing boundaries.

All 38 CPU tests passed. The 0.3.0 wheel reproduced all 17 measured FTLC
CUBINs byte for byte. Comparing the sm_89 build against the retained
0.2.0 matrix showed changes only in the five optimized FTLC images.
All NVCC references matched. Offline checks covered 212 images across
sm_86, sm_89, sm_90 and sm_120 with no reported register spills.
Only sm_89 was tested on hardware.

## Reproduction

Follow the [installation instructions](../README.md). Use a new output
directory for each build and a free, monitored GPU for the execution steps.
The validation tool requires the original build directory as well as both
complete raw logs. It rejects duplicate seeds, changes in launch geometry,
changed image hashes and missing cases.

```bash
python3 -B -m unittest discover -v
python3 -B tools/check_toolchain.py --cooperative --nvcc-guard --arch sm_89 --out artifacts/ada03
python3 -B tools/verify_build.py artifacts/ada03 --arch sm_89 --nvcc-guard
python3 -B tools/time_compile.py --cooperative --arch sm_89 --pairs 6 --out artifacts/times03

python -B -m benchmarks.check_schedules --gpu --build artifacts/ada03
python -B -m benchmarks.run --gpu --build artifacts/ada03 --reference stock --pairs 18 --batch 64 --seed 780329 --output artifacts/first.jsonl
python -B -m benchmarks.run --gpu --build artifacts/ada03 --reference stock --pairs 24 --batch 64 --seed 501928 --output artifacts/second.jsonl
python -B -m benchmarks.confirm --build artifacts/ada03 artifacts/first.jsonl artifacts/second.jsonl
python -B -m benchmarks.report artifacts/first.jsonl
python -B -m benchmarks.report artifacts/second.jsonl
```

The raw timings, external compilers, wheel and machine-specific monitoring
records stay outside version control.
