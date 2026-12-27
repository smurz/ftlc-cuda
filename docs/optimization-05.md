# FTLC CUDA 0.5 evaluation

## Protocol

The release has two targets. A serial batch of the original 17 files must
compile at least 5x faster than NVCC. On the GPU, **each** of two fresh
confirmation runs must reach a geometric mean of at least 1.25x over
stock NVCC. Correctness is required in every case.

The timed GPU corpus, launch geometry, inputs, buffer checks, timing and
scoring code are unchanged from [0.4.0](https://github.com/smurz/ftlc-cuda/tree/v0.4.0).
There are 30 distinct entries and three sizes. Each entry and size carries
equal weight. Four affine variants share one entry's weight, for a total of
99 cases in each run. Every case measures both compilers in alternating
order on identical device addresses. The statistic per case is the median
of paired NVCC / FTLC ratios. The overall score is a geometric mean.

Timing uses CUDA events around graphs of 64 identical kernel launches.
Repeated execution can reward cache reuse. The numbers describe that
workload and do not predict cold-start latency, a complete application or
another GPU. Launches use the original sources and grid. The compiler may
distribute the same work across different threads.

## Compilation results

Linux under WSL, Python 3.12.3, FTLC 0.4.26 and CUDA Toolkit 13.4.2
(NVCC V13.4.92) targeting `sm_89`. Each tool ran serially with `-O3`.
The measurements include process startup, compilation and assembly. Each
file produces a separate CUBIN. Neither compiler reused compiled outputs.

| Mode | NVCC median | FTLC median | Median NVCC / FTLC |
| --- | ---: | ---: | ---: |
| One batch per tool | 5.883 s | 1.006 s | 5.687× |
| One invocation per file | 6.173 s | 3.139 s | 1.975× |

Six paired batches after warm-up yielded 5.563×, 6.062×, 5.811×,
5.318×, 5.544× and 6.060×. Each compiler produced the same bytes as
its own single-file reference. All 17 FTLC images also matched the GPU
build. The GPU baseline uses stock NVCC flags, independently of the
`-O3` compilation benchmark.

In the separate-invocation test the per-file geometric mean was 2.049×.
Individual medians ranged from 1.111× for `matrix.cu` to 3.515× for
`conversions.cu`. Only the batch reached the compilation target. Six
paired totals from each protocol are reported separately.

## GPU results

One RTX 4080 Laptop GPU (`sm_89`, CUDA driver API 13030) ran both
confirmations serially. The baseline was stock NVCC with `-Xptxas=-v`
for resource reporting. The FTLC path used `--cooperative`, without
fallback to NVCC or explicit parameter specialization.

| Seed | Pairs per case | Geometric mean | Median case | FTLC faster | NVCC first | FTLC first | Minimum after dropping one cycle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 355613 | 18 | 1.259852× | 1.0051× | 65/99 | 1.2622× | 1.2633× | 1.2598× |
| 690379 | 24 | 1.259886× | 1.0071× | 66/99 | 1.2641× | 1.2612× | 1.2596× |

All 198 timed cases passed verification, as did 96 additional fixtures
on both compilers. The order columns split each set of observations by
which compiler ran first. Dropping each group of six consecutive pairs
in turn tests sensitivity to one cycle. These checks describe repeatability
on this system. They do not give a confidence bound for other hardware.

| Workload | Seed 355613 | Seed 690379 |
| --- | ---: | ---: |
| Edge | 1.1248× | 1.1286× |
| Small | 1.1473× | 1.1451× |
| Large | 1.5497× | 1.5474× |
| All except large histogram | 1.2209× | 1.2206× |
| All except large histogram and large softmax | 1.1926× | 1.1923× |
| Worst case | 0.9576× (edge histogram) | 0.9342× (small ReLU backward) |

Large histogram and softmax contribute disproportionately. Even on large
inputs, block reversal lost slightly at 0.9899× and 0.9807×. The opt-in
switch controls the schedules together. Use the scalar compiler for an
application where their combined effect is unfavorable.

An earlier candidate without the new matrix-vector schedule missed the
target. Its two runs scored 1.253967× and 1.247511× (seeds 730421 and
884161). A noisy 12-pair development run on that candidate scored 1.2229×.
We kept the workload, scoring and thresholds fixed. After changing the
compiler, we used two new seeds for the final confirmations. Only the
matrix module changed among the 17 FTLC images for this GPU.

## What changed

* Batch mode shares Python startup and a verified private copy of FTLC
  across files. Each translation unit still runs through FTLC and ptxas.
* Grid-stride sums issue several independent reads ahead of the additions.
  Full chunks use one bounds check per lane, with predication for the tail.
  Each output retains its original sequence of summands.
* Squared row norms and row maxima use groups of eight lanes for short
  rows on large grids and when a block can cover all rows at once. On
  intermediate grids, one thread can prefetch 32 to 40 values and reduce
  them in a tree. Other shapes use the original scalar implementation.
* Block reversal reads directly from the reflected input position in
  256-thread tiles. The tail retains zero padding.
* Square matrix-vector products can reuse a vector fragment across
  eight rows held in registers. For N rows and a single block of T threads,
  this applies when T is a multiple of 32 and T/2 < N ≤ T. Other
  configurations retain the scalar code.
* Sparse dot products split a warp into two independent groups of 16
  lanes. Each lane can issue eight independent gathers. The histogram
  groups eight loads and handles the incomplete part separately.
* Softmax has two paths for rows up to 64 columns. The narrower path
  needs fewer live values. Inclusive scan limits the second scan to the
  number of warp totals in a 256-thread block.
* Selected acyclic maps with multiple loads and one store give streaming
  writes lower priority in L2. Cache hints are advisory and do not change
  which values are read or written.

All changes to GPU scheduling and eviction hints require `--cooperative`.
Use disjoint buffers, independent outputs and immutable inputs. Floating
point reductions may be reassociated. Intermediate atomic updates cannot
be observed. The default scalar route remains available.

## Verification

The Linux CPU suite ran 54 tests. Offline assembly checked 53 images
per architecture on `sm_86`, `sm_89`, `sm_90` and `sm_120`. The highest
reported register count was 72 per thread and no entry reported spills.
Only `sm_89` ran on hardware. Compiling the batch from the 0.5.0 wheel
reproduced all 17 measured FTLC CUBINs byte for byte.

The original 32 extra GPU fixtures remain intact. Another 64 check the
new schedules and dispatch boundaries, including zero-padded tiles,
widths around 32, 40 and 48, matrix-vector launch bounds, partial grids,
incomplete warps and the last grid-stride chunk. They do not contribute to any timing score.

Follow the [setup instructions](../README.md#build-a-kernel) and
[batch protocol](benchmarks.md#batch-compilation). Use a fresh output
directory. Keep the exact build for all GPU commands and run them only
on an idle device.

```bash
python3 -B -m unittest discover -v
python3 -B tools/check_toolchain.py --arch sm_89 --cooperative --nvcc-guard --out artifacts/cubins05
python3 -B tools/verify_build.py artifacts/cubins05 --arch sm_89 --nvcc-guard
python3 -B tools/time_compile.py --batch --cooperative --arch sm_89 --pairs 6 --out artifacts/times05
python3 -B tools/verify_timing.py artifacts/times05 --build artifacts/cubins05
python3 -B tools/time_compile.py --cooperative --arch sm_89 --pairs 6 --out artifacts/files05

python -B -m benchmarks.check_schedules --gpu --build artifacts/cubins05
python -B -m benchmarks.run --gpu --build artifacts/cubins05 --reference stock --pairs 18 --batch 64 --seed 355613 --output artifacts/first05.jsonl
python -B -m benchmarks.run --gpu --build artifacts/cubins05 --reference stock --pairs 24 --batch 64 --seed 690379 --output artifacts/second05.jsonl
python -B -m benchmarks.confirm --build artifacts/cubins05 artifacts/first05.jsonl artifacts/second05.jsonl
python -B -m benchmarks.report artifacts/first05.jsonl
python -B -m benchmarks.report artifacts/second05.jsonl
```
