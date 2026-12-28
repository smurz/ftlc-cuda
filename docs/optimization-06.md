# FTLC CUDA 0.6.0 performance and verification

This report covers the 17-file build and individual kernels. The
[fusion evaluation](fusion.md#evaluation) compares complete pipelines
with separate launches and hand-fused NVCC. Its results are scored
independently.

The 0.6.0 release adds five schedules, a compiler worker and opt-in
fusion. Of the original four performance targets, only the batch build
target was reached. The performance checks retain their original thresholds.
A nonzero performance verdict can accompany correct output. The table
below and the per-seed GPU table give the measured values.

## Build performance

| Mode | NVCC median | FTLC median | Speedup | Target |
| --- | ---: | ---: | ---: | ---: |
| One invocation per batch | 4.668 s | 0.664 s | 7.082× | ≥7× |
| One invocation per file | 5.093 s | 1.767 s | 2.851× | ≥3× |

The release compiler used Python 3.12.3, FTLC 0.4.26 and CUDA Toolkit
13.4.2 targeting `sm_89` on an Intel Core i9-13900H under WSL. The
builds use `--cooperative` and stock NVCC with contraction enabled.
The six batch ratios in order were 7.304×, 6.931×, 6.981×, 7.110×,
7.054× and 7.253×. The batch verifier accepted the median. Separate
invocations ranged from 1.656× on `matrix.cu` to 4.820× on
`conversions.cu`. The separate-invocation verifier rejected the
overall score. The pre-fusion commit [d9bbbdb](https://github.com/smurz/ftlc-cuda/commit/d9bbbdb049a22d423c878a53db8a68b520842e3b)
measured 7.639× and 2.905×. The release figures use fresh compiler timings.

The two compiler commands run serially in alternating order on a warm
local Linux filesystem under WSL. Each round uses the same shuffled order
of 17 original files for both compilers. Each output is a complete CUBIN.
Each mode has a warm-up and six measured pairs. The score is the median
of the six NVCC / FTLC wall-time ratios, with per-file durations summed
within a pair for separate invocations. The clocks include startup, FTLC
verification, frontend, lowering, assembly and publication. The harness
checks hashes after process exit. The four new row operations are in a
separate translation unit outside both timed builds.

With a Linux `FTLC` file path, the driver starts staging a private copy
during Python imports. The driver checks SHA-256 on that copy before the
first execution. It can import the PTX backend while FTLC emits the first
IR. `--worker` keeps a verified copy across requests and recompiles every
input. Worker timings are excluded from both CLI scores.

## Execution on one RTX 4080 Laptop GPU

Both runs used CUDA driver API version 13030, target `sm_89` and the same
verified build. The 99 cases comprise 30 kernels at three sizes with four
equally weighted affine configurations sharing one vote per size. Each
sample replays 64 launches in a warm CUDA Graph. NVCC and FTLC use the
same algorithm, buffers, input values, grid and block. Both runs passed
the numerical, input integrity and guard checks. The performance verifier
exited nonzero. Each run needed a geometric mean of at least 1.30x and a
median case of at least 1.05x.

| Seed | Pairs | Edge | Small | Large | Geomean | Median | Faster | At least 1.05x |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 605783 | 18 | 1.1276x | 1.1371x | 1.5694x | 1.2625x | 1.0086x | 66/99 | 34/99 |
| 176431 | 24 | 1.1274x | 1.1533x | 1.5638x | 1.2668x | 1.0060x | 63/99 | 34/99 |

The table below shows paired speedups for selected entries, including
slowdowns. The two time columns are per-launch medians for seed 605783.
The speedup is the median of paired ratios.

| Kernel and shape | Stock µs | FTLC µs | 605783 | 176431 |
| --- | ---: | ---: | ---: | ---: |
| Matrix multiply, side 17 | 2.688 | 2.320 | 1.160x | 1.156x |
| Matrix multiply, side 65 | 5.231 | 3.320 | 1.584x | 1.581x |
| Matrix multiply, side 193 | 11.928 | 9.591 | 1.242x | 1.244x |
| Matrix-vector, large | 11.072 | 6.150 | 1.803x | 1.806x |
| CSR, large | 222.007 | 181.008 | 1.234x | 1.240x |
| Histogram, edge | 1.751 | 1.824 | 0.960x | 0.947x |
| Histogram, large | 396.096 | 18.822 | 21.035x | 21.090x |
| Softmax, large | 284.824 | 29.559 | 9.666x | 9.620x |

Only side 193 used the new matrix tile. The smaller sides exercised
the scalar loop. Removing the large histogram lowers the two means
to 1.2232x and 1.2274x. The second run also saw 0.884x for edge Hamming
distance and 0.948x for small ReLU backward. In each run 34 cases
cleared 1.05x. The median needs at least 50 such cases.

Six entries had identical `.text` bytes in both images. They were
`clear_bins`, `relu`, `clamp_unit`, `pack_half`, `unpack_half` and
`pack_bfloat`. The check covers instruction sections only. Neither
identical code nor similar timings establish a memory or dispatch
bottleneck. This experiment does not measure end-to-end application
speed or establish an advantage over 0.5 on matched seeds.

## Separate row benchmarks

The additional suite reuses the three input budgets and a width of
33 with one thread per output in the launch grid. Inputs are small
binary fractions with independent exact references. Results are from
seed 605783 with 18 pairs. The geometric mean was **1.7416x** and the
median case was **1.6117x**. These 12 cases have no weight in the
original suite. Only one fresh input seed was measured here.

| Operation | Edge | Small | Large |
| --- | ---: | ---: | ---: |
| Row dot product | 1.632x | 1.023x | 3.935x |
| Squared distance | 1.592x | 1.012x | 3.661x |
| L1 norm | 1.549x | 1.089x | 2.529x |
| Maximum absolute value | 1.713x | 1.080x | 2.549x |

In development, always using groups of eight on these widths gave
0.915x on the small size across the four operations. Switching medium
grids to a prefetch and tree reduction gave 1.052x on the same inputs.
The second schedule increased assembly cost for this new module.

## Lowering and limits

* The matcher checks typed IR, control flow, memory operands and the
  result store. Changes to the indexing or reduction can prevent a
  match. The ordinary scalar path remains available in the same entry.
* Square FP32 matrix multiplication uses 16 by 16 blocks and shares
  right-hand loads across pairs of output rows. The tile loop handles
  eight terms per step and then the remaining terms. Edge stores are
  masked. Other block shapes, extra launch axes and sides outside
  96 through 65535 use the original lowering.
* Dense row reductions can split work across groups of eight lanes
  through width 64. For a grid with more rows than groups in one block
  and fewer than 4096 rows, widths 32 through 40 use one thread per
  row, prefetched operands and a reduction tree. Unsupported shapes
  use the scalar code. Checks include grids covering only a prefix.
* The CLI limits scalar fallback unrolling on Ada for selected row
  schedules. Explicit `--unroll` takes precedence. The backend also
  avoids duplicating a recognized cleanup loop after paired iterations.
  It keeps the loop test and back edge. Against the first development
  build, `matvec` text shrank from 26,496 to 17,664 bytes.
* Cooperative lowering assumes independent outputs, disjoint buffers,
  valid indexing and immutable finite inputs. Reassociation and FMA
  can affect floating-point results. The exact dyadic fixtures and
  existing softmax tolerance do not cover every floating-point input.

## Checks

The 0.6.0 CPU suite ran 70 tests with FTLC and NumPy. GPU validation checked
272 untimed fixtures against both compilers. The original 96 are intact.
The rest cover new row operations, incomplete grids, matrix tiles, scalar
fallback and dispatch boundaries. A separate worker smoke test regenerated
all 17 original FTLC images byte for byte in 0.862 s of request time
including startup and shutdown. This single observation has no paired
NVCC counterpart.

Offline assembly and resource checks covered 56 images and 104 kernel
entries per target for `sm_86`, `sm_89`, `sm_90` and `sm_120`. The highest
reported register count was 72 per thread with no reported spills.
The build verifier checked all 15 schedule names on each target. Only
`sm_89` ran on hardware. For release verification we rebuilt all 18 FTLC CUBINs for
that GPU from the 0.6.0 wheel and compared them byte for byte with
the images used in the original GPU tests. The individual GPU results
come from those tests at `d9bbbdb`. The fusion runs used `5b578b5`.
The release wheel reproduced the measured fused CUBIN as well.
No new GPU timings were taken during packaging.

Development trials also tested wider load and store operations, fewer
active blocks and faster assembler modes. Vectorized maps regressed on
the sampled cases. The most aggressive assembler setting raised CSR
register usage and hurt execution time. These changes were left out.

## Reproduction

Use the [installation instructions](../README.md#build-a-kernel) and
[benchmark protocol](benchmarks.md). Use a new directory for every
build and a new file for every run. Keep the CPU measurements serial.
Run the score verifiers independently so a missed threshold remains
visible. The GPU commands require an idle, reserved device and external
contention monitoring. The published separate-invocation score and both
individual GPU scores fall below their thresholds. When these scores
are reproduced, `verify_timing.py` for the per-file run and
`benchmarks.confirm` exit nonzero. Inspect the output to distinguish
a performance miss from invalid data or a correctness failure.

```bash
python3 -B -m unittest discover -v
python3 -B tools/check_toolchain.py --cooperative --nvcc-guard --arch sm_89 --out artifacts/build06
python3 -B tools/verify_build.py artifacts/build06 --arch sm_89 --nvcc-guard --cooperative
python3 -B -m benchmarks.compare_code --build artifacts/build06
python3 -B tools/time_compile.py --cooperative --arch sm_89 --pairs 6 --out artifacts/files06
python3 -B tools/time_compile.py --batch --cooperative --arch sm_89 --pairs 6 --out artifacts/batch06
python3 -B tools/verify_timing.py artifacts/files06 --build artifacts/build06
python3 -B tools/verify_timing.py artifacts/batch06 --build artifacts/build06
```

```bash
python -B -m benchmarks.check_schedules --gpu --build artifacts/build06
python -B -m benchmarks.run --gpu --build artifacts/build06 --reference stock --suite distances --pairs 18 --batch 64 --seed 605783 --output artifacts/extra06.jsonl
python -B -m benchmarks.report artifacts/extra06.jsonl
python -B -m benchmarks.run --gpu --build artifacts/build06 --reference stock --pairs 18 --batch 64 --seed 605783 --output artifacts/a06.jsonl
python -B -m benchmarks.run --gpu --build artifacts/build06 --reference stock --pairs 24 --batch 64 --seed 176431 --output artifacts/b06.jsonl
python -B -m benchmarks.report artifacts/a06.jsonl
python -B -m benchmarks.report artifacts/b06.jsonl
python -B -m benchmarks.confirm --build artifacts/build06 artifacts/a06.jsonl artifacts/b06.jsonl
```
