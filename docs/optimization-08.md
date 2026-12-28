# FTLC CUDA 0.8.0 measurements

Build timings refer to [the measured C17 revision](https://github.com/smurz/ftlc-cuda/commit/84084b278764228ad2478be9acd3685b85bb0383).
The release changes the CLI version banner and leaves the lowering code
unchanged. Both the FTLC and GCC release builds reproduced the measured
CUBINs across all four offline targets. See [GPU execution](#gpu-execution)
for the provenance of the execution timings.

## Native compiler

FTLC 0.4.26 compiles the driver and PTX backend as C17 on Linux x86-64.
The same executable handles single files, batches, JSON worker requests,
tuning profiles, optional caching and fusion. Install the driver executable
and supply the pinned frontend separately. The driver uses Linux algorithm
sockets or the system OpenSSL command to verify FTLC.
CUBIN output also requires NVIDIA `ptxas`.

For CUDA input, [the adapter](../src/source.c) maps supported declarations
and builtins to C++ with explicit markers. The driver invokes the pinned
FTLC executable with `--emit-ir`, reads its [typed control flow](../src/ir.c)
and [matches operations](../src/matching.c) against [graph rules](../src/rules.inc).
The [backend](../src/backend.c) emits PTX, retaining scalar control flow
for launch shapes outside a selected schedule. The driver is a separate
program. It requires neither a custom FTLC build nor a Python interpreter.
GPU launch code stays in the caller.

The test suite keeps the prior Python implementation under `tests/reference`
as a differential oracle. Python and NumPy are also used for independent
measurements, data generation and offline schedule selection. They are
outside the compilation process.

## Build performance

Linux x86-64 under WSL, FTLC 0.4.26, GCC 13.3.0 and CUDA Toolkit 13.4.2.
Each comparison uses a warm filesystem, one excluded warm-up and six
pairs with alternating order. Times are medians. The speedup is the
median of paired elapsed-time ratios, which can differ from the ratio
of medians. Runs that overlapped other local builds or tests were
excluded in full.

Building the **compiler itself** took 104.75 ms with FTLC and 2,722.35 ms
with GCC, a paired **25.85×** on this project. Both ran a forced Make build
of all 25 C files at `-O3 -std=c17`, including linking. Each output then
compiled cooperative softmax to identical PTX outside the timed interval.
The FTLC build produced a static executable. GCC used its default linking
mode. This result measures the two complete toolchains on this project.

CUDA compilation includes process startup, frontend verification, lowering
and assembly. Both tools used `-O3` on the same 17 original files targeting
`sm_89`. FTLC CUDA used `--cooperative`. NVCC used default floating-point
settings. No output cache or fallback was enabled. The four-worker row
limits both tools to four simultaneous source files.

| Source to CUBIN | NVCC, ms | FTLC CUDA, ms | Paired speedup | Goal | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| 17 separate CLI calls | 4,919.65 | 1,305.10 | 3.742× | 4× | Missed |
| One serial batch | 4,728.00 | 572.97 | 8.267× | 10× | Missed |
| Four concurrent files | 1,381.11 | 192.10 | 7.195× | 7× | Met |

A separate FTLC-only comparison rebuilt the same unchanged sources in
546.46 ms without caching and 109.23 ms with a primed cache,
a paired 5.014×. Both paths verified the frontend. Each output was
checked against the uncached CUBIN. This ratio measures reuse of unchanged
work and has no NVCC denominator.

A development run exposed high startup overhead in the first C port.
For large tools on WSL, using the system OpenSSL command for SHA-256
reduced a single saxpy-to-PTX invocation from 130.3 to 49.6 ms in a
six-pair diagnostic. The driver still checks the entire staged frontend.
When OpenSSL is unavailable it uses the Linux implementation. A test
changes the last byte of the frontend and requires rejection.

## Correctness and coverage

- 94 CPU tests passed. Coverage includes positive and negative IR matches,
  single-file and parallel compilation, failed requests followed by valid
  requests, cache corruption, incompatible profiles and fusion arguments.
- A GCC AddressSanitizer and UBSan smoke test exercised all 20 modules,
  fusion with cache reuse and two successive worker requests. Neither
  sanitizer reported a runtime error. The regular GCC build passed
  `-O3 -Wall -Wextra -Werror`. A separate installation check compiled
  softmax to PTX with an empty command search path and no Python.
- The two driver builds produced identical CUBINs to the pre-port 0.8
  baseline for 20 modules and two guarded variants on each of `sm_86`,
  `sm_89`, `sm_90` and `sm_120`. This is 176 comparisons. The `sm_89`
  toolchain matrix including NVCC baselines recorded 62 images, 179 entry
  instances, up to 64 registers and no assembler-reported spills.
- The FTLC-built driver also reproduced all 16 schedule search images
  for `sm_89` and both new fusion suites' PTX and CUBINs on four targets.
- The earlier GPU checks covered 1,222 schedule edge cases and 16 indexed
  and normalized chains. An initial normalization check mistook signed
  intermediate values for probabilities. The corrected check compares
  intermediate values exactly and validates probabilities on the final
  output. A regression test corrupts both kinds of buffer independently.

## GPU execution

These are earlier 0.8 results on one RTX 4080 Laptop GPU, CUDA driver API
13030, for the images reproduced above. No GPU benchmark was repeated for
the C port. A change to the host compiler alone does not speed up identical
GPU instructions.

The original suite uses the same 99 cases and 30 entries as prior releases.
Each sample times 64 launches in warm CUDA Graph replays with reused inputs.
Results are geometric means of stock NVCC time divided by FTLC time unless
marked as medians. A ratio above 1 favors FTLC. Separate suites have no
weight in the original score.

| Workload | First run | Second run |
| --- | ---: | ---: |
| Original 99 cases | 1.2721× | 1.2703× |
| Original case median | 1.0050× | 1.0028× |
| Large subset of original cases | 1.5687× | 1.5775× |
| 15 new column operations, 45 cases | 1.1413× | 1.1397× |
| Indexed fusion, 6 cases vs separate NVCC launches | 2.1547× | 2.1832× |
| Same 6 cases vs manually fused NVCC | 0.7840× | 0.7847× |

The original corpus missed the 1.35× geometric mean and 1.05× median goals.
Indexed fusion missed its 4× target against separate launches and lost to
hand-fused NVCC overall. For the large permutation, its ratio against
separate launches was 0.881× and 0.899×. Normalized fusion has correctness
data only. No results establish performance on another GPU or on an
end-to-end application.

## Schedule profiles

The [search](../benchmarks/tune.py) measures CSR, grid-stride reduction,
matrix-vector and matrix-matrix multiplication, and softmax. It compares
each candidate to the default FTLC schedule. Selection requires at least a
3% geometric mean gain and at most a 5% regression on each included size,
on both the search seed 820219 and confirmation seed 832507. No candidate
qualified across all sizes. On large softmax, 16 lanes per group achieved
1.057× and 1.060× versus eight lanes. Small inputs returned 0.639× and
0.637×. The default remains unchanged. A profile overrides all matching
entries, so restrict its use to a measured workload.

## Reproduce

To reproduce the release archives from a Git checkout of `v0.8.0`,
set `FTLC` to the pinned frontend and run
`bash tools/package-release.sh 0.8.0 artifacts/package08` after creating
`artifacts`. The script packages committed files, produces the two archives
and checks their SHA-256 digests in `artifacts/package08/dist`.


Follow the [frontend setup](../README.md#build-a-kernel) and
[toolkit setup](benchmarks.md). Start from the checkout, keep `FTLC` set
to the absolute path of the verified frontend and use fresh output paths.
The following steps do not use a GPU.

```bash
make
make CC=gcc OUTPUT=build/ftlc-cuda-gcc
export PATH="$PWD/build:$PATH"
python3 -B -m unittest discover -v
python3 -B tools/time_driver.py --out artifacts/driver08
python3 -B tools/check_toolchain.py --cooperative --nvcc-guard --arch sm_89 --out artifacts/build08
python3 -B tools/verify_build.py artifacts/build08 --cooperative --nvcc-guard --arch sm_89
python3 -B tools/time_compile.py --cooperative --pairs 6 --out artifacts/files08
python3 -B tools/verify_timing.py artifacts/files08 --build artifacts/build08
python3 -B tools/time_compile.py --cooperative --batch --pairs 6 --out artifacts/batch08
python3 -B tools/verify_timing.py artifacts/batch08 --build artifacts/build08
python3 -B tools/time_compile.py --cooperative --batch --jobs 4 --pairs 6 --out artifacts/jobs08
python3 -B tools/verify_timing.py artifacts/jobs08 --jobs 4 --build artifacts/build08
python3 -B tools/time_incremental.py --build artifacts/build08 --out artifacts/reuse08
python3 -B -m benchmarks.tune build --arch sm_89 --out artifacts/trials08
python3 -B -m benchmarks.fusion.build --suite indexed --arch sm_89 --time --out artifacts/index08
python3 -B -m benchmarks.fusion.build --suite normalized --arch sm_89 --out artifacts/norm08
```

Verify tools exit nonzero on a missed target. Review each result separately.
For all four offline targets, omit `--arch sm_89` from both toolchain commands.
Compare FTLC and GCC builds with the same inputs and options by setting
`FTLC_CUDA="$PWD/build/ftlc-cuda-gcc"` on the second toolchain invocation.

The following commands require a reserved idle GPU. Monitor contention,
discard interrupted runs and stop on any correctness failure. Use the
[separate fusion protocol](fusion.md#reproduce) for indexed chains, selecting
`--suite indexed`, build `artifacts/index08` and seeds 852193 and 864013
for 24 and 32 pairs. For `--suite normalized` use `artifacts/norm08` and
`--check-only`. Keep profile search separate from all timing runs.

```bash
python -B -m benchmarks.check_schedules --gpu --build artifacts/build08
python -B -m benchmarks.run --gpu --build artifacts/build08 --reference stock --pairs 18 --seed 801131 --output artifacts/a08.jsonl
python -B -m benchmarks.run --gpu --build artifacts/build08 --reference stock --pairs 24 --seed 813203 --output artifacts/b08.jsonl
python -B -m benchmarks.confirm --build artifacts/build08 artifacts/a08.jsonl artifacts/b08.jsonl
python -B -m benchmarks.run --gpu --suite columns --build artifacts/build08 --reference stock --pairs 18 --seed 876019 --output artifacts/col08a.jsonl
python -B -m benchmarks.report artifacts/col08a.jsonl
python -B -m benchmarks.run --gpu --suite columns --build artifacts/build08 --reference stock --pairs 24 --seed 884207 --output artifacts/col08b.jsonl
python -B -m benchmarks.report artifacts/col08b.jsonl
python -B -m benchmarks.tune search --gpu --build artifacts/trials08 --out artifacts/selected08
```

A search with `--sizes large` tests a different workload distribution.
To apply a selected profile, pass `--cooperative --tuning-profile
artifacts/selected08/profile.json` to `ftlc-cuda` for the same architecture.
