# Comparing FTLC and NVCC

Run from the [source tree](../README.md#build-from-source-and-test) after building the native driver.
To reproduce the [0.9.0 API measurements](optimization-09.md), run
`make api` and set `export FTLC_CUDA="$PWD/build/ftlc-cuda-api"` before
running these commands. Without that variable the harness selects
`build/ftlc-cuda`, which uses external assembly.
Use the [0.8.0 protocol](https://github.com/smurz/ftlc-cuda/blob/v0.8.0/docs/benchmarks.md)
and tagged checkout to reproduce that release.

```bash
python3 -m pip install 'numpy>=2'
mkdir -p artifacts
```

Follow the [frontend setup](../README.md#build-a-kernel). Put `ptxas` and
`nvcc` on `PATH` or set `PTXAS` and `NVCC` to their full paths. Use complete
CUDA headers including CCCL for the storage conversion examples. Run
compilation on Linux or WSL. The benchmark runner uses the CUDA driver
directly on Windows or Linux. On Windows with WSL, use the same checkout
and install NumPy 2 or later in the Windows Python environment.

## Choose a suite

| Measurement | Inputs | Verification |
| --- | --- | --- |
| [Build time](optimization-09.md#compile-time) | 17 files in a batch or per file | `tools/verify_timing.py` |
| [Individual kernels](optimization-09.md#correctness-and-execution) | 30 entries, 99 cases | `benchmarks.report` and `benchmarks.confirm` |
| [Row reductions](optimization-06.md#separate-row-benchmarks) | 4 additional entries, 12 cases | `benchmarks.report` |
| [Fused pipelines](fusion.md#reproduce) | 3 chains, 9 cases, 4 implementations | `benchmarks.fusion.report` |

Fusion uses a dedicated build, four arms and multiples of eight pairs.
Follow its own instructions. The single-kernel commands below use the
standard build and multiples of six pairs. Keep the suites separate.

The [0.8 protocol](optimization-08.md) includes the optional warm-cache
comparison, per-device profile selection and the indexed and normalized
chains. The tools use `build/ftlc-cuda` or the executable named by
`FTLC_CUDA`.

## Compile without a GPU

```bash
python3 -B tools/check_toolchain.py --out artifacts/build01 --arch sm_89 --nvcc-guard
python3 -B tools/verify_build.py artifacts/build01 --arch sm_89 --nvcc-guard
python3 -B tools/time_compile.py --out artifacts/timing01 --arch sm_89 --pairs 6
```

Omit `--arch` in the first command to assemble every target. Each build
directory must be new. The tool saves commands, compiler diagnostics, source
and binary digests and one build duration per image. Use `--unroll 1` to
disable loop expansion, or `--sources csr_spmv` for a single module.

The timing command runs complete compiler CLI processes in a local temporary
directory. It warms up each file, then changes file order and alternates
compiler order in successive passes. It times source to CUBIN, including
process startup, input verification, frontend, PTX generation and assembly.
A changed binary on a repeated invocation aborts the measurement. The
reported total is the median of per-round ratios of the two compiler
totals over the source files.
Use `--no-fmad` for the separate NVCC configuration without contraction.

### Batch compilation

```bash
python3 -B tools/check_toolchain.py --out artifacts/cubins09 --arch sm_89 --cooperative --nvcc-guard
python3 -B tools/verify_build.py artifacts/cubins09 --arch sm_89 --nvcc-guard --cooperative
python3 -B tools/time_compile.py --batch --cooperative --arch sm_89 --pairs 6 --out artifacts/times09
python3 -B tools/verify_timing.py artifacts/times09 --build artifacts/cubins09
```

Batch mode measures one CLI invocation per compiler over the same 17
independent CUDA files. Each invocation creates 17 CUBINs. Both compilers
use `-O3` and one serial process at a time. The working directories are
fresh and source files are staged before starting the clock. FTLC includes
native driver startup and verification of the pinned frontend. NVCC uses its native
multi-input command. Neither compiler reuses a previously compiled module.

Each compiler first establishes its own per-file image hashes outside
the timed runs. A batch warm-up then precedes six measured rounds.
A deterministic shuffle sets the file order for both compilers each round.
Three rounds start with NVCC and three with FTLC. Each clock stops at
process exit. The harness verifies every output against the corresponding
per-file hash after stopping the clock.

The score is the median of the six paired wall-time ratios (NVCC / FTLC).
The 0.9 serial performance thresholds are 12× for a batch and 4× for separate
invocations. For the latter, omit `--batch`
and use a fresh directory in both timing commands. A missed target causes
`verify_timing.py` to exit nonzero after reporting the score. The verifier
checks the order and flags and compares all FTLC images
to the build used for the GPU tests. The NVCC runtime reference uses its
stock device flags with resource reporting. Its files are verified separately.
A batch score describes a complete build of the corpus. Use the single-file
protocol above to estimate the cost of compiling just one modified file.

### Parallel batches

```bash
python3 -B tools/time_compile.py --batch --jobs 4 --cooperative --arch sm_89 --pairs 6 --out artifacts/parallel09
python3 -B tools/verify_timing.py artifacts/parallel09 --jobs 4 --build artifacts/cubins09
```

FTLC runs one CLI with a bounded worker pool. The NVCC arm uses the same
concurrency limit with one process per source. Both clocks include worker
startup and shutdown. The reader checks the declared limit, invocation
order and all output hashes. The parallel score is independent of both
serial thresholds. Four jobs have a separate 7× target.

### Cooperative mode

Add `--cooperative` to both `tools/check_toolchain.py` and
`tools/time_compile.py` to measure the optional parallel schedules.
Keep the same NVCC flags. Start a new output directory for this build.
The generated entry includes the ordinary scalar lowering and guards for
unsupported dimensions. Inspect the entry count in each FTLC build log.
See [the 0.8.0 evaluation](optimization-08.md) for flags, restrictions
and the two-run protocol. The 0.8 performance check requires both a 1.35×
geometric mean and a 1.05× median in each run. A missed performance
target produces a nonzero exit even when every output is correct. `--suite distances`
selects four additional row reductions. `--suite statistics` selects ten more.
`--suite columns` selects the 15 column operations. Each suite has a separate score. The confirmation tool rejects them as inputs
to the original comparison.

### Map and reduce

Build with the same suite name as the runner. The separate arms launch
all producer kernels across the entire input. Both reduction variants
use 64 blocks of 256 threads. Read the
[0.7 protocol](optimization-07.md) for the commands and interpretation.

## Verify before timing

Use an idle GPU reserved for the entire run. The runner selects the first
visible device. It does not reserve a GPU, inspect other queues or police
contention. Apply the host's scheduling and monitoring rules. Discard
contested runs. Never append to or overwrite a previous run.

```bash
python -B -m benchmarks.run --gpu --build artifacts/build01 --sizes edge --reference stock --check-only --batch 8 --output artifacts/check01.jsonl
python -B -m benchmarks.report artifacts/check01.jsonl
python -B -m benchmarks.run --gpu --build artifacts/build01 --reference stock --output artifacts/stock01.jsonl
python -B -m benchmarks.report artifacts/stock01.jsonl
python -B -m benchmarks.run --gpu --build artifacts/build01 --reference nvcc --output artifacts/strict01.jsonl
python -B -m benchmarks.report artifacts/strict01.jsonl
```

Use `--reference stock --nvcc-guard --cases affine_b0c0 affine_b0c1 affine_b1c0 affine_b1c1`
to compare versioned NVCC PTX to the unmodified NVCC entry.
The ordinary third arm for these cases compares guarded FTLC to plain FTLC.

Each size has 30 distinct kernel entries. Three additional affine cases
cover all combinations of a null or non-null bias and a disabled or enabled
clamp. The base vector lengths are 1025, 65537 and 4194317. Matrix sides
are 17, 65 and 193. The CSR rows include empty rows and lengths 127, 128,
129, 255, 256 and 257. These mixed inputs cannot isolate a latency step
at one row length.

* Every arm uses the same device addresses, launch geometry and inputs.
  Before each launch or batch the runner restores the output buffer.
  The runner checks a direct launch, a warm CUDA Graph and the final
  timed batch for each arm. It checks immutable inputs and 256 guard
  bytes on both sides of every buffer at these points. This does not
  detect every invalid read or replace a memory sanitizer.
* Reference results come from independent CPU computations. Inputs use
  small binary fractions for exact checks, with additional rounding ties
  for FP16 and BF16. Softmax uses a double-precision oracle, relative
  tolerance 2e-6 and zero absolute tolerance for probabilities and row
  sums. Nonfinite results fail. This corpus does not cover arbitrary
  IEEE exceptional values or nondeterministic floating-point atomics.
* GPU events bracket a replay of 64 launches by default. Times include
  graph dispatch amortized across the batch. Transfers, graph construction,
  compilation, module loading and correctness checks are outside the
  events. This measures warm repeated execution with cache reuse.
* Use a multiple of six pairs. Two-arm order alternates. Three arms use
  all six permutations. The reader reports median per-launch microseconds,
  median paired reference time divided by FTLC time, median absolute
  deviation of the ratios, win count and even/odd pair medians. Ratios
  above one favor FTLC. Guard effects are separate. Equal-weight geometric
  means give affine one vote per size across its four cases.
* An incomplete, failed, zero-duration or malformed series is rejected.
  A sibling STOP marker invalidates the entire series. A fresh seed can
  be supplied with `--seed`. Keep raw JSONL, build logs and monitoring
  records together outside version control.
