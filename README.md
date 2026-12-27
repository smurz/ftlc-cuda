# ftlc-cuda

An experimental, source-available compiler for a small device-only subset of
CUDA C++. It reads a `.cu` file, adapts kernel arguments and thread indices to
FTLC 0.4.26, translates the optimized text IR to PTX and optionally runs
NVIDIA `ptxas` to produce a CUBIN. Each kernel has its original name and
argument order. The generated host adapter is never run.

**0.6 development preview** can [fuse a chain of FP32 maps](#fuse-elementwise-kernels)
and run as a [persistent compiler](#compile-in-a-worker). It also recognizes
15 guarded GPU schedules from typed FTLC IR.

### Single-kernel and build measurements

The following numbers are from the [previous preview build](docs/optimization-06.md)
at `d9bbbdb`. The original benchmark suite contains individual kernels.
Fusion has its own [multi-kernel measurements](docs/fusion.md#evaluation).

| 0.6 preview vs stock NVCC | Paired speedup | Target |
| --- | ---: | ---: |
| Serial batch of 17 files | **7.639×** | ≥7× |
| 17 separate CLI invocations | 2.905× | ≥3× |
| GPU geometric mean, original suite | 1.2625× and 1.2668× | ≥1.30× |
| GPU median, original 99 cases | 1.0086× and 1.0060× | ≥1.05× |

Only the batch target was met. Four additional row reductions averaged
1.742× over 12 separately scored cases on one input seed. This result
is excluded from the original suite. Both GPU suites ran on a single
RTX 4080 Laptop GPU. Compilation used CUDA Toolkit 13.4.2 under WSL.

## 0.5.0 release performance vs NVCC

**Compilation** of all 17 example files to CUBIN used CUDA Toolkit
13.4.2, `-O3` and `sm_89` on Linux under WSL. Both tools ran serially,
with the same invocation count and no reuse of compiled outputs. The
speedup is the median of six paired wall-time ratios after warm-up.

| Build mode | NVCC median | FTLC median | Paired speedup |
| --- | ---: | ---: | ---: |
| One batch of 17 files | 5.883 s | 1.006 s | **5.687×** |
| 17 separate invocations | 6.173 s | 3.139 s | 1.975× |

Batch mode shares Python startup and compiler verification across files.
Both measurements use `--cooperative`. For isolated edits, use the
[per-file results](docs/optimization-05.md#compilation-results).

**GPU execution** on one RTX 4080 Laptop GPU reached **1.25985× and
1.25989×** over stock NVCC. The metric is a geometric mean across 30
kernels and three input sizes. All 99 cases per run passed the same
correctness checks as in 0.4.0. The typical case stayed close to parity.

| Input seed | Pairs per case | Edge | Small | Large | Median case | FTLC faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 355613 | 18 | 1.1248× | 1.1473× | 1.5497× | 1.0051× | 65/99 |
| 690379 | 24 | 1.1286× | 1.1451× | 1.5474× | 1.0071× | 66/99 |

| Kernel and input | NVCC (µs) | FTLC (µs) | Paired speedup |
| --- | ---: | ---: | ---: |
| Histogram, large | 395.704 | 19.230 | 20.602× |
| Softmax, large | 285.720 | 29.638 | 9.654× |
| Grid-stride sums, large | 38.728 | 10.200 | 3.784× |
| Transpose, large | 91.976 | 28.072 | 3.271× |
| Squared row norms, large | 28.982 | 11.413 | 2.536× |
| Dense matrix-vector product, large | 11.560 | 6.448 | 1.790× |
| Inclusive block scan, large | 57.048 | 36.016 | 1.584× |
| Row maxima, large | 15.528 | 11.341 | 1.373× |
| CSR matrix-vector product, large | 239.608 | 193.232 | 1.243× |
| Block reversal, large | 19.838 | 19.896 | 0.990× |
| Histogram, edge | 1.912 | 2.231 | 0.958× |

Times are per-launch medians for seed 355613. Speedups use the median
of paired NVCC / FTLC ratios, which can differ from the ratio of medians.
These are warm CUDA Graph replays of 64 launches with cache reuse.
Removing the large histogram lowers the means to 1.2209× and 1.2206×.
[Reproduce the measurements](docs/optimization-05.md#verification).

## Build a kernel

Use Linux x86-64 or WSL, Python 3.10+ and the pinned
[FTLC release](https://github.com/rysana-os/ftlc/releases/tag/0.4.26).
The package uses only the Python standard library at runtime.
The assembler is optional for PTX output. Compilation needs no GPU.

```bash
mkdir -p artifacts
curl -fL https://github.com/rysana-os/ftlc/releases/download/0.4.26/ftlc-x64-linux -o artifacts/ftlc
export FTLC="$PWD/artifacts/ftlc"
# Use the matching executables from your CUDA Toolkit, or put them on PATH.
export PTXAS=/usr/local/cuda/bin/ptxas
export NVCC=/usr/local/cuda/bin/nvcc
python3 -m ftlc_cuda examples/saxpy.cu -arch=sm_89 -O3 --ptx -o artifacts/saxpy.ptx
python3 -m ftlc_cuda examples/transpose.cu -arch=sm_86 -v -o artifacts/transpose.cubin
```

The compiler verifies the FTLC executable against SHA-256
`35bc9b7788f7ef1c1d06a6cd2fb5c19b9ebf605885cfb7be2b5abb9445e9a61c` before
running it. Use trusted sources and tools. To install the console command
inside a Python virtual environment, run `python3 -m pip install .` and
replace `python3 -m ftlc_cuda` with `ftlc-cuda`.

`--keep NEW_DIR` stores the adapter, IR and PTX. `--no-ptx-opt` disables
address folding, mask rematerialization and predicate reuse. FTLC always
uses `-O3`. Use `--ftlc PATH` and `--ptxas PATH` to override the environment.

## Compile a batch

Pass independent CUDA files together to share Python startup and the verified
FTLC executable. Compilation stays serial. Every source gets a fresh frontend
invocation and its own output file. No compiled results are cached.

```bash
python3 -m ftlc_cuda --batch --cooperative -arch=sm_89 examples/*.cu -o artifacts/images
```

Choose a new directory under an existing parent. The compiler publishes it
only after the entire batch succeeds. Source stems must be unique. Add
`--ptx` to emit PTX instead of CUBINs. Use single-file mode for `--keep`,
`--optimize-ptx` and explicit `--specialize-zero` guards.

## Compile in a worker

A build system can keep the compiler open while files change. Send one
JSON array per line with a source path and an output path. The worker
reads each source again, runs the frontend and returns one JSON response
per line. Paths are relative to the worker's working directory.

```bash
printf '%s\n' '["examples/saxpy.cu","artifacts/one.cubin"]' \
  '["examples/rows.cu","artifacts/two.cubin"]' | \
  python3 -m ftlc_cuda --worker --cooperative -arch=sm_89
```

The worker verifies the compiler once at startup. It processes requests
serially until EOF and uses the same options for each. A failed request
returns `{"ok": false, "error": "..."}` and preserves the previous file.
Subsequent requests can still succeed. The process exits nonzero if any
request failed. Keep this process private to trusted build inputs.

## Fuse elementwise kernels

```bash
python3 -m ftlc_cuda examples/elementwise.cu --cooperative -arch=sm_89 \
  --fuse mix_loss=mix,relu,squared_error -o artifacts/loss.cubin
```

Launch `mix_loss(x, y, alpha, target, dst, n)` once to replace three
consecutive launches over the same range. The added entry keeps both
intermediate results in registers. Original entries remain available.
Only use this when the temporary arrays have no other consumers.
Across three chains and three sizes on an RTX 4080 Laptop GPU, the
geometric mean speedup was **2.91× over separate NVCC launches** and
**1.24× over hand-fused NVCC** on two seeds. The median case against
hand fusion was 1.00×. Large arrays accounted for most of the gain.
The benchmark replays warm CUDA Graphs with reused inputs.
See [the contract, timings and limitations](docs/fusion.md).

## Cooperative scheduling

```bash
ftlc-cuda --cooperative examples/csr_spmv.cu -arch=sm_89 -v -o artifacts/dot.cubin
```

Use this mode only for independent outputs with disjoint buffers, immutable
inputs and no concurrent observers of atomic updates. It allows floating-point
reassociation and reciprocal multiplication. Results may differ for ill-conditioned
sums. Use the ordinary compiler when source order or exceptional values matter.

The compiler recognizes a small set of complete computations. It can tile a
transpose, combine histogram counts in shared memory, distribute sparse dot
products and stable softmax across lanes, and use warp shuffles for inclusive
scan. Version 0.5 adds grid-stride sums, squared row norms, row maxima,
block reversal and square matrix-vector products. The 0.6 preview adds
square matrix multiplication, row dot products, squared distances,
L1 norms and maximum absolute values. These schedules can use fused
multiply-add. The compiler also uses L2 eviction hints for selected
maps with multiple reads and one write. The argument list and launch dimensions stay
the same. Unsupported shapes use the scalar code. Explicit guards take
precedence over cooperative scheduling. With `-v` the compiler prints
the count and each selected rule, such as
`cooperative schedule csr_spmv -> sparse_dot`. Cache hints alone do not
count as a scheduled entry. A runtime guard can still
route a launch to the scalar path.

## Guarded specialization

```bash
ftlc-cuda examples/optional_bias.cu -arch=sm_89 -O3 \
  --specialize-zero affine.bias --specialize-zero affine.clamp \
  -o artifacts/affine.cubin
```

When both parameters are zero the generated entry uses a copy of its PTX
with the two loads replaced by constants. This lets the assembler remove
unreachable work. A uniform branch selects the general implementation
whenever either argument is nonzero. The public ABI is unchanged. This
costs extra instructions and code space, so measure it on your workload.

With `--auto-specialize`, the compiler looks for direct tests such as
`if (bias)` and `if (!enabled)`. It versions each matching kernel once for
all selected parameters being zero. This is opt-in. A guard can make a
kernel slower, particularly on the nonzero path.

For a single flat NVCC PTX entry use zero-based parameter indices. This
path preserves NVCC's instructions on the generic path. It does not run
the FTLC frontend.

```bash
"$NVCC" -std=c++20 -arch=sm_89 --ptx examples/optional_bias.cu -o artifacts/affine.ptx
ftlc-cuda --optimize-ptx artifacts/affine.ptx -arch=sm_89 \
  --specialize-zero affine.2 --specialize-zero affine.4 -o artifacts/affine-guard.cubin
```

## Current scope

* Device-only `__global__ void` functions with unmangled exports. The
  adapter recognizes include lines for stdint.h, cuda_runtime.h, cuda_fp16.h
  and cuda_bf16.h. There is no general CUDA preprocessor or host compiler.
* Named scalars and single pointers to supported 32/64-bit types. Thread,
  block and grid indices support x, y and z. IR support covers basic
  blocks, branches, loops and parallel phi copies.
* Short file-scope `__device__` helpers that FTLC can inline, including
  single-type templates. Flat records of 32-bit fields passed by pointer
  are supported. See [record_math.cu](examples/record_math.cu).
* Leading static `__shared__` arrays of float, int or unsigned with a
  literal length. Use direct indexing and converged `__syncthreads()`
  for block-local communication. No dynamic allocation, address escapes,
  shared atomics or inter-thread communication through global memory.
* Storage conversion between float and FP16/BF16 through the explicit
  intrinsics in [conversions.cu](examples/conversions.cu). No native
  half arithmetic, packed vectors or tensor core operations.
* Full-warp float shuffles and ballots require all 32 lanes and a full
  mask. Other operations include unsigned global atomic add, min and OR,
  integer bit operations and approximate `__expf`.
* PTX 7.8 for `sm_86`, `sm_89` and `sm_90`, PTX 8.7 for `sm_120`.
  Assembly requires a toolkit supporting the selected target.
* `--unroll N` controls straight-line read-only loops with an unsigned
  increment of one or two and an invariant upper bound. The CLI selects
  four source iterations for scalar fallbacks of scheduled row reductions,
  CSR and softmax on `sm_89`. Otherwise it uses 32, accounting for two-way
  frontend unrolling. Short cleanup loops can stay scalar. Use 1 for the
  original loop. The compiler peels partial chunks and
  preserves the order of the floating-point operations. The best width
  depends on the workload and GPU.
* `--fallback-nvcc` lets NVCC handle rejected CUDA syntax or unsupported
  IR. The route is printed to stderr. It never masks a failed compiler
  checksum or assembler error and cannot bypass explicit guards.
  The fallback uses NVCC's default arithmetic flags and symbol naming.

The host frontend can accept source with different semantics from CUDA.
Check every new kernel before deployment. The experimental PTX parser
supports flat entries with direct scalar parameter loads and simple
branches. It rejects unsupported signatures and nested scopes.

## Checks and measurements

```bash
python3 -m pip install '.[bench]'
python3 -B -m unittest discover -v
python3 -B tools/check_toolchain.py --out artifacts/check-01 --arch sm_89 --cooperative
python3 -B tools/time_compile.py --out artifacts/timing-01 --arch sm_89 --cooperative --pairs 6
```

Set `FTLC` for real frontend checks. NumPy 2 or later is required for
benchmark tests. The compiler itself uses only the standard library.
The CPU interpreter covers selected kernels and every remainder for the
CSR loop. Use fresh output directories for each run. See the
[benchmark protocol](docs/benchmarks.md) for compiler flags, independent
GPU checks and timing, and the [0.2.0 results](docs/ada-results.md) for
the default scalar schedules.

## License

This project is distributed under the [MIT + No Capture License](LICENSE)
(MITNC-1.1, `LicenseRef-MITNC-1.1`). The [upstream license](https://github.com/the-shop/mitnc/blob/v1.1/LICENSE)
defines the exclusions and the conditions for independent use of AI services in Section 2.

FTLC and NVIDIA CUDA tools are external dependencies with their own licenses.
This project is independent of their maintainers.
