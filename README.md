# ftlc-cuda

An experimental, source-available compiler for a small device-only subset of
CUDA C++. It reads a `.cu` file, adapts kernel arguments and thread indices to
FTLC 0.4.26, translates the optimized text IR to PTX and optionally runs
NVIDIA `ptxas` to produce a CUBIN. Each kernel has its original name and
argument order. The generated host adapter is never run.

**New in 0.4.0** &mdash; `--cooperative` selects five schedules from FTLC's
typed control flow and data dependencies. The compiler can recognize equivalent
kernels written with early returns, local variables or inlined helpers.
[Check what matched and see the limits](docs/ir-scheduling.md).

## Performance vs NVCC

**Compilation (0.4.0)** of all 17 examples took a median of **2.408 s** with
`ftlc-cuda --cooperative` and **5.142 s** with NVCC. The median paired speedup was
**2.117×**. FTLC was faster in 102 of 102 file pairs. We timed six passes
after warm-up, alternating compiler order on Linux under WSL. Both used
`-O3` and targeted `sm_89` with CUDA Toolkit 13.4.2. Times include process
startup and assembly from CUDA source to CUBIN.

**GPU execution (0.3.0)** on one RTX 4080 Laptop GPU showed geometric mean
speedups of **1.1768× and 1.1787×** with `--cooperative` over stock NVCC.
Each run covered 30 kernels at three sizes. All 99 cases per run passed
correctness checks. The median case was close to parity.

| Input seed | Pairs per case | Edge | Small | Large | Median case | FTLC faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 780329 | 18 | 1.1192× | 1.1270× | 1.2920× | 1.0008× | 56/99 |
| 501928 | 24 | 1.1194× | 1.1287× | 1.2961× | 1.0006× | 60/99 |

The opt-in schedules changed how five kernels split the work across GPU
threads. Their gains depend on input size. Excluding the large histogram
lowers the overall means to 1.1395× and 1.1413×.

| Kernel and input | NVCC (µs) | FTLC (µs) | Speedup |
| --- | ---: | ---: | ---: |
| Histogram, large | 396.224 | 19.086 | 20.752× |
| Softmax, large | 288.358 | 31.046 | 9.277× |
| Transpose, large | 81.294 | 25.767 | 3.136× |
| Inclusive block scan, large | 57.512 | 40.056 | 1.435× |
| CSR matrix-vector product, large | 248.936 | 201.456 | 1.249× |
| Histogram, edge | 1.712 | 1.792 | 0.955× |

Kernel times are medians for seed 780329. Speedups use paired NVCC / FTLC
ratios, so they can differ from the ratios of the displayed medians.
The GPU runs used separate NVCC builds with the default optimization flags
and `-Xptxas=-v` for resource reporting.

Version 0.4.0 reproduced all 17 measured FTLC CUBINs byte for byte on
`sm_89`. The new source variants have no GPU timings yet. See the
[GPU results and reproduction steps](docs/cooperative-results.md) and
[0.4.0 offline checks](docs/ir-scheduling.md#verification).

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
scan. The argument list and launch dimensions stay the same. The code retains
a scalar route for unsupported shapes. An unmatched computation or explicitly
versioned entry keeps its regular lowering. With `-v` the compiler prints
the count and each selected rule, for example
`cooperative schedule csr_spmv -> sparse_dot`. A runtime guard can still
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
  increment of one or two and an invariant upper bound. The default is
  32 source iterations, accounting for two-way frontend unrolling.
  Use 1 for the original loop. The compiler peels partial chunks and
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
