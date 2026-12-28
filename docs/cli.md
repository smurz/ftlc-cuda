# FTLC CUDA command line

Use the [0.9.0 binary](../README.md#install-the-binary) or
[build from source](../README.md#build-from-source-and-test). Follow the
[frontend setup](../README.md#build-a-kernel) and run the examples from
the extracted directory or repository root. Put `bin` or `build` on
`PATH` and keep `FTLC` set to the pinned executable. Verify the active
compiler with `ftlc-cuda --version`.
The [0.6.0 guide](https://github.com/smurz/ftlc-cuda/blob/v0.6.0/docs/cli.md)
covers the legacy Python wheel.

## Build one file

```bash
mkdir -p artifacts
ftlc-cuda examples/saxpy.cu --ptx -arch=sm_89 -o artifacts/saxpy.ptx
ftlc-cuda examples/transpose.cu --cooperative -arch=sm_89 -v \
  --keep artifacts/inspect -o artifacts/transpose.cubin
```

| Option | Behavior |
| --- | --- |
| `-o PATH` | Write the complete result after successful compilation. The parent directory must exist. |
| `--ptx` | Emit PTX instead of invoking the NVIDIA assembler. |
| `-arch=sm_89` | Select a target. The default is `sm_89`. Also accepts `--arch`. |
| `-O3` | The only supported frontend optimization level and the default. |
| `--keep DIR` | Create a fresh directory with the adapted source, frontend IR and generated PTX for CUDA input. |
| `-v` | Print kernel names, phase timings, cooperative rule selections and assembler statistics to stderr. |
| `--no-ptx-opt` | Disable backend loop expansion and peephole optimizations. Incompatible with `--cooperative`. |

`--ftlc`, `--ptxas` and `--nvcc` override the corresponding `FTLC`,
`PTXAS` and `NVCC` environment variables. Unset variables default to
the tools on `PATH`. For the optional fallback, NVCC must recognize
the input's headers, flags and target. Compiler verification and
assembly errors stop the build. Keep inputs and tools trusted.

## Select an assembler

The prebuilt executable and the default `make` build use external `ptxas`.
The [`make api` target](../README.md#build-the-api-driver) works in both
release archives. It produces `build/ftlc-cuda-api`
and selects the linked NVIDIA library by default. Both builds support
`--assembler ptxas`. This option uses `PTXAS` or the executable on `PATH`.
An explicit `--ptxas FILE` also selects external assembly. It conflicts
with `--assembler api`. The API path ignores `PTXAS` and never silently
retries a failed assembly with another tool. `--ptx` skips assembly.

The API build uses one compiler handle per request and up to `--jobs`
threads for a batch. For small uncached API batches, eligible files
share a frontend call. Each source still has its own PTX and output.
`-v` prints the shared file and entry counts. In this mode the per-file
frontend number excludes the shared work. Measure wall time for the
whole batch. Cache-enabled builds keep per-source IR. The CUBIN cache
tracks the driver image for the statically linked assembler and the
assembler executable for external builds.

## Reuse unchanged work

```bash
ftlc-cuda --batch --cooperative examples/*.cu --cache-dir artifacts/cache -o artifacts/first
ftlc-cuda --batch --cooperative examples/*.cu --cache-dir artifacts/cache -o artifacts/next -v
```

Use a private local cache you trust. It stores compiler outputs, including
executable GPU code. Checksums detect damaged entries. Anyone with write
access could replace an entry and its checksum. The caller controls cleanup.

The driver verifies the pinned FTLC executable even for hits. Adapted CUDA
source and the frontend identity determine IR reuse. PTX also depends on
the input, IR, native executable, architecture,
guards, fusion requests, schedule and unroll settings. CUBIN reuse requires
matching PTX, target, assembler binary and flags. `-v` prints hits and misses.
`--keep` can inspect a cached single-file build. NVCC fallback and PTX input
cannot use the cache. Without `--cache-dir` every source is compiled.

## Select a schedule profile

Use `--cooperative --tuning-profile profile.json` for a workload with a
[measured profile](optimization-08.md). For example, this file selects
16-lane softmax groups wherever the exact row pattern matches on Ada.

```json
{"arch":"sm_89","schedules":{"normalize_exp":{"group":16}}}
```

Overrides apply to every matching entry regardless of input size. Use a
separate build for a different workload distribution. A profile mismatch,
duplicate option or unsupported value stops compilation. An explicit
`--unroll` takes priority. The driver never searches or opens a GPU during
compilation. See [supported settings](../src/json.c).

## Compile a batch

Pass independent CUDA files together to share process startup and the verified
FTLC executable. The default is one file at a time. Each source has its own
output file and invokes the frontend separately unless `--cache-dir`
provides a verified IR hit.

```bash
ftlc-cuda --batch --jobs 4 --cooperative -arch=sm_89 examples/*.cu -o artifacts/images
```

`-j N` or `--jobs N` permits up to N simultaneous file builds. N must be a
positive integer. Use fewer jobs when a parent build already runs several
compilers. Each task has its own translation unit and assembler directory.
A failure cancels pending work and waits for active tools before cleanup.
Verbose messages from concurrent builds may interleave.

Choose a new directory under an existing parent. The compiler publishes it
only after the entire batch succeeds. Source stems must be unique. Add
`--ptx` to emit PTX instead of CUBINs. Batch mode cannot combine files with `--fuse`, `--keep`, `--optimize-ptx`
or explicit `--specialize-zero` guards.

## Compile in a worker

A build system can keep the compiler open while files change. Send one
JSON array per line with a source path and an output path. The worker
reads each source again, runs the frontend and returns one JSON response
per line. Paths are relative to the worker's working directory.

```bash
printf '%s\n' '["examples/saxpy.cu","artifacts/one.cubin"]' \
  '["examples/rows.cu","artifacts/two.cubin"]' | \
  ftlc-cuda --worker --cooperative -arch=sm_89
```

The worker replies with `{"ok": true}` on success. It verifies the compiler once at startup. It processes requests
serially until EOF and uses the same options for each. A failed request
returns `{"ok": false, "error": "..."}` and preserves the previous file.
Subsequent requests can still succeed. The process exits nonzero if any
request failed. Keep this process private to trusted build inputs.

## Fuse elementwise kernels

```bash
ftlc-cuda examples/elementwise.cu --cooperative -arch=sm_89 \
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
See [the contract, timings and limitations](fusion.md).

A final grid-stride sum can consume the maps directly. See the
[partial-sum ABI and launch example](fusion.md#fuse-a-grid-stride-sum).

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
scan. It also handles grid-stride sums, squared row norms, row maxima,
block reversal, square matrix-vector products, square matrix multiplication,
row dot products, squared distances, L1 norms and maximum absolute values. These schedules can use fused
multiply-add. The compiler also uses L2 eviction hints for selected
maps with multiple reads and one write. The argument list and launch dimensions stay
the same. Unsupported shapes use the scalar code. Explicit guards take
precedence over cooperative scheduling. With `-v` the compiler prints
the count and each selected rule, such as
`cooperative schedule csr_spmv -> sparse_dot`. Cache hints alone do not
count as a scheduled entry. A runtime guard can still
route a launch to the scalar path.

The [statistics examples](../examples/extra/statistics.cu) add row-wise
L1 and L-infinity distances, sums of absolute products, positive sums and
positive squared norms, sums of cubes and fourth powers, weighted sums of
squares and sums of pairwise minima and maxima. The
[column reductions](../examples/extra/columns.cu) cover 15 transforms
with a different memory layout and bring the count to 40.
Their last arguments are `out, columns, rows`. Use a row-major input
and one logical thread per column. Inputs and intermediate values should be
finite. Floating-point reassociation can change results near cancellation.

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
"${NVCC:-nvcc}" -std=c++20 -arch=sm_89 --ptx examples/optional_bias.cu -o artifacts/affine.ptx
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
  are supported. See [record_math.cu](../examples/record_math.cu).
* Leading static `__shared__` arrays of float, int or unsigned with a
  literal length. Use direct indexing and converged `__syncthreads()`
  for block-local communication. No dynamic allocation, address escapes,
  shared atomics or inter-thread communication through global memory.
* Storage conversion between float and FP16/BF16 through the explicit
  intrinsics in [conversions.cu](../examples/conversions.cu). No native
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

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| The compiler asks for FTLC 0.4.26 | Verify the Linux x64 download against the pinned digest in the [README](../README.md#build-a-kernel). |
| Cannot find `ptxas` or it rejects the architecture | Set `PTXAS` to a compatible toolkit executable or use `--ptx` to inspect the code. |
| A kernel runs without the expected cooperative schedule | Inspect `-v` and the PTX under `--keep`. Check the IR pattern and the runtime shape guards. |
| A fusion request fails | Check the [argument order, bounds check and memory access rules](fusion.md#contract). The compiler cannot infer dependencies between arbitrary launches. |
| A batch or inspection directory already exists | Use a fresh destination. The compiler protects existing directories. |
