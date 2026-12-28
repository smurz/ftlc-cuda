# Changelog

## [0.9.0](https://github.com/smurz/ftlc-cuda/releases/tag/v0.9.0) · 2026-12-28

- Add an optional C17 driver linked to NVIDIA's PTX Compiler API.
  It assembles from memory and uses a pool of threads for parallel batches.
- Share one FTLC frontend invocation across independent kernels in small
  uncached API batches. Keep individual outputs and atomic publication.
- Add explicit assembler selection, separate cache identities and
  [offline ELF and GPU validation](docs/optimization-09.md).
- Include the C17 sources and Makefile in the Linux binary archive.
  Run `make api` there with a local NVIDIA SDK to build `ftlc-cuda-api`.
  The prebuilt `ftlc-cuda` continues to use external `ptxas`.
- In separate paired tests, the API driver compiled a serial batch of
  17 files 1.347× faster than 0.8.0 and 11.682× faster than NVCC.
  GPU execution stayed near 0.8.0. See [measurements](docs/optimization-09.md).

## [0.8.0](https://github.com/smurz/ftlc-cuda/releases/tag/v0.8.0) · 2026-12-28

This release includes the work from the 0.7 development branch.

### Added

- A native C17 driver and PTX backend built with FTLC 0.4.26. The binary
  archive includes the Linux x86-64 executable and CUDA examples.
- `--batch -j N` compiles independent files concurrently. A successful
  batch publishes all outputs together. The default is serial.
- `--cache-dir` enables content-checked reuse of IR, PTX and CUBINs.
  `--tuning-profile` applies measured settings to a specific target.
- Ten row statistics and 15 column reductions bring the total to 40
  guarded schedules. Cooperative CSR uses fused multiply-add and the
  matrix-vector tile uses fewer live registers.
- [Fusion](docs/fusion.md) now supports indexed reads and writes,
  grid-stride partial sums and row softmax.

### Upgrading from 0.6.0

Use the [native archive](README.md#install-the-binary) or
[build from source](README.md#build-from-source-and-test). The wheel and
Python import path have been retired. Keep the same FTLC 0.4.26 frontend
and `ptxas`. Existing single-file, batch and worker commands still work.
Check `ftlc-cuda --version` in each build environment. Validate numerical
results before enabling cooperative schedules on a new workload.

[Performance and verification](docs/optimization-08.md) ·
[Full changes since 0.6.0](https://github.com/smurz/ftlc-cuda/compare/v0.6.0...v0.8.0)

## [0.6.0](https://github.com/smurz/ftlc-cuda/releases/tag/v0.6.0) · 2026-12-28

### Added

- [`--fuse`](docs/fusion.md) builds a new CUDA entry from a caller-specified
  sequence of FP32 maps. The new entry forwards intermediate values in
  registers. The original entries keep their names and parameter order.
- [`--worker`](docs/cli.md#compile-in-a-worker) accepts one JSON request per
  line, verifies the frontend once and recompiles each source on request.
- Five guarded schedules bring the total to 15. The new operations are
  square matrix multiplication, row dot product, squared row distance,
  L1 norm and maximum absolute value.
- The benchmark harness now checks separate launches and hand-fused NVCC
  against FTLC on identical data. Row reductions and fusion have separate
  reports to keep the original 99 cases comparable.

### Changed

- Linux builds overlap frontend verification with Python imports and
  initialize the PTX backend while the first translation unit compiles.
- Selected row operations on `sm_89` use a smaller scalar fallback loop.
  A recognized one-element cleanup keeps its original loop control.
- Cooperative fusion on `sm_89` uses L2 eviction hints to favor two input
  streams on repeated launches.

### Upgrading from 0.5.0

The FTLC pin remains 0.4.26 for Linux x64. Existing single-file and batch
commands still work. Pass `--unroll 32` to request the earlier default
width explicitly. Fusion requires an explicit pipeline and a host launch
of the added entry. Revalidate floating-point behavior before enabling
cooperative schedules on a new workload.

[Performance and verification](docs/optimization-06.md) ·
[Full changes since 0.5.0](https://github.com/smurz/ftlc-cuda/compare/v0.5.0...v0.6.0)

## [0.5.0](https://github.com/smurz/ftlc-cuda/releases/tag/v0.5.0)

Added serial multi-file builds, ten guarded schedules in total and L2
hints for selected elementwise kernels. [Evaluation](docs/optimization-05.md)

## [0.4.0](https://github.com/smurz/ftlc-cuda/releases/tag/v0.4.0)

Introduced cooperative scheduling based on typed FTLC dataflow and control
flow. [How matching works](docs/ir-scheduling.md)
