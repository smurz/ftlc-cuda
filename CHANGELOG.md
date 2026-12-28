# Changelog

## 0.8.0 in development

- FTLC 0.4.26 builds the C17 driver and PTX backend. Make replaces wheel
  installation in the development checkout. The test oracle remains under
  `tests/reference`. See the [migration steps](README.md#build-a-kernel).
- Added content-checked IR, PTX and CUBIN caching, bounded tuning profiles,
  15 column reductions, and fusion for gather, scatter and row softmax.
- [0.8 results and reproduction](docs/optimization-08.md) separate compilation,
  kernel execution, tuning and multi-launch comparisons.

## 0.7.0 in development

- `--batch -j N` compiles independent files concurrently. The default
  remains serial. The output directory appears only after complete success.
- The Linux driver hashes the first part of a private FTLC image while
  copying the remainder. The entire staged executable is verified before use.
- Ten new [row statistics](examples/extra/statistics.cu) bring the total
  to 25 guarded schedules. CSR uses fused multiply-add on the cooperative
  path. A smaller matrix-vector tile reduces live registers.
- A fused pipeline can now end in a grid-stride partial sum. See the
  [launch contract](docs/fusion.md#fuse-a-grid-stride-sum) and
  [evaluation](docs/optimization-07.md).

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
