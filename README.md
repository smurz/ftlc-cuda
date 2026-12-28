# FTLC CUDA

Compile device-only CUDA C++ kernels to PTX or CUBIN from Linux or WSL.
FTLC CUDA uses the [FTLC 0.4.26 frontend](https://github.com/rysana-os/ftlc/releases/tag/0.4.26),
lowers its typed IR to PTX, and calls NVIDIA `ptxas` for CUBIN output.
Your host program loads and launches the kernels.

[Download 0.6.0](https://github.com/smurz/ftlc-cuda/releases/tag/v0.6.0) ·
[What's new](CHANGELOG.md) · [CLI guide](docs/cli.md) ·
[Benchmarks](docs/benchmarks.md) · [License](LICENSE)

**0.7 development branch** — run up to four source builds with
`python3 -m ftlc_cuda --batch -j 4 --cooperative examples/*.cu -o artifacts/images`
from the checkout after setting `FTLC` as shown below. The branch adds
[ten row statistics](examples/extra/statistics.cu) and
[map-to-reduction fusion](docs/fusion.md#fuse-a-grid-stride-sum).
The [0.7 evaluation](docs/optimization-07.md) measured **3.14×** for
separate compiler invocations, **7.86×** for serial batches and **5.26×**
with four jobs per compiler. The original 99 GPU cases averaged **1.27×**
on one RTX 4080 Laptop GPU. They missed the 1.35× geometric mean and
1.05× median targets. The released wheel and the tables below cover 0.6.0.

**New in 0.6.0** — fuse consecutive FP32 kernels into one launch,
keep a compiler worker alive across edits, and use five new matrix
and row operations. The compiler now recognizes 15 guarded schedules.

## Build a kernel

You need **Linux x86-64 or WSL** and **Python 3.10+**. The following
example installs the release wheel and builds PTX. It needs neither
a GPU nor a CUDA Toolkit installation.

```bash
python3 -m venv .venv
source .venv/bin/activate
release=https://github.com/smurz/ftlc-cuda/releases/download/v0.6.0
python3 -m pip install "$release/ftlc_cuda-0.6.0-py3-none-any.whl"

mkdir -p artifacts
export FTLC="$PWD/artifacts/ftlc"
curl -fL https://github.com/rysana-os/ftlc/releases/download/0.4.26/ftlc-x64-linux -o "$FTLC"
curl -fL https://raw.githubusercontent.com/smurz/ftlc-cuda/v0.6.0/examples/elementwise.cu -o artifacts/elementwise.cu

ftlc-cuda artifacts/elementwise.cu -arch=sm_89 --ptx -o artifacts/elementwise.ptx
```

The compiler checks the downloaded FTLC executable before running it.
The pinned SHA-256 is
`35bc9b7788f7ef1c1d06a6cd2fb5c19b9ebf605885cfb7be2b5abb9445e9a61c`.
FTLC and the NVIDIA tools are separate downloads.

For a CUBIN, put `ptxas` on `PATH` or set `PTXAS` to its full path.
Choose a target supported by your GPU and toolkit.

```bash
ftlc-cuda artifacts/elementwise.cu -arch=sm_89 -v -o artifacts/elementwise.cubin
```

## Fuse elementwise kernels

The [example](examples/elementwise.cu) mixes two arrays, applies ReLU
and computes squared error in separate kernels. If only the final
result matters, add an entry that performs all three operations.

```bash
ftlc-cuda artifacts/elementwise.cu -arch=sm_89 --cooperative \
  --fuse mix_loss=mix,relu,squared_error -o artifacts/loss.cubin
```

Launch `mix_loss(x, y, alpha, target, dst, n)` once over the same range.
The new entry keeps intermediate values in registers. All original
kernels remain callable with their existing argument order. Use
disjoint inputs and output, with no other consumers of the intermediate
arrays. See the [fusion contract and examples](docs/fusion.md).

## 0.6.0 performance vs NVCC

### Compilation

Six alternating pairs on a warm local filesystem under WSL, CUDA Toolkit
13.4.2, FTLC 0.4.26, `-O3`, `--cooperative` and target `sm_89`.
Both tools built the same 17 files serially without an output cache.

| Source to CUBIN | NVCC median | FTLC CUDA median | Paired speedup |
| --- | ---: | ---: | ---: |
| One batch of 17 files | 4.668 s | 0.664 s | **7.082×** |
| 17 separate CLI processes | 5.093 s | 1.767 s | **2.851×** |

The speedup is the median of paired time ratios. It can differ from the
ratio of the two medians. [Build protocol and results](docs/optimization-06.md#build-performance)

### GPU execution

One RTX 4080 Laptop GPU, warm CUDA Graph replays and reused inputs.
The table reports geometric means over the cases in each suite.
Ratios above 1× favor FTLC CUDA.

| Workload | NVCC baseline | Run 1 | Run 2 |
| --- | --- | ---: | ---: |
| [99 individual kernel cases](docs/optimization-06.md#execution-on-one-rtx-4080-laptop-gpu) | Same kernels | 1.2625× | 1.2668× |
| [9 fused pipeline cases](docs/fusion.md#evaluation) | Separate launches | **2.9084×** | **2.9109×** |
| Same 9 pipelines | Hand-fused CUDA | 1.2404× | 1.2392× |

The pipeline comparison includes the benefit of removing launches and
temporary buffers. Against hand-fused CUDA, the median case was 1.00×.
Large arrays accounted for most of the gain. The median individual
kernel case was 1.009× and 1.006× in the two runs. Some cases slowed
down. The [four additional row operations](docs/optimization-06.md#separate-row-benchmarks)
averaged 1.742× in a separate 12-case run.

## Choose a compilation mode

| Goal | Option | What changes |
| --- | --- | --- |
| Build several files | [`--batch`](docs/cli.md#compile-a-batch) | Share startup and verification, emit one file per source. |
| Handle repeated edits | [`--worker`](docs/cli.md#compile-in-a-worker) | Send JSON path pairs on stdin and receive one reply per request. |
| Parallelize recognized algorithms | [`--cooperative`](docs/cli.md#cooperative-scheduling) | Add guarded schedules for reductions, scans, matrix operations and other patterns. |
| Combine consecutive maps | [`--fuse`](docs/fusion.md) | Add a new entry and select it in your host code. |
| Optimize frequent zero or null arguments | [`--specialize-zero`](docs/cli.md#guarded-specialization) | Add a guarded fast path while preserving the original ABI. |

## Current scope

FTLC CUDA is an experimental, source-available compiler for a
[subset of CUDA C++](docs/cli.md#current-scope). It supports device-only
`__global__ void` entries, selected intrinsics, static shared arrays
and simple device helpers. It does not compile host code, provide a
general CUDA preprocessor or support arbitrary CUDA libraries.

- Targets are `sm_86`, `sm_89`, `sm_90` and `sm_120`. All four were
  checked offline. Only `sm_89` was measured on hardware.
- Cooperative schedules require independent outputs and can change
  floating-point evaluation order. Validate results on your own inputs.
- Use trusted sources and tools. The host frontend can accept constructs
  with different semantics from CUDA. Inspect PTX with `--keep` when
  introducing a new kernel.

## Build from source and test

```bash
git clone --branch v0.6.0 https://github.com/smurz/ftlc-cuda.git
cd ftlc-cuda
python3 -m pip install '.[bench]'
python3 -B -m unittest discover -v
```

Use the environment from [Build a kernel](#build-a-kernel) with `FTLC`
set. The wheel contains the compiler. The source archive also contains
the tests, examples and benchmark tools. NumPy is only needed for the
benchmark harness and its tests. See the [benchmark guide](docs/benchmarks.md)
to reproduce the measurements and the [0.5 evaluation](docs/optimization-05.md)
for the previous release.

## License

This project is distributed under the [MIT + No Capture License](LICENSE)
(MITNC-1.1, `LicenseRef-MITNC-1.1`). The [upstream license](https://github.com/the-shop/mitnc/blob/v1.1/LICENSE)
defines the exclusions and the conditions for independent use of AI services in Section 2.

FTLC and NVIDIA CUDA tools are external dependencies with their own licenses.
This project is independent of their maintainers.
