# FTLC CUDA

Compile device-only CUDA C++ kernels to PTX or CUBIN from Linux or WSL.
FTLC CUDA uses the [FTLC 0.4.26 frontend](https://github.com/rysana-os/ftlc/releases/tag/0.4.26),
lowers its typed IR to PTX, and assembles CUBIN with NVIDIA `ptxas` or
the optional [PTX Compiler API](docs/optimization-09.md).
Your host program loads and launches the kernels.

[Download 0.9.0](https://github.com/smurz/ftlc-cuda/releases/tag/v0.9.0) ·
[What's new](CHANGELOG.md) · [CLI guide](docs/cli.md) ·
[Benchmarks](docs/optimization-09.md) · [License](LICENSE)

**0.9.0 adds in-memory assembly and shared frontend work for batches.**
On our 17-file benchmark the API build compiled **1.35× faster than
0.8.0** and **11.68× faster than NVCC** in separate paired comparisons.
[GPU execution](#090-performance) stayed close to 0.8.0.

The native C17 compiler runs on Linux x86-64 and WSL without Python.
It supports 40 guarded GPU schedules, [kernel fusion](docs/fusion.md),
parallel batches and [optional caching](docs/cli.md#reuse-unchanged-work).

| Choose a driver | How to get it | CUBIN assembly |
| --- | --- | --- |
| `ftlc-cuda` | Prebuilt in the Linux archive or run `make` | External NVIDIA `ptxas` |
| `ftlc-cuda-api` | [Run `make api`](#build-the-api-driver) in either archive | NVIDIA PTX Compiler API in the driver process |

## Install the binary

Start in a new directory. Download the binary archive and its checksum
list, then verify the archive before extracting it.

```bash
set -e
release=https://github.com/smurz/ftlc-cuda/releases/download/v0.9.0
pkg=ftlc-cuda-0.9.0-linux-x86_64
curl -fLO "$release/$pkg.tar.gz"
curl -fLO "$release/SHA256SUMS"
sha256sum -c --ignore-missing SHA256SUMS
tar -xzf "$pkg.tar.gz"
cd "$pkg"
export PATH="$PWD/bin:$PATH"
ftlc-cuda --version
```

Expect `ftlc-cuda 0.9.0 (C17)`. If an older Python installation appears,
check `command -v ftlc-cuda` or invoke `./bin/ftlc-cuda` directly.

## Build a kernel

Run this in the extracted package or a source checkout. The pinned
FTLC frontend is a separate download. If you already have the verified
executable, set `FTLC` to its absolute path and skip this block.

```bash
set -e
mkdir -p artifacts
export FTLC="$PWD/artifacts/ftlc"
curl -fL https://github.com/rysana-os/ftlc/releases/download/0.4.26/ftlc-x64-linux -o "$FTLC"
echo '35bc9b7788f7ef1c1d06a6cd2fb5c19b9ebf605885cfb7be2b5abb9445e9a61c  artifacts/ftlc' | sha256sum -c -
chmod +x "$FTLC"
```

For a source checkout, [build the driver](#build-from-source-and-test)
before continuing. The driver checks the frontend with Linux SHA-256 or
`/usr/bin/openssl`. Generating PTX requires no GPU or CUDA Toolkit.

```bash
mkdir -p artifacts
ftlc-cuda examples/elementwise.cu -arch=sm_89 --ptx -o artifacts/elementwise.ptx
```

For a CUBIN with the standard driver, put NVIDIA `ptxas` on `PATH` or set `PTXAS` to its full
path. Choose a target supported by your GPU and toolkit.

```bash
ftlc-cuda examples/elementwise.cu -arch=sm_89 -v -o artifacts/elementwise.cubin
```

## Build the API driver

In the extracted Linux package or source tree, set up [the pinned
frontend](#build-a-kernel) and install GNU Make, GCC, libstdc++ and
the NVIDIA PTX Compiler headers and static library. Point
`NVPTXCOMPILER` at the SDK directory containing `include` and `lib`
or `lib64`. The SDK is a separate dependency.

```bash
make api NVPTXCOMPILER=/usr/local/cuda
export FTLC_CUDA="$PWD/build/ftlc-cuda-api"
"$FTLC_CUDA" --version
"$FTLC_CUDA" --batch --cooperative --jobs 4 -arch=sm_89 examples/*.cu -o artifacts/images09
```

Use a fresh output directory. The API executable assembles PTX in
memory by default. Pass `--assembler ptxas` to use an external tool.
`FTLC_CUDA` also selects this executable for the benchmark harness.
See the [build requirements and batch rules](docs/optimization-09.md#build-and-use).

## Fuse elementwise kernels

The [example](examples/elementwise.cu) mixes two arrays, applies ReLU
and computes squared error in separate kernels. If only the final
result matters, add an entry that performs all three operations.

```bash
ftlc-cuda examples/elementwise.cu -arch=sm_89 --cooperative \
  --fuse mix_loss=mix,relu,squared_error -o artifacts/loss.cubin
```

Launch `mix_loss(x, y, alpha, target, dst, n)` once over the same range.
The new entry keeps intermediate values in registers. All original
kernels remain callable with their existing argument order. Use
disjoint inputs and output, with no other consumers of the intermediate
arrays. See the [fusion contract and examples](docs/fusion.md).

## 0.9.0 performance

The API driver and NVCC compiled the same 17 CUDA files under WSL with
CUDA Toolkit 13.4.2 and `sm_89`. Both used `-O3`. FTLC CUDA used
`--cooperative`. Each row reports medians from six alternating pairs,
including process startup and frontend verification, with no cache or
NVCC fallback. Speedups are medians of the paired time ratios.

| Source to CUBIN | NVCC | FTLC CUDA API | Speedup | Target |
| --- | ---: | ---: | ---: | --- |
| One serial batch | 4,948.67 ms | 424.04 ms | **11.682×** | 12× missed |
| Four concurrent files | 1,455.80 ms | 168.68 ms | **8.795×** | 7× met |
| 17 separate CLI calls | 5,618.71 ms | 1,496.62 ms | **3.670×** | 4× missed |

In a direct serial comparison the API driver took 438.43 ms versus
584.96 ms for the 0.8.0 binary, a paired **1.347×** speedup.

On an RTX 4080 Laptop, the original 99 cases reached **1.271× and
1.272×** geometric mean speedup over stock NVCC. The median case reached
1.004× and 1.006×. Both the 1.35× mean and 1.05× median goals remain open.
The experimental `--unroll 1` setting compiled at 13.386× but reduced
GPU speedup to about 1.23×, so the default loop settings are unchanged.

The [measurement report](docs/optimization-09.md) covers the tested
revision, all four offline targets, correctness and reproduction commands.
See also the [0.8.0 measurements](docs/optimization-08.md).

## Choose a compilation mode

| Goal | Option | What changes |
| --- | --- | --- |
| Build several files | [`--batch`](docs/cli.md#compile-a-batch) | Share startup and verification, emit one file per source. |
| Reuse unchanged work | [`--cache-dir DIR`](docs/cli.md#reuse-unchanged-work) | Validate cached IR, PTX and CUBIN outputs on a trusted machine. |
| Select measured settings | [`--tuning-profile FILE`](docs/cli.md#select-a-schedule-profile) | Apply an explicit profile for one target with `--cooperative`. |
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

Use the [source archive](https://github.com/smurz/ftlc-cuda/releases/download/v0.9.0/ftlc-cuda-0.9.0-source.tar.gz)
or check out `v0.9.0`. From the project root, [set up the frontend](#build-a-kernel),
then run the following commands with GNU Make.

```bash
make
export PATH="$PWD/build:$PATH"
ftlc-cuda --version
```

`make` uses the compiler specified by `FTLC` unless `CC` is set.
`make CC=gcc OUTPUT=build/ftlc-cuda-gcc` produces a second driver.
`make install PREFIX="$HOME/.local"` installs the default executable.
Keep `FTLC` set at runtime or make `ftlc` available on the command path.

Only the independent test and benchmark harnesses require Python 3.10+
and NumPy. The previous implementation lives in `tests/reference` for
differential checks. Run these commands after building the native driver.

```bash
python3 -m pip install 'numpy>=2'
python3 -B -m unittest discover -v
```

See [benchmarks](docs/benchmarks.md) for CUDA Toolkit requirements and
reproduction commands.

## License

This project is distributed under the [MIT + No Capture License](LICENSE)
(MITNC-1.1, `LicenseRef-MITNC-1.1`). The [upstream license](https://github.com/the-shop/mitnc/blob/v1.1/LICENSE)
defines the exclusions and the conditions for independent use of AI services in Section 2.

FTLC and NVIDIA CUDA tools are external dependencies with their own licenses.
This project is independent of their maintainers.
