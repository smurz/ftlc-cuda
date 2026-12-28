# FTLC CUDA

Compile device-only CUDA C++ kernels to PTX or CUBIN from Linux or WSL.
FTLC CUDA uses the [FTLC 0.4.26 frontend](https://github.com/rysana-os/ftlc/releases/tag/0.4.26),
lowers its typed IR to PTX, and assembles CUBIN with NVIDIA `ptxas` or
the optional [PTX Compiler API](docs/optimization-09.md).
Your host program loads and launches the kernels.

[Download 0.8.0](https://github.com/smurz/ftlc-cuda/releases/tag/v0.8.0) ·
[What's new](CHANGELOG.md) · [CLI guide](docs/cli.md) ·
[Benchmarks](docs/optimization-08.md) · [License](LICENSE)

**0.8.0 ships a native C17 compiler for Linux x86-64 and WSL.**
FTLC 0.4.26 builds the compiler itself. You can compile CUDA kernels
without Python. The release includes 40 guarded schedules, parallel
batches, [kernel fusion](docs/fusion.md), measured schedule profiles
and an [optional cache](docs/cli.md#reuse-unchanged-work).

**0.9 development builds** can assemble PTX in memory. From a source checkout
with the NVIDIA PTX Compiler headers and static library, run `make api`
and invoke `build/ftlc-cuda-api`. The [development notes](docs/optimization-09.md)
cover installation and measurements. The original serial batch compiled
**1.35× faster than the 0.8.0 release** and **11.68× faster than NVCC**
in separate paired tests on WSL. GPU execution stayed near 0.8.0 levels.
The published 0.8.0 binaries use the external assembler.

## Install the binary

Start in a new directory. Download the binary archive and its checksum
list, then verify the archive before extracting it.

```bash
set -e
release=https://github.com/smurz/ftlc-cuda/releases/download/v0.8.0
pkg=ftlc-cuda-0.8.0-linux-x86_64
curl -fLO "$release/$pkg.tar.gz"
curl -fLO "$release/SHA256SUMS"
sha256sum -c --ignore-missing SHA256SUMS
tar -xzf "$pkg.tar.gz"
cd "$pkg"
export PATH="$PWD/bin:$PATH"
ftlc-cuda --version
```

Expect `ftlc-cuda 0.8.0 (C17)`. If an older Python installation appears,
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

For a CUBIN, put NVIDIA `ptxas` on `PATH` or set `PTXAS` to its full
path. Choose a target supported by your GPU and toolkit.

```bash
ftlc-cuda examples/elementwise.cu -arch=sm_89 -v -o artifacts/elementwise.cubin
```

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

## 0.8.0 performance

On the [measured revision](https://github.com/smurz/ftlc-cuda/commit/84084b278764228ad2478be9acd3685b85bb0383),
FTLC built the 25-file C17 compiler in **104.75 ms** versus
2,722.35 ms with GCC 13.3. The paired speedup was 25.85× on this build.

The CUDA comparison used the same 17 files and six alternating pairs
on WSL, CUDA Toolkit 13.4.2 and `sm_89`. Both tools used `-O3`.
No compiler output was reused.

| Source to CUBIN | NVCC, ms | FTLC CUDA, ms | Paired speedup | Goal | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| 17 separate CLI calls | 4,919.65 | 1,305.10 | 3.742× | 4× | Missed |
| One serial batch | 4,728.00 | 572.97 | 8.267× | 10× | Missed |
| Four concurrent files | 1,381.11 | 192.10 | 7.195× | 7× | Met |

For the 99 original GPU cases, the earlier 0.8 images averaged
**1.272× and 1.270×** over stock NVCC on an RTX 4080 Laptop.
The median case was 1.005× and 1.003×. Both execution goals were missed.
The C port reproduced the same CUBINs. The [full report](docs/optimization-08.md)
covers the CPU tests, separate column and fusion results, warm cache
behavior and reproduction commands.

The [0.6.0 report](docs/optimization-06.md) covers the previous Python release.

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

Use the [source archive](https://github.com/smurz/ftlc-cuda/releases/download/v0.8.0/ftlc-cuda-0.8.0-source.tar.gz)
or check out `v0.8.0` to reproduce that release. For development features
use the current source tree. From the root, [set up the frontend](#build-a-kernel),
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
