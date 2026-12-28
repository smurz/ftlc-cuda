# FTLC CUDA

Compile device-only CUDA C++ kernels to PTX or CUBIN from Linux or WSL.
FTLC CUDA uses the [FTLC 0.4.26 frontend](https://github.com/rysana-os/ftlc/releases/tag/0.4.26),
lowers its typed IR to PTX, and calls NVIDIA `ptxas` for CUBIN output.
Your host program loads and launches the kernels.

[Download 0.6.0](https://github.com/smurz/ftlc-cuda/releases/tag/v0.6.0) ·
[What's new](CHANGELOG.md) · [CLI guide](docs/cli.md) ·
[Benchmarks](docs/benchmarks.md) · [License](LICENSE)

**0.8 development branch** uses a native C17 driver and PTX backend.
FTLC 0.4.26 can compile the driver directly. The compiler needs no Python
installation. This checkout supports 40 guarded schedules, indexed and
normalized [fusion](docs/fusion.md), measured schedule profiles and
[optional caching](docs/cli.md#reuse-unchanged-work). See the
[0.8 verification and performance results](docs/optimization-08.md).
The downloadable 0.6 wheel and historical measurements remain separate.

## Build a kernel

Start from the checkout on Linux x86-64 or WSL with Make. Building PTX
requires no GPU or CUDA Toolkit. The driver verifies the pinned frontend
with Linux SHA-256 or the system OpenSSL executable.

```bash
mkdir -p artifacts
export FTLC="$PWD/artifacts/ftlc"
curl -fL https://github.com/rysana-os/ftlc/releases/download/0.4.26/ftlc-x64-linux -o "$FTLC"
echo '35bc9b7788f7ef1c1d06a6cd2fb5c19b9ebf605885cfb7be2b5abb9445e9a61c  artifacts/ftlc' | sha256sum -c -
chmod +x "$FTLC"
make
export PATH="$PWD/build:$PATH"

ftlc-cuda examples/elementwise.cu -arch=sm_89 --ptx -o artifacts/elementwise.ptx
```

The compiler checks the downloaded FTLC executable before running it.
The pinned SHA-256 is
`35bc9b7788f7ef1c1d06a6cd2fb5c19b9ebf605885cfb7be2b5abb9445e9a61c`.
FTLC and the NVIDIA tools are separate downloads.

For a CUBIN, put `ptxas` on `PATH` or set `PTXAS` to its full path.
Choose a target supported by your GPU and toolkit.

```bash
ftlc-cuda examples/elementwise.cu -arch=sm_89 -v -o artifacts/elementwise.cubin
```

Use `make install PREFIX="$HOME/.local"` to install only the native
driver. Keep `FTLC` set, or put the pinned frontend on `PATH`. For
an independent host build, use `make CC=gcc OUTPUT=build/ftlc-cuda-gcc`.
The compiler processes a [subset of device CUDA C++](docs/cli.md).
It does not build the host program.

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

## 0.8 development measurements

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
