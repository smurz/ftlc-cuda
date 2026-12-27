# ftlc-cuda

An experimental, source-available compiler for a small device-only subset of
CUDA C++. It reads a `.cu` file, adapts kernel arguments and thread indices to
FTLC 0.4.26, translates the optimized text IR to PTX and optionally runs
NVIDIA `ptxas` to produce a CUBIN. Each kernel has its original name and
argument order. The generated host adapter is never run.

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

## Current scope

* Device-only files containing one or more `__global__ void` functions,
  optionally `extern "C"`. The generated PTX always exports unmangled names.
  Only `<stdint.h>` and `<cuda_runtime.h>` include lines are recognized.
* Named scalar and single-pointer arguments with 32/64-bit integer and
  floating-point types. Arithmetic support depends on the IR instruction.
  Thread, block and grid indices support x, y and z. The translator handles
  a subset of basic blocks, loops, branches and parallel phi copies.
* Full-warp float shuffles, ballots, integer bit operations and unsigned
  32-bit atomic add, min and OR. Warp operations require all 32 lanes to
  participate with the full mask. Never rely on implicit intrinsic overloads.
* PTX 7.8 with `sm_86` and `sm_89` targets. There is no host launcher,
  device linker, shared memory, block synchronization, user device functions,
  aggregates, templates or general CUDA preprocessing support.
* This is an early prototype. Unsupported constructs can fail during
  adaptation, IR translation or assembly. It is possible for the host
  frontend to accept code with different semantics from CUDA. Validate
  results before deployment.

## Checks

```bash
python3 -B -m unittest discover -v
python3 -B tools/check_toolchain.py --out artifacts/check-01
```

Without `FTLC`, the unit suite skips the real compiler checks. With it, the
tests also interpret a limited subset of the emitted PTX on the CPU for
SAXPY, CSR sparse matrix-vector multiplication, transpose, grid-stride sums,
a two-entry histogram, a warp reduction
and optional bias. These fixtures use small exact values. They do not model
GPU scheduling, memory ordering, performance or arbitrary floating-point
inputs.

The second command requires FTLC, ptxas and nvcc. It builds each example
for both architectures, writes individual compiler logs and CUBINs and
records build times and output hashes in a fresh directory. Single build
times are diagnostic only. No GPU execution or speedup is claimed.

## License

This project is distributed under the [MIT + No Capture License](LICENSE)
(MITNC-1.1, `LicenseRef-MITNC-1.1`). The [upstream license](https://github.com/the-shop/mitnc/blob/v1.1/LICENSE)
defines the exclusions and the conditions for independent use of AI services in Section 2.

FTLC and NVIDIA CUDA tools are external dependencies with their own licenses.
This project is independent of their maintainers.
