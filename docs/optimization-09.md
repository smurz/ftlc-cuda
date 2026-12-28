# FTLC CUDA 0.9.0 measurements

The optional Linux driver builds CUBINs with NVIDIA's
[PTX Compiler API](https://docs.nvidia.com/cuda/archive/13.4.2/ptx-compiler-api/index.html).
On our original 17-file serial batch this version took 438.43 ms versus
584.96 ms for the published 0.8.0 driver in a direct comparison. The
median paired speedup was **1.347×**. That includes the new frontend
batching, driver build and assembler changes together.

Timings come from [revision e06039f](https://github.com/smurz/ftlc-cuda/commit/e06039ff0901207cf9a0e0fec75b1d90568b22c9).
The release changes the driver version string, packaging, CI and
documentation. The PTX lowering and assembly paths are unchanged.

## Build and use

The [Linux archive](../README.md#install-the-binary) ships the standard
`ftlc-cuda` executable. Both release archives contain the sources needed
to build the API driver with your own SDK. Use the full source archive or
a Git checkout for tests and benchmarks.

Set up [FTLC 0.4.26](../README.md#build-a-kernel). The API build needs a
Linux x86-64 GNU toolchain with glibc, pthreads, libstdc++, the NVIDIA
`include/nvPTXCompiler.h` header and `libnvptxcompiler_static.a` in `lib`
or `lib64`. We used the CUDA 13.4.2 distribution, component 13.4.92.
The [CPU workflow](../.github/workflows/cpu.yml) pins the SDK download and checksum.

```bash
export NVPTXCOMPILER=/usr/local/cuda
make -B api
export FTLC_CUDA="$PWD/build/ftlc-cuda-api"
mkdir -p artifacts
"$FTLC_CUDA" --version
"$FTLC_CUDA" examples/saxpy.cu -arch=sm_89 -o artifacts/saxpy.cubin
"$FTLC_CUDA" --batch --jobs 4 --cooperative examples/*.cu -o artifacts/images09
```

Use the SDK directory for `NVPTXCOMPILER`. Override `API_LIB` if the
archive is elsewhere. Rebuild with `-B` after changing SDKs. The C17
driver uses GCC for this build because the FTLC 0.4.26 linker could not
link the external static archive in our tests. The CUDA source frontend
is still the pinned FTLC executable. The default `make` target remains
FTLC-built and uses external `ptxas`. See [assembler selection](cli.md#select-an-assembler).

The API driver passes PTX in memory to a fresh compiler handle, then
publishes the returned image through an atomic rename. The normal API
path needs no temporary PTX or CUBIN file in the compiler work directory.
Inspection and explicit caches still write artifacts. The adapted C++
and typed IR still pass through files. The NVIDIA library still owns
instruction selection, register allocation and encoding.

For uncached API batches without NVCC fallback, the driver can group
frontend work for up to 32 regular files totaling at most 256 KiB.
These bounds limit arena size and pairwise name checks. A source with
type declarations, helpers or an entry name appearing in another
file stays separate. The remaining independent entries share one
`--emit-ir` call. Each file retains its own lowering and assembly.
The batch publishes only after all jobs succeed. With `--jobs` the driver
uses POSIX threads with private request storage and compiler handles.
The normal driver keeps its process-based parallelism.

## Compile time

Linux under WSL, CUDA 13.4.92 tools, `sm_89`, `-O3`, one warm-up and six
measured pairs with alternating order. All 17 original files were rebuilt
with no cache or NVCC fallback. FTLC CUDA used `--cooperative`. NVCC used
its default floating-point settings. Timings include startup, frontend
verification and output. The median of paired ratios differs from the
ratio of the displayed median times. Each row had a separate matched
baseline. Runs overlapping other local builds or tests were excluded.

| Build | NVCC ms | API ms | Paired speedup | Target |
| --- | ---: | ---: | ---: | ---: |
| Serial batch | 4,948.67 | 424.04 | **11.682×** | 12× missed |
| Four concurrent files | 1,455.80 | 168.68 | **8.795×** | 7× met |
| 17 separate invocations | 5,618.71 | 1,496.62 | **3.670×** | 4× missed |
| Serial experiment with `--unroll 1` | 4,979.45 | 374.10 | **13.386×** | separate experiment |

An earlier API build without shared frontend work took 487.95 ms
against 4,663.77 ms for NVCC (9.599×). The serial default remains
below the 12× target. The experiment with shorter loops cleared 12×
at the cost of GPU performance. It remains an explicit option.
We also tested accelerated assembler optimization modes in a pilot.
Peak register use rose from 64 to 98, so the driver keeps the normal
assembler settings.

## Correctness and execution

The API build ran 99 CPU tests. The default build ran 95 tests and
skipped the four SDK-only tests. A host build with AddressSanitizer and
UBSan compiled all 20 modules with four workers and reproduced the checked
`sm_89` CUBINs without diagnostics. The FTLC-built driver and the two GCC
drivers also emitted byte-identical cooperative PTX for the 20 examples.
With both default and compact loops,
20 examples on four offline targets produced 160 comparisons and
472 matching machine code sections. API results matched byte for byte
between one and four jobs and against separate frontend calls.
Against `ptxas`, all section contents other than the NVIDIA tool note
matched, including instructions, constants, symbols and kernel metadata.
The SDK's build string in `.note.nv.tkinfo` can change padding and
file offsets. The validator checks section attributes, load layout and
tool version. It never rewrites the CUBIN. On `sm_89`, the external
assembler reproduced all 20 default images from 0.8.0.

For each loop setting, the `sm_89` verification build contained 62 images
and 179 entries across the API and reference arms. The peak was 64
registers with no reported spill traffic. The RTX 4080 Laptop GPU ran
1,222 schedule edge checks and 186 cases across the four suites.
Only this GPU was tested. A queue alert stopped an earlier run, whose
results were discarded.

| Warm GPU execution versus stock NVCC, original 99 cases | Seed 901131, 18 pairs | Seed 913203, 24 pairs |
| --- | ---: | ---: |
| Default, entry and size geometric mean | 1.2708× | 1.2724× |
| Default, median case | 1.0043× | 1.0059× |
| Default, cases faster | 66 / 99 | 66 / 99 |
| Default, large subset | 1.5691× | 1.5684× |
| `--unroll 1`, entry and size geometric mean | 1.2325× | 1.2319× |
| `--unroll 1`, median case | 1.0007× | 1.0019× |

Both configurations missed the 1.35× mean and 1.05× median goals.
The default was close to [0.8.0](optimization-08.md#gpu-execution).
The compact mode particularly hurt small matrix operations. For example,
on seed 901131 small matmul dropped from 1.61× to 0.61× versus stock NVCC.
The GPU tests use the same inputs, geometry and reference checks described
in [the benchmark protocol](benchmarks.md). Each timed graph batch contains
64 launches. These timings exclude compilation and loading.

## Reproduce

Use a fresh output directory for each run. With `FTLC_CUDA` set to the
API binary above, install Python 3.10+, NumPy 2 and the CUDA toolkit
with complete headers, `nvcc` and `ptxas`. The following checks use no GPU.

```bash
python3 -B -m unittest discover -v
python3 -B tools/compare_assemblers.py --out artifacts/sections09.jsonl
python3 -B tools/check_toolchain.py --out artifacts/build09 --arch sm_89 --cooperative --nvcc-guard
python3 -B tools/verify_build.py artifacts/build09 --arch sm_89 --cooperative --nvcc-guard
python3 -B tools/time_compile.py --cooperative --batch --pairs 6 --arch sm_89 --out artifacts/serial09
python3 -B tools/verify_timing.py artifacts/serial09 --build artifacts/build09
```

For four workers add `--jobs 4` to both timing and verification commands.
For individual files omit `--batch`. For compact loops add `--unroll 1`
to `check_toolchain.py`, `time_compile.py` and `verify_timing.py` and
use the corresponding build directory throughout. Verification exits
nonzero on a missed performance goal, even when every image matched.

To compare against the [0.8.0 Linux release](https://github.com/smurz/ftlc-cuda/releases/tag/v0.8.0),
give its extracted executable to the direct comparison. This checks the
release checksum, compares ELF sections, then checks every timed image
against that arm's warm-up.

```bash
python3 -B tools/time_assemblers.py --release /path/to/0.8.0/bin/ftlc-cuda --out artifacts/release09
```

On an idle compatible GPU run these commands separately for each build.
The final command enforces the unchanged execution targets.

```bash
build=artifacts/build09
python3 -B -m benchmarks.check_schedules --gpu --build "$build"
for suite in columns distances statistics; do
  python3 -B -m benchmarks.run --gpu --build "$build" --reference stock --suite "$suite" \
    --check-only --batch 64 --pairs 6 --output "$build/$suite.jsonl"
  python3 -B -m benchmarks.report "$build/$suite.jsonl"
done
python3 -B -m benchmarks.run --gpu --build "$build" --reference stock --batch 64 \
  --seed 901131 --pairs 18 --output "$build/a.jsonl"
python3 -B -m benchmarks.run --gpu --build "$build" --reference stock --batch 64 \
  --seed 913203 --pairs 24 --output "$build/b.jsonl"
python3 -B -m benchmarks.confirm --build "$build" "$build/a.jsonl" "$build/b.jsonl"
```

## Rebuild the release packages

From a Linux checkout of `v0.9.0` with `FTLC` set, run the packaging
script against the committed tree. Use a new directory on a Linux filesystem.

```bash
mkdir -p artifacts
bash tools/package-release.sh 0.9.0 artifacts/package09
(cd artifacts/package09/dist && sha256sum -c SHA256SUMS)
```

The output contains a Linux x86-64 archive, a complete source archive
and the checksums of both. The pinned FTLC frontend and NVIDIA tools
are separate dependencies.
