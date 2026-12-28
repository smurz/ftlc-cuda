# Cooperative scheduling

The compiler selects a guarded GPU implementation from the typed IR emitted
by FTLC 0.4.26. Selection is opt-in. It requires independent outputs,
disjoint buffers, immutable inputs and no observers of intermediate atomic
updates. Floating-point reductions can change order and use reciprocals.
Use the scalar path if the order or exceptional values matter.

## Try a histogram

Set `FTLC` as shown in the [build instructions](../README.md#build-a-kernel).
Build the C17 driver with `make` and put `build` on `PATH`. No GPU is required.

```bash
mkdir -p artifacts
cat > artifacts/tally.cu <<'CU'
extern "C" __global__ void tally(const unsigned *items, unsigned n,
                                  unsigned *bins, unsigned size) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const unsigned key = items[i];
    if (key < size) atomicAdd(&bins[key], 1);
}
CU
ftlc-cuda artifacts/tally.cu --cooperative -v --ptx \
  -arch=sm_89 -o artifacts/tally.ptx
```

Look for `cooperative schedule tally -> histogram` in stderr. Changing
the increment to `2` should produce `cooperative entries 0`. To inspect
the input graph add `--keep` with a fresh directory and open `device.ir`.

## How selection works

The [rules](../src/rules.inc) describe complete computations using
named blocks, typed operations, ordered memory effects and the values
carried by each control-flow edge. The [matcher](../src/matching.c)
walks the graph and binds each parameter role to a distinct ABI slot. It
never reads the CUDA function body. It can follow reversed integer guards,
forwarding branches, multiple exits, commuted integer additions and products,
and reordered ordinary reads within a block. Reads must stay on the same
side of every write, atomic, shared access and call.

| Verbose rule | Computation | Example of a recognized variation |
| --- | --- | --- |
| `histogram` | Bounded unit increments | Early return and a local key |
| `sparse_dot` | CSR matrix-vector product | Load the column before the weight |
| `transpose` | Row-major matrix transpose | Separate early return for the x bound |
| `normalize_exp` | Stable row softmax | Commute integer index operands |
| `inclusive_scan` | Block prefix sum | Shift the loop offset left by one |

A change to a bound, recurrence, address, barrier or effect can prevent a
match. Unmatched supported kernels keep their ordinary PTX. The existing
runtime guards still select a scalar path for unsupported launches.
A reported match describes compilation only. Check the actual launch
dimensions and measure both paths on the intended workload.

These five rules are specific to the IR shapes and ABI types they check.
The matcher does not prove arbitrary program equivalence or buffer
independence. A different frontend, loop shape, phi ordering or inlining
decision can prevent recognition. CUDA parsing and the supported PTX
operations retain the [existing limitations](../README.md#current-scope).

## Verification

The offline tests use 11 selected forms to exercise the rules. Seven are
histograms (original, renamed, address-of indexing, unsuffixed increment,
local key with early return, reversed comparison, inlined helper). Each
of the other four rules contributes the variation in the table. On those
inputs the 0.3.0 matcher at `b8eeef8` selected 2 of 11, and 0.4.0 selected
11 of 11. The set probes known gaps and cannot estimate coverage on
arbitrary CUDA programs. Negative cases cover altered operations, signed
types, missing barriers, additional stores, incorrect loop steps and
changed graph edges.

The 17 unchanged example modules produced byte-identical CUBINs to 0.3.0
for all 68 cooperative FTLC builds across four architectures. The complete
212-image comparison also includes NVCC, stock NVCC and guarded builds.
The offline environment used Linux x86-64, FTLC 0.4.26 and CUDA Toolkit
13.4.2. No entry reported spills.

For the 11 variants assembled for sm_89, 10 kernel machine-code sections
matched the corresponding original example. The reordered CSR variant
selected the same cooperative PTX instructions but produced a different
machine-code section. Both CSR builds used 48 registers and had zero spills.
The CPU interpreter checked its scalar fallback including empty rows
and lengths 127, 128 and 129.

There are no new GPU measurements for this release. The [0.3.0 GPU
results](cooperative-results.md) describe the original benchmark and
its limitations. They do not establish runtime performance or correctness
for the new source variants.

For the historical numbers, run from the [0.4.0 checkout](https://github.com/smurz/ftlc-cuda/tree/v0.4.0)
with the benchmark dependencies, FTLC and CUDA tools configured. Use a fresh directory for each build.

```bash
python3 -B -m unittest discover -v
python3 -B tools/check_toolchain.py --out artifacts/check-040 \
  --arch sm_86 sm_89 sm_90 sm_120 --cooperative --nvcc-guard
python3 -B tools/verify_build.py artifacts/check-040 --nvcc-guard
```

For a cross-version comparison, build both checkouts with the same tools,
options and environment. Compare the `sha256` values in each `build.jsonl`
by `arch`, `kernel_file` and `tool`. Check that source hashes and options
agree and that both inventories are complete. Assembly does not require
a CUDA device.
