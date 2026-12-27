# Local CUDA results for 0.2.0

Measured at commit `8458c39` on 2026-12-27. These results concern a
specific collection of device kernels. Application throughput, model
quality and performance on other GPUs remain unmeasured.

## Configuration

* FTLC 0.4.26, NVCC and ptxas 13.4.92, Linux x86-64 in WSL for compilation.
  CUDA headers included CCCL 13.3.4.3.1 from the toolkit distribution.
* NVIDIA GeForce RTX 4080 Laptop GPU, sm_89, Windows CUDA driver API
  version 13030, Python 3.13.2 and NumPy 2.5.4 for execution.
* The [protocol](benchmarks.md) fixes inputs, ABI, geometry and event
  timing within each comparison. The harness used 64 graph nodes per replay.
  Ratios are paired reference time divided by FTLC time. The aggregate
  weights each entry and size equally, folding the four affine cases
  into one entry. Ratios above one favor FTLC.

## Execution

| Reference | Seed | Pairs per case | Edge | Small | Large | Overall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NVCC default | 20261228 | 12 | 1.015 | 1.026 | 1.028 | 1.023 |
| NVCC default | 20261229 | 18 | 1.014 | 1.028 | 1.028 | 1.023 |
| NVCC with --fmad=false | 20261228 | 12 | 1.020 | 1.029 | 1.030 | 1.026 |

The two stock comparisons each had 10 of 99 cases above 1.05 and three
below 0.95. Only 53 and 48 of the 99 individual median ratios exceeded
one. Most cases were close. The target of a 1.15 aggregate remains open.
The seeds change input values while retaining shapes and row lengths.
No confidence bound for an arbitrary workload is implied.

| Case | NVCC us | FTLC us | Ratio, first seed | Ratio, second seed |
| --- | ---: | ---: | ---: | ---: |
| large row_norm2 | 28.400 | 14.479 | 1.967 | 1.969 |
| small matvec | 4.176 | 2.616 | 1.592 | 1.604 |
| small matmul | 5.136 | 3.400 | 1.514 | 1.580 |
| large csr_spmv | 265.543 | 231.176 | 1.134 | 1.126 |
| small csr_spmv | 35.944 | 38.511 | 0.933 | 0.928 |
| edge csr_spmv | 15.248 | 20.112 | 0.758 | 0.758 |
| small transpose | 2.704 | 3.048 | 0.886 | 0.896 |
| large softmax | 288.278 | 285.269 | 1.011 | 1.012 |

Times are first-seed per-arm medians. The median of paired ratios can
differ from the ratio of medians. The CSR example includes mixed row
lengths and uses one thread per row. Its results cannot diagnose a
128-link threshold in another kernel.

Guarded specialization of the affine pointer and flag produced ratios of 0.987
and 0.987 relative to plain FTLC across 12 size/input combinations.
The separate guarded NVCC PTX path produced 0.988 versus plain NVCC on
the first seed. Both transformations remain opt-in.

## Verification

All 99 cases in each main comparison and all 12 cases in the NVCC PTX
comparison passed the numeric and guard checks. Earlier interrupted
series were excluded in full. Host and WSL monitors checked for other
clients and pending jobs. Polling cannot exclude every short interference.
There were 31 passing CPU tests. Offline verification covered 212 CUBINs
on sm_86, sm_89, sm_90 and sm_120 including both guarded variants.
Assembler reports showed up to 40 registers per thread and no spills.
Only sm_89 was executed. All 17 FTLC modules rebuilt from the wheel
matched the measured sm_89 binaries.

## Compile time

The complete 17-file source-to-CUBIN pass took a median 2.346 seconds
with FTLC and 5.167 seconds with stock NVCC. The median paired pass
speedup was 2.200. All 102 individual file pairs favored FTLC.
Per-file median speedups ranged from 1.299 for matrix.cu to 3.728 for
conversions.cu. The matrix, rows and softmax modules fell short of 2x.
The tool used one warm-up and six measured passes with compiler order
alternating. These are warm CLI measurements, excluding setup and WSL
startup. They do not measure a full host application build.

## Reproduction

Run the commands in the [benchmark protocol](benchmarks.md) from the
repository root. To assemble the complete matrix, omit the architecture
filter on both the build and verification commands and supply
`--nvcc-guard` to both. Add these options to the GPU timing command,
using a fresh output file for each row.

```text
--reference stock --pairs 12 --batch 64 --seed 20261228
--reference stock --pairs 18 --batch 64 --seed 20261229
--reference nvcc --pairs 12 --batch 64 --seed 20261228
--reference stock --pairs 12 --batch 64 --seed 20261228 --nvcc-guard --cases affine_b0c0 affine_b0c1 affine_b1c0 affine_b1c1
```

The benchmark driver and inputs are versioned. Raw logs, CUBINs, external
toolchains and machine-specific queue monitors remain local.
