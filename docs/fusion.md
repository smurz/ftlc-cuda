# Fusing FP32 maps

Use `--fuse` when several kernels run consecutively over the same elements
and no other code needs the temporary arrays. An explicit request adds an
entry to the module. The original entries remain callable. Launch the new
entry once in place of the chain. The compiler cannot infer which kernels
the host launches or which buffers it keeps.

```bash
ftlc-cuda examples/elementwise.cu -arch=sm_89 -O3 --cooperative \
  --fuse mix_relu=mix,relu \
  --fuse mix_loss=mix,relu,squared_error \
  --fuse bounded_loss=mix,clamp_unit,relu,squared_error \
  --keep artifacts/fused-inspect -o artifacts/fused.cubin
```

For example, the generated `mix_loss` entry has this CUDA-equivalent ABI.

```cpp
extern "C" __global__ void mix_loss(const float *x, const float *y, float alpha,
                                    const float *target, float *dst, unsigned n);
```

A launch computes `v = alpha*x[i] + (1-alpha)*y[i]`, applies ReLU, then
writes the squared difference from `target[i]`. Register forwarding
eliminates both temporary arrays. The emitted PTX for this example has
three global loads and a single global store.

## Contract

* Provide two or more existing entry names from the same translation
  unit, in launch order. The new name must be unique. The result of
  each stage feeds the **first parameter** of the next one.
* In a map-only pipeline each stage has a trailing unsigned count and uses the same 1D grid,
  block and count. The compiler checks the typed FTLC guard and verifies
  that every memory operation uses the calling thread's global index.
  A launch that covers only a prefix writes only that prefix.
* Form the ABI by taking arguments in stage order and declaration order.
  Omit each output and count, plus the first input on all stages after
  the first. Append the final output pointer and one unsigned count.
  Repeated external inputs still occupy separate slots.
* Use immutable, valid FP32 input arrays, optional FP32 scalars and a
  disjoint write-only output. Use finite values and valid 32-bit indices.
  Temporary results must be private to the chain, with no other readers,
  writes, synchronization or callbacks between stages.
* The first version accepts straight-line arithmetic and supported
  min, max and exponential calls inside the guard. It rejects stencils,
  arbitrary indirect loads, in-place updates, additional stores, nested branches and
  cross-thread operations. An unrecognized IR shape fails compilation
  and preserves the previous output. The caller may continue to launch
  the original entries without `--fuse`.
* `--fuse` works with the single-file driver and `--worker`. Guards,
  NVCC fallback, PTX input and multi-file batches are incompatible.
  Fusion works without `--cooperative`. With that option, the Ada
  schedule gives earlier input streams and the output lower L2
  retention priority, favoring the last two input streams. It is a
  heuristic for repeated calls and does not guarantee cache residency.

## Fuse a grid-stride sum

In the 0.7 development tree, the last stage can be a grid-stride FP32
sum. Combine sources into one translation unit and use the checkout.

```bash
mkdir -p artifacts
cat examples/elementwise.cu examples/grid_stride.cu > artifacts/chain.cu
ftlc-cuda artifacts/chain.cu --cooperative -arch=sm_89 \
  --fuse partial_loss=mix,relu,squared_error,partial_sums -o artifacts/chain.cubin
```

Launch `partial_loss(x, y, alpha, target, dst, n)` on the original
**reduction grid**. Allocate one float in `dst` for each launched thread.
The thread at index `i` writes the sum of mapped values at indices
`i, i + stride, ...`, with `stride = blockDim.x * gridDim.x`.
It writes zero when `i >= n`. A second reduction is still needed for a
single total. Use a nonzero 1D grid and keep index increments in the
unsigned 32-bit range. The separate producer launches must cover all
`n` elements. They can use a different grid from the reduction.

The compiler matches the terminal loop, input, output and lane mapping
in typed IR. The reduction must take the previous array, output and
count in that order. The fused loop preserves the lane's accumulation
order. Cooperative Ada builds also permit FP32 contraction and use L2
eviction hints. Validate on your inputs if rounding matters.

## Evaluation

The following measurements are specific to three FP32 pipelines on one
RTX 4080 Laptop GPU (`sm_89`, CUDA Toolkit 13.4.2). The original 99 cases
still measure single kernels. These nine multi-kernel cases are a separate
experiment. Each entry in the table is the geometric mean of nine median
paired ratios. Larger ratios favor the automatically fused FTLC entry.

| Comparison with automatic FTLC fusion | 802043, 24 pairs | 193357, 32 pairs |
| --- | ---: | ---: |
| Separate NVCC launches / fused FTLC | 2.9084× | 2.9109× |
| Separate FTLC launches / fused FTLC | 2.9300× | 2.9304× |
| Hand-fused NVCC / fused FTLC | 1.2404× | 1.2392× |

The separate NVCC to separate FTLC ratios were 0.9938× and 0.9930×.
Both runs exceeded the preregistered 1.30× target against separate
NVCC launches on this suite. That result includes the effect of doing
less global memory traffic and launching fewer kernels. The hand-fused
comparison controls for both. Most of that advantage came from the
three largest cases. The median of the nine hand-fused ratios was
1.000× in each run.

### Paired timings

Times are microseconds per complete chain for seed 802043, excluding
transfers and graph construction. Each time is a median. Ratios are
medians of individual pairs, so they can differ from ratios of medians.
The last column gives the comparison with hand fusion on both seeds.

| Elements | Chain | Separate NVCC | Separate FTLC | Manual NVCC | Fused FTLC | Manual / fused |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1,025 | mix_relu | 2.928 | 2.920 | 1.584 | 1.567 | 1.000× / 1.000× |
| 1,025 | mix_loss | 4.328 | 4.335 | 1.584 | 1.584 | 1.000× / 0.992× |
| 1,025 | bounded_loss | 5.728 | 5.728 | 1.600 | 1.591 | 1.000× / 1.000× |
| 65,537 | mix_relu | 3.568 | 3.568 | 1.984 | 2.000 | 0.992× / 0.992× |
| 65,537 | mix_loss | 5.392 | 5.392 | 2.157 | 2.160 | 1.000× / 0.996× |
| 65,537 | bounded_loss | 5.648 | 5.648 | 1.744 | 1.744 | 1.000× / 1.003× |
| 4,194,317 | mix_relu | 139.120 | 149.664 | 51.064 | 30.720 | 1.686× / 1.693× |
| 4,194,317 | mix_loss | 258.039 | 252.999 | 162.270 | 79.606 | 2.043× / 2.041× |
| 4,194,317 | bounded_loss | 299.624 | 300.608 | 162.168 | 79.752 | 2.034× / 2.027× |

The baseline is stock NVCC with default contraction and no custom cache
policy. The manual implementations are in
[`manual.cu`](../benchmarks/fusion/manual.cu). All four arms use the
same inputs, buffers, block size of 256 and incomplete final blocks.
Each timed sample replays a graph with 64 repetitions of the entire
chain. The four orders rotate and each is paired with its reverse.
The benchmark validates direct launches, warm-up and the last sample
against independent exact CPU results. Separate kernels must also write
the right intermediate values. Fused kernels must leave those buffers
unchanged. Checks include inputs and 256 guard bytes on either side of
every allocation. A contested pilot was discarded in full.

Repeated input reuse matters. In development the large `mix_loss`
case measured 162.31 µs with only an output eviction hint, 79.57 µs
with a hint on one of the three inputs as well, and 103.53 µs with
hints on two inputs. The selected policy is enabled only on fused Ada
entries in cooperative mode. The comparison does not establish a speedup
for streaming fresh arrays, a cold cache, other hardware, or NVCC
with hand-tuned PTX cache hints.

### Compilation and checks

A separate six-pair CLI comparison on Linux under WSL built one
eight-entry module with each compiler. Both modules contain the five
original kernels plus three combined entries. NVCC received equivalent
handwritten kernels. FTLC generated the extras from the original source
and three directives. Median wall times were 455.55 ms for NVCC and
156.05 ms for FTLC, with a median paired speedup of 2.947×. Compiler
order alternated after a warm-up. Source preparation and result hashing
were outside the clocks. This measurement covers this one module only.

The CPU suite passed 70 tests. Without fusion, all 18 prior FTLC images
for `sm_89` reproduced byte for byte. Both variants assembled offline
for `sm_86`, `sm_89`, `sm_90` and `sm_120`. Only `sm_89` ran on hardware.

## Reproduce

Set up FTLC and the toolkit as in the [README](../README.md). The build
command runs on Linux or WSL without a GPU. The subsequent commands
require NumPy 2 or later and a reserved idle GPU. Monitor contention
externally and discard contaminated sessions. Use a new build directory
and new log paths. Stop if the correctness check fails.

```bash
python3 -B -m benchmarks.fusion.build --out artifacts/fusion01 --arch sm_89 --time
python -B -m benchmarks.run --gpu --suite fusion --reference stock --build artifacts/fusion01 --batch 64 --pairs 8 --check-only --output artifacts/check-fusion01.jsonl
python -B -m benchmarks.fusion.report --build artifacts/fusion01 artifacts/check-fusion01.jsonl
python -B -m benchmarks.run --gpu --suite fusion --reference stock --build artifacts/fusion01 --batch 64 --pairs 24 --seed 802043 --output artifacts/a-fusion01.jsonl
python -B -m benchmarks.run --gpu --suite fusion --reference stock --build artifacts/fusion01 --batch 64 --pairs 32 --seed 193357 --output artifacts/b-fusion01.jsonl
python -B -m benchmarks.fusion.report --build artifacts/fusion01 --confirm artifacts/a-fusion01.jsonl artifacts/b-fusion01.jsonl
```
## Indexed chains and row normalization in 0.8

```bash
cat examples/elementwise.cu examples/indexed.cu examples/grid_stride.cu examples/softmax.cu > artifacts/chain.cu
ftlc-cuda artifacts/chain.cu --cooperative -arch=sm_89 \
  --fuse indexed_loss=gather,mix,relu,squared_error,partial_sums \
  --fuse permuted_loss=gather,mix,clamp_unit,relu,squared_error,scatter \
  --fuse indexed_softmax=gather,mix,clamp_unit,relu,softmax -o artifacts/chain.cubin
```

The compiler matches each terminal or indirect access by typed operations and
argument roles. The first stage may read `x[read_index[i]]`. Only the last
stage may write `dst[write_index[i]]`. Both index arrays use unsigned 32-bit
elements. The caller guarantees that reads are in range, scatter indices form
a permutation, and all address arithmetic fits. Launch all logical elements
when replacing a full scatter. A prefix launch only writes its indexed subset.

| Entry | Arguments in order | Launch |
| --- | --- | --- |
| `indexed_loss` | x, read_index, y, alpha, target, dst, n | Same grid as partial_sums |
| `permuted_loss` | x, read_index, y, alpha, target, write_index, dst, n | One thread per element |
| `indexed_softmax` | x, read_index, y, alpha, dst, rows, width | Same 1D grid as softmax |

Softmax requires positive width. Set the preceding element count to
`rows * width`. Supply disjoint buffers and finite logits. With cooperative
scheduling and full warps, the fused entry retains mapped logits in registers
for widths up to 64. Masked lanes skip every load in the prefix. Wider rows
and irregular block sizes use three serial traversals of the prefix per row.
This can increase the cost of an expensive input transformation.
The [0.8 evaluation](optimization-08.md) reports separate comparisons with
unfused launches and with one manually combined NVCC kernel.
