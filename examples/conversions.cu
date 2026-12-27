#include <cuda_bf16.h>
#include <cuda_fp16.h>

extern "C" __global__ void pack_half(const float *x, __half *out, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half_rn(x[i]);
}

extern "C" __global__ void unpack_half(const __half *x, float *out, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __half2float(x[i]);
}

extern "C" __global__ void pack_bfloat(const float *x, __nv_bfloat16 *out, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2bfloat16_rn(x[i]);
}

extern "C" __global__ void unpack_bfloat(const __nv_bfloat16 *x, float *out, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __bfloat162float(x[i]);
}
