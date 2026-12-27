// Launch a multiple of 32 threads per block, with one output per warp.
extern "C" __global__ void warp_sum(const float *input, float *output, unsigned count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    float value = i < count ? input[i] : 0.0f;
    for (unsigned delta = 16; delta; delta >>= 1)
        value += __shfl_down_sync(0xffffffffu, value, delta);
    if ((i & 31u) == 0) output[i >> 5] = value;
}
