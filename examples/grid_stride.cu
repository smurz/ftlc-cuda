#include <stdint.h>

// Produce one partial sum per launched thread, including zero for idle threads.
extern "C" __global__ void partial_sums(const float *input, float *output, uint32_t count) {
    const uint32_t first = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    float total = 0.0f;
    for (uint32_t i = first; i < count; i += stride)
        total += input[i];
    output[first] = total;
}
