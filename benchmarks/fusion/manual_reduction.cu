// Use the same output slots and the same addition order as partial_sums.
extern "C" __global__ void partial_activation(const float *x, const float *y, float alpha, float *dst, unsigned n) {
    const unsigned first = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned stride = gridDim.x * blockDim.x;
    float total = 0.0f;
    for (unsigned i = first; i < n; i += stride) {
        const float v = alpha * x[i] + (1.0f - alpha) * y[i];
        total += fmaxf(v, 0.0f);
    }
    dst[first] = total;
}

extern "C" __global__ void partial_loss(const float *x, const float *y, float alpha, const float *target, float *dst,
                                        unsigned n) {
    const unsigned first = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned stride = gridDim.x * blockDim.x;
    float total = 0.0f;
    for (unsigned i = first; i < n; i += stride) {
        const float v = alpha * x[i] + (1.0f - alpha) * y[i];
        const float d = fmaxf(v, 0.0f) - target[i];
        total += d * d;
    }
    dst[first] = total;
}
