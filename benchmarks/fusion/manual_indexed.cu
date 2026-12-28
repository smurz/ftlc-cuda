// Same grid-stride assignment as partial_sums, including writes by idle lanes.
extern "C" __global__ void indexed_loss(const float *x, const unsigned *read_index, const float *y, float alpha,
                                        const float *target, float *dst, unsigned n) {
    const unsigned lane = blockIdx.x * blockDim.x + threadIdx.x;
    float total = 0.0f;
    for (unsigned i = lane; i < n; i += gridDim.x * blockDim.x) {
        const float mixed = alpha * x[read_index[i]] + (1.0f - alpha) * y[i];
        const float delta = fmaxf(mixed, 0.0f) - target[i];
        total += delta * delta;
    }
    dst[lane] = total;
}

extern "C" __global__ void permuted_loss(const float *x, const unsigned *read_index, const float *y, float alpha,
                                         const float *target, const unsigned *write_index, float *dst, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float mixed = alpha * x[read_index[i]] + (1.0f - alpha) * y[i];
        const float bounded = fminf(1.0f, fmaxf(mixed, -1.0f));
        const float delta = fmaxf(bounded, 0.0f) - target[i];
        dst[write_index[i]] = delta * delta;
    }
}
