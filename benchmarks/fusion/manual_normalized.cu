// Recompute the transformed logit in each pass of the original row algorithm.
__device__ __forceinline__ float logit_at(const float *x, const unsigned *indices, const float *y, float alpha,
                                          unsigned i) {
    const float v = alpha * x[indices[i]] + (1.0f - alpha) * y[i];
    return fmaxf(0.0f, fminf(1.0f, fmaxf(v, -1.0f)));
}

extern "C" __global__ void indexed_softmax(const float *x, const unsigned *indices, const float *y, float alpha,
                                           float *out, unsigned rows, unsigned width) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const unsigned start = row * width;
    float high = logit_at(x, indices, y, alpha, start);
    for (unsigned k = 1; k < width; ++k)
        high = fmaxf(high, logit_at(x, indices, y, alpha, start + k));
    float total = 0.0f;
    for (unsigned k = 0; k < width; ++k)
        total += __expf(logit_at(x, indices, y, alpha, start + k) - high);
    for (unsigned k = 0; k < width; ++k)
        out[start + k] = __expf(logit_at(x, indices, y, alpha, start + k) - high) / total;
}
