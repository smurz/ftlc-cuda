// Stable row softmax with CUDA fast exponentials and a positive row width.
extern "C" __global__ void softmax(const float *x, float *out, unsigned rows, unsigned width) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const unsigned start = row * width;
    float maximum = x[start];
    for (unsigned i = 1; i < width; ++i)
        maximum = fmaxf(maximum, x[start + i]);
    float sum = 0.0f;
    for (unsigned i = 0; i < width; ++i)
        sum += __expf(x[start + i] - maximum);
    for (unsigned i = 0; i < width; ++i)
        out[start + i] = __expf(x[start + i] - maximum) / sum;
}
