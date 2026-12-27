// One thread per row of a dense row-major tensor.
extern "C" __global__ void row_norm2(const float *x, float *y, unsigned rows, unsigned width) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    float sum = 0.0f;
    for (unsigned k = 0; k < width; ++k) {
        const float v = x[row * width + k];
        sum += v * v;
    }
    y[row] = sum;
}

extern "C" __global__ void row_max(const float *x, float *y, unsigned rows, unsigned width) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    float maximum = x[row * width];
    for (unsigned k = 1; k < width; ++k)
        maximum = fmaxf(maximum, x[row * width + k]);
    y[row] = maximum;
}
