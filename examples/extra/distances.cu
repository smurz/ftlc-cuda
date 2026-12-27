// Row-major tensors with disjoint output and finite inputs.
extern "C" __global__ void row_dot(const float *x, const float *y, float *out, unsigned rows, unsigned width) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    float sum = 0.0f;
    for (unsigned k = 0; k < width; ++k) {
        const unsigned i = row * width + k;
        sum += x[i] * y[i];
    }
    out[row] = sum;
}

extern "C" __global__ void row_distance2(const float *x, const float *y, float *out, unsigned rows, unsigned width) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    float sum = 0.0f;
    for (unsigned k = 0; k < width; ++k) {
        const unsigned i = row * width + k;
        const float delta = x[i] - y[i];
        sum += delta * delta;
    }
    out[row] = sum;
}

extern "C" __global__ void row_l1(const float *x, float *out, unsigned rows, unsigned width) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    float sum = 0.0f;
    for (unsigned k = 0; k < width; ++k) {
        const unsigned i = row * width + k;
        sum += fmaxf(x[i], -x[i]);
    }
    out[row] = sum;
}

extern "C" __global__ void row_max_abs(const float *x, float *out, unsigned rows, unsigned width) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    float sum = 0.0f;
    for (unsigned k = 0; k < width; ++k) {
        const unsigned i = row * width + k;
        sum = fmaxf(sum, fmaxf(x[i], -x[i]));
    }
    out[row] = sum;
}
