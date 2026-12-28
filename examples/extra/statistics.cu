// FP32 row statistics. The caller supplies finite inputs and independent output rows.
extern "C" __global__ void row_l1_distance(const float *x, const float *y, float *out, unsigned rows, unsigned width) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    float sum = 0.0f;
    for (unsigned k = 0; k < width; ++k) {
        const unsigned i = row * width + k;
        const float d = x[i] - y[i];
        sum += fmaxf(d, -d);
    }
    out[row] = sum;
}

extern "C" __global__ void row_linf_distance(const float *x, const float *y, float *out, unsigned rows,
                                             unsigned width) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    float sum = 0.0f;
    for (unsigned k = 0; k < width; ++k) {
        const unsigned i = row * width + k;
        const float d = x[i] - y[i];
        sum = fmaxf(sum, fmaxf(d, -d));
    }
    out[row] = sum;
}

extern "C" __global__ void row_abs_dot(const float *x, const float *y, float *out, unsigned rows, unsigned width) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    float sum = 0.0f;
    for (unsigned k = 0; k < width; ++k) {
        const unsigned i = row * width + k;
        const float product = x[i] * y[i];
        sum += fmaxf(product, -product);
    }
    out[row] = sum;
}

extern "C" __global__ void row_relu_sum(const float *x, float *out, unsigned rows, unsigned width) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    float sum = 0.0f;
    for (unsigned k = 0; k < width; ++k) {
        const unsigned i = row * width + k;
        sum += fmaxf(x[i], 0.0f);
    }
    out[row] = sum;
}

extern "C" __global__ void row_relu_norm2(const float *x, float *out, unsigned rows, unsigned width) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    float sum = 0.0f;
    for (unsigned k = 0; k < width; ++k) {
        const unsigned i = row * width + k;
        const float positive = fmaxf(x[i], 0.0f);
        sum += positive * positive;
    }
    out[row] = sum;
}

extern "C" __global__ void row_moment3(const float *x, float *out, unsigned rows, unsigned width) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    float sum = 0.0f;
    for (unsigned k = 0; k < width; ++k) {
        const unsigned i = row * width + k;
        sum += x[i] * x[i] * x[i];
    }
    out[row] = sum;
}

extern "C" __global__ void row_moment4(const float *x, float *out, unsigned rows, unsigned width) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    float sum = 0.0f;
    for (unsigned k = 0; k < width; ++k) {
        const unsigned i = row * width + k;
        const float square = x[i] * x[i];
        sum += square * square;
    }
    out[row] = sum;
}

extern "C" __global__ void row_weighted_norm2(const float *x, const float *y, float *out, unsigned rows,
                                              unsigned width) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    float sum = 0.0f;
    for (unsigned k = 0; k < width; ++k) {
        const unsigned i = row * width + k;
        sum += x[i] * x[i] * y[i];
    }
    out[row] = sum;
}

extern "C" __global__ void row_sum_min(const float *x, const float *y, float *out, unsigned rows, unsigned width) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    float sum = 0.0f;
    for (unsigned k = 0; k < width; ++k) {
        const unsigned i = row * width + k;
        sum += fminf(x[i], y[i]);
    }
    out[row] = sum;
}

extern "C" __global__ void row_sum_max(const float *x, const float *y, float *out, unsigned rows, unsigned width) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    float sum = 0.0f;
    for (unsigned k = 0; k < width; ++k) {
        const unsigned i = row * width + k;
        sum += fmaxf(x[i], y[i]);
    }
    out[row] = sum;
}
