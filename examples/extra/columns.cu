// Independent reductions down the columns of a contiguous row-major matrix.
extern "C" __global__ void column_norm2(const float *x, float *y, unsigned columns, unsigned rows) {
    const unsigned column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= columns) return;
    float sum = 0.0f;
    for (unsigned k = 0; k < rows; ++k) {
        const float v = x[k * columns + column];
        sum += v * v;
    }
    y[column] = sum;
}

extern "C" __global__ void column_dot(const float *x, const float *y, float *out, unsigned columns, unsigned rows) {
    const unsigned column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= columns) return;
    float sum = 0.0f;
    for (unsigned k = 0; k < rows; ++k) {
        const unsigned i = k * columns + column;
        sum += x[i] * y[i];
    }
    out[column] = sum;
}

extern "C" __global__ void column_distance2(const float *x, const float *y, float *out, unsigned columns,
                                            unsigned rows) {
    const unsigned column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= columns) return;
    float sum = 0.0f;
    for (unsigned k = 0; k < rows; ++k) {
        const unsigned i = k * columns + column;
        const float delta = x[i] - y[i];
        sum += delta * delta;
    }
    out[column] = sum;
}

extern "C" __global__ void column_l1(const float *x, float *out, unsigned columns, unsigned rows) {
    const unsigned column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= columns) return;
    float sum = 0.0f;
    for (unsigned k = 0; k < rows; ++k) {
        const unsigned i = k * columns + column;
        sum += fmaxf(x[i], -x[i]);
    }
    out[column] = sum;
}

extern "C" __global__ void column_max_abs(const float *x, float *out, unsigned columns, unsigned rows) {
    const unsigned column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= columns) return;
    float sum = 0.0f;
    for (unsigned k = 0; k < rows; ++k) {
        const unsigned i = k * columns + column;
        sum = fmaxf(sum, fmaxf(x[i], -x[i]));
    }
    out[column] = sum;
}

extern "C" __global__ void column_l1_distance(const float *x, const float *y, float *out, unsigned columns,
                                              unsigned rows) {
    const unsigned column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= columns) return;
    float sum = 0.0f;
    for (unsigned k = 0; k < rows; ++k) {
        const unsigned i = k * columns + column;
        const float d = x[i] - y[i];
        sum += fmaxf(d, -d);
    }
    out[column] = sum;
}

extern "C" __global__ void column_linf_distance(const float *x, const float *y, float *out, unsigned columns,
                                                unsigned rows) {
    const unsigned column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= columns) return;
    float sum = 0.0f;
    for (unsigned k = 0; k < rows; ++k) {
        const unsigned i = k * columns + column;
        const float d = x[i] - y[i];
        sum = fmaxf(sum, fmaxf(d, -d));
    }
    out[column] = sum;
}

extern "C" __global__ void column_abs_dot(const float *x, const float *y, float *out, unsigned columns, unsigned rows) {
    const unsigned column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= columns) return;
    float sum = 0.0f;
    for (unsigned k = 0; k < rows; ++k) {
        const unsigned i = k * columns + column;
        const float product = x[i] * y[i];
        sum += fmaxf(product, -product);
    }
    out[column] = sum;
}

extern "C" __global__ void column_relu_sum(const float *x, float *out, unsigned columns, unsigned rows) {
    const unsigned column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= columns) return;
    float sum = 0.0f;
    for (unsigned k = 0; k < rows; ++k) {
        const unsigned i = k * columns + column;
        sum += fmaxf(x[i], 0.0f);
    }
    out[column] = sum;
}

extern "C" __global__ void column_relu_norm2(const float *x, float *out, unsigned columns, unsigned rows) {
    const unsigned column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= columns) return;
    float sum = 0.0f;
    for (unsigned k = 0; k < rows; ++k) {
        const unsigned i = k * columns + column;
        const float positive = fmaxf(x[i], 0.0f);
        sum += positive * positive;
    }
    out[column] = sum;
}

extern "C" __global__ void column_moment3(const float *x, float *out, unsigned columns, unsigned rows) {
    const unsigned column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= columns) return;
    float sum = 0.0f;
    for (unsigned k = 0; k < rows; ++k) {
        const unsigned i = k * columns + column;
        sum += x[i] * x[i] * x[i];
    }
    out[column] = sum;
}

extern "C" __global__ void column_moment4(const float *x, float *out, unsigned columns, unsigned rows) {
    const unsigned column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= columns) return;
    float sum = 0.0f;
    for (unsigned k = 0; k < rows; ++k) {
        const unsigned i = k * columns + column;
        const float square = x[i] * x[i];
        sum += square * square;
    }
    out[column] = sum;
}

extern "C" __global__ void column_weighted_norm2(const float *x, const float *y, float *out, unsigned columns,
                                                 unsigned rows) {
    const unsigned column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= columns) return;
    float sum = 0.0f;
    for (unsigned k = 0; k < rows; ++k) {
        const unsigned i = k * columns + column;
        sum += x[i] * x[i] * y[i];
    }
    out[column] = sum;
}

extern "C" __global__ void column_sum_min(const float *x, const float *y, float *out, unsigned columns, unsigned rows) {
    const unsigned column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= columns) return;
    float sum = 0.0f;
    for (unsigned k = 0; k < rows; ++k) {
        const unsigned i = k * columns + column;
        sum += fminf(x[i], y[i]);
    }
    out[column] = sum;
}

extern "C" __global__ void column_sum_max(const float *x, const float *y, float *out, unsigned columns, unsigned rows) {
    const unsigned column = blockIdx.x * blockDim.x + threadIdx.x;
    if (column >= columns) return;
    float sum = 0.0f;
    for (unsigned k = 0; k < rows; ++k) {
        const unsigned i = k * columns + column;
        sum += fmaxf(x[i], y[i]);
    }
    out[column] = sum;
}
