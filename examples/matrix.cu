// Row-major square matrices. The two-dimensional launch includes partial tiles.
extern "C" __global__ void matmul(const float *a, const float *b, float *out, unsigned n) {
    const unsigned col = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= n || col >= n) return;
    float value = 0.0f;
    for (unsigned k = 0; k < n; ++k)
        value += a[row * n + k] * b[k * n + col];
    out[row * n + col] = value;
}

extern "C" __global__ void matvec(const float *a, const float *x, float *out, unsigned n) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n) return;
    float value = 0.0f;
    for (unsigned k = 0; k < n; ++k)
        value += a[row * n + k] * x[k];
    out[row] = value;
}
