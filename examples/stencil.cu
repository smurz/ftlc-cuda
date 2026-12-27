// Three-point discrete Laplacian with a zero extension outside the input.
extern "C" __global__ void laplacian(const float *x, float *out, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float left = i ? x[i - 1] : 0.0f;
    const float right = i + 1 < n ? x[i + 1] : 0.0f;
    out[i] = left + right - 2.0f * x[i];
}
