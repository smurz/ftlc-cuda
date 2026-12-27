// All combinations of bias and clamp are valid. The caller can specialize for either or both.
extern "C" __global__ void affine(const float *x, float *y, const float *bias, float scale, unsigned clamp,
                                  unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float result = scale * x[i];
    if (bias) result += bias[i];
    if (clamp) result = fmaxf(result, 0.0f);
    y[i] = result;
}
