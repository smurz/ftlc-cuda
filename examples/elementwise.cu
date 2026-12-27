// Common forward and backward operations over dense FP32 tensors.
extern "C" __global__ void relu(const float *x, float *y, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = fmaxf(x[i], 0.0f);
}

extern "C" __global__ void relu_backward(const float *x, const float *dy, float *dx, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dx[i] = x[i] > 0.0f ? dy[i] : 0.0f;
}

extern "C" __global__ void clamp_unit(const float *x, float *y, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = fminf(1.0f, fmaxf(x[i], -1.0f));
}

extern "C" __global__ void squared_error(const float *x, const float *target, float *loss, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float delta = x[i] - target[i];
        loss[i] = delta * delta;
    }
}

extern "C" __global__ void mix(const float *x, const float *y, float *out, float alpha, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = alpha * x[i] + (1.0f - alpha) * y[i];
}
