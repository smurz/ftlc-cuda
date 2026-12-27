// Single-launch baselines for the elementwise.cu pipelines.
extern "C" __global__ void mix_relu(const float *x, const float *y, float alpha, float *out, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = alpha * x[i] + (1.0f - alpha) * y[i];
        out[i] = fmaxf(v, 0.0f);
    }
}

extern "C" __global__ void mix_loss(const float *x, const float *y, float alpha, const float *target, float *out,
                                    unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = alpha * x[i] + (1.0f - alpha) * y[i];
        const float delta = fmaxf(v, 0.0f) - target[i];
        out[i] = delta * delta;
    }
}

extern "C" __global__ void bounded_loss(const float *x, const float *y, float alpha, const float *target, float *out,
                                        unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = alpha * x[i] + (1.0f - alpha) * y[i];
        const float bounded = fminf(1.0f, fmaxf(v, -1.0f));
        const float delta = fmaxf(bounded, 0.0f) - target[i];
        out[i] = delta * delta;
    }
}
