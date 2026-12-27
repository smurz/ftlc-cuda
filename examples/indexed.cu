// Index buffers are supplied by the caller. Scatter requires a permutation.
extern "C" __global__ void gather(const float *x, const unsigned *index, float *out, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = x[index[i]];
}

extern "C" __global__ void scatter(const float *x, const unsigned *index, float *out, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[index[i]] = x[i];
}

extern "C" __global__ void hamming(const unsigned *x, const unsigned *y, unsigned *distance, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) distance[i] = __popc(x[i] ^ y[i]);
}
