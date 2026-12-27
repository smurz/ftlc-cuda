// Launch exactly 256 threads per block. Pad a partial tile with zero.
extern "C" __global__ void block_reverse(const float *x, float *y, unsigned n) {
    __shared__ float tile[256];
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    tile[threadIdx.x] = i < n ? x[i] : 0.0f;
    __syncthreads();
    if (i < n) y[i] = tile[255 - threadIdx.x];
}
