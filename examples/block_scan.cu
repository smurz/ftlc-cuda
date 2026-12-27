// One inclusive prefix sum per block. Both barriers are reached by all 256 lanes.
extern "C" __global__ void block_scan(const float *x, float *y, unsigned n) {
    __shared__ float tile[256];
    const unsigned lane = threadIdx.x;
    const unsigned i = blockIdx.x * blockDim.x + lane;
    float sum = i < n ? x[i] : 0.0f;
    for (unsigned offset = 1; offset < blockDim.x; offset *= 2) {
        tile[lane] = sum;
        __syncthreads();
        if (lane >= offset) sum += tile[lane - offset];
        __syncthreads();
    }
    if (i < n) y[i] = sum;
}
