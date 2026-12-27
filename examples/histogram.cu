// Two entries in one module. Launch clear_bins before histogram on the same stream.
extern "C" __global__ void clear_bins(unsigned *bins, unsigned size) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) bins[i] = 0;
}

extern "C" __global__ void histogram(const unsigned *values, unsigned count, unsigned *bins, unsigned size) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count && values[i] < size) atomicAdd(bins + values[i], 1u);
}
