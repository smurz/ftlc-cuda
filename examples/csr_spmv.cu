// Each row owns one output, including empty rows. Column indices are zero-based.
extern "C" __global__ void csr_spmv(const unsigned *offsets, const unsigned *columns, const float *values,
                                    const float *x, float *y, unsigned rows) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const unsigned end = offsets[row + 1];
    float sum = 0.0f;
    for (unsigned k = offsets[row]; k < end; ++k)
        sum += values[k] * x[columns[k]];
    y[row] = sum;
}
