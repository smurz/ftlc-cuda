// Input is height by width, row-major. Launch a two-dimensional grid.
extern "C" __global__ void transpose(const float *src, float *dst, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < width && y < height) dst[x * height + y] = src[y * width + x];
}
