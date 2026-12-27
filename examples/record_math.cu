// The record layout matches a C array of interleaved FP32 pairs.
struct Point {
    float x;
    float y;
};

template <typename T> __device__ __forceinline__ T square(T v) {
    return v * v;
}

__device__ float dot(float a, float b, float c, float d) {
    return a * c + b * d;
}

extern "C" __global__ void lengths2(const Point *p, float *out, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = square(p[i].x) + square(p[i].y);
}

extern "C" __global__ void project(const Point *p, float *out, unsigned n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    // Fixed projection along (2, -1).
    if (i < n) out[i] = dot(p[i].x, p[i].y, 2.0f, -1.0f);
}
