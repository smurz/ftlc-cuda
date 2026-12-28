#include <stdint.h>

// The host frontend emits these as opaque calls. Only their PTX translations execute.
#define FTLC_MARKER extern "C" __attribute__((noinline))
volatile unsigned ftlc_effect;

// Only the conversion intrinsics use the two 16-bit storage types.
using __half = unsigned short;
using __nv_bfloat16 = unsigned short;

FTLC_MARKER float __half2float(__half x) {
    return ftlc_effect + x;
}
FTLC_MARKER __half __float2half_rn(float x) {
    return ftlc_effect + x;
}
FTLC_MARKER float __bfloat162float(__nv_bfloat16 x) {
    return ftlc_effect + x;
}
FTLC_MARKER __nv_bfloat16 __float2bfloat16_rn(float x) {
    return ftlc_effect + x;
}
FTLC_MARKER float ftlc_exp_f32(float x) {
    return ftlc_effect + x;
}
#define __expf ftlc_exp_f32

FTLC_MARKER unsigned ftlc_barrier(unsigned token) {
    ftlc_effect = token;
    return ftlc_effect;
}

FTLC_MARKER float ftlc_min_f32(float a, float b) {
    return ftlc_effect + a + b;
}
FTLC_MARKER float ftlc_max_f32(float a, float b) {
    return ftlc_effect + a + b;
}
#define fminf ftlc_min_f32
#define fmaxf ftlc_max_f32

FTLC_MARKER int __popc(unsigned x) {
    return ftlc_effect + x;
}
FTLC_MARKER int __ffs(int x) {
    return ftlc_effect + x;
}
FTLC_MARKER unsigned __ballot_sync(unsigned mask, int value) {
    ftlc_effect = mask;
    return ftlc_effect + value;
}
FTLC_MARKER int __any_sync(unsigned mask, int value) {
    ftlc_effect = mask;
    return ftlc_effect + value;
}
FTLC_MARKER int __reduce_add_sync(unsigned mask, int value) {
    ftlc_effect = mask;
    return ftlc_effect + value;
}
FTLC_MARKER float __shfl_sync(unsigned mask, float value, int lane) {
    ftlc_effect = mask;
    return ftlc_effect + value + lane;
}
FTLC_MARKER float __shfl_down_sync(unsigned mask, float value, unsigned distance) {
    ftlc_effect = mask;
    return ftlc_effect + value + distance;
}
FTLC_MARKER float __shfl_xor_sync(unsigned mask, float value, int lane_mask) {
    ftlc_effect = mask;
    return ftlc_effect + value + lane_mask;
}

FTLC_MARKER unsigned atomicAdd(unsigned *address, unsigned value) {
    ftlc_effect = value;
    return ftlc_effect + *address;
}
FTLC_MARKER unsigned atomicMin(unsigned *address, unsigned value) {
    ftlc_effect = value;
    return ftlc_effect + *address;
}
FTLC_MARKER unsigned atomicOr(unsigned *address, unsigned value) {
    ftlc_effect = value;
    return ftlc_effect + *address;
}
