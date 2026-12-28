#pragma once
#include "ir.h"
enum {
    REVERSE_SIZE = 256,
    WARP = 32,
    DENSE_GROUP = 8,          // Share a row among a power-of-two subset of a warp.
    NARROW_LIMIT = 48,        // Use six fragments per lane before switching to the wider path.
    SCAN_THREADS = 256,       // Eight partial sums cover the supported scan tile.
    DENSE_LIMIT = 64,         // Bound the number of live fragments per lane.
    SPARSE_GROUP = 16,        // Two rows per warp overlap independent sparse gathers.
    PREFETCH = 8,             // Keep 128 elements per group iteration while halving the group size.
    SIDE = 16,                // One square CUDA tile with eight warps.
    MIN_SIDE = 6 * SIDE,      // Small grids benefit from one thread per output.
    MAX_SIDE = (1 << 16) - 1, // Squaring a larger side can overflow 32-bit addresses.
    DEPTH = 8,                // Bound simultaneous operand loads and keep the remainder short.
    ROWS = 2,                 // Reuse each right-hand coefficient across two independent rows.
    COLS = 1,                 // A full 16-column span keeps adjacent accesses coalesced.
    MV_GROUP = 8,             // Each subgroup keeps eight output rows in flight.
    MV_FRAGMENTS = 3,         // A 24-column tile reduced register use in the Ada trial.
    STREAM_DEPTH = 16,
    TAIL_DEPTH = 8,                      // Keep predicated loads within a small register window.
    INDEX_LIMIT = 2147483647,            // Reserve the upper half for the final speculative index.
    MIN_DENSE_ROWS = 4096,               // Avoid serializing several rows per group on small grids.
    PREFETCH_WIDTH = WARP + DENSE_GROUP, // One full warp of values plus a short predicated tail.
    COLUMN_DEPTH = 8,                    // Overlap independent transactions without keeping a full matrix tile live.
    TABLE_CAPACITY = 2048,
    MIN_SAMPLES = 8192,        // At small counts direct global updates avoid the merge overhead.
    SHORT_GROUP = 8,           // Amortize one table over multiple input elements per lane.
    LONG_GROUP = 128,          // Coarsen further when many CTAs can still run concurrently.
    GROUP_THRESHOLD = 1 << 18, // Samples at which to switch to the higher amortization.
    GATHER = 8,                // Interleave independent input loads before hitting the shared table.
    TILE_LIMIT = 32,           // One warp wide. The extra column breaks shared-memory bank conflicts.
};
typedef struct {
    Str index, result;
    List ops;
} MapCode;
void evaluate_map(List *out, MapCode *mapper, Str index, Str result, Str predicate);
static inline int log_group(int group) {
    int shift = 0;
    while (group > 1) {
        group >>= 1;
        shift++;
    }
    return shift;
}
static inline bool paired_inputs(Str op) {
    return among(
        op, "dot distance row_l1_distance row_linf_distance row_abs_dot row_weighted_norm2 row_sum_min row_sum_max");
}
void row_grid(List *out, int group, bool cache_offsets);
void advance(List *out);
void reduce_warp(List *out, Str op, Str reg, int group);
void scan_warp(List *out, Str reg, int size);
void inclusive_scan(List *out);
void sparse_dot(List *out, int group, int depth);
void normalize_exp(List *out, int group, MapCode *mapper);
void probabilities(List *out, int fragments, int group, MapCode *mapper);
void matmul(List *out, int depth);
void tile(List *out, int depth);
void matvec(List *out, int fragments);
void column_tile(List *out, int fragments);
void reverse_tile(List *out);
void strided_sum(List *out, int depth);
void stream_chunk(List *out, int depth, bool tail);
void transform(List *out, Str operation, Str value, Str peer);
void prefetched_row(List *out, Str operation, Str neutral, Str op);
void dense_row(List *out, Str operation);
void grouped(List *out, Str operation, Str neutral, Str op);
void column(List *out, Str operation);
void histogram(List *out);
void transpose(List *out);
List scheduled_path(Binding binding, List parts, List fallback);
