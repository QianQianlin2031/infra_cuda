// Runtime compiled with NVRTC. No CUDA toolkit headers required.
// Each chunk is 256 threads * 8 vector loads * 16 B = 32 KiB.
// Both row bases must be 16-byte aligned. A complete bank can exceed 4 GiB.
constexpr int kThreads = 256;
constexpr int kVecs = 8;
constexpr int kChunk = kVecs * kThreads;
using Index = unsigned long long;

// Use exactly the IDs given to the routed MoE. Several warps may select the
// same expert. A mask avoids sorting and a device-to-host active count.
extern "C" __global__ void mark_experts(const int* __restrict__ packed,
                                        int slots, int experts, int* mask) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < slots) {
        const unsigned id = static_cast<unsigned>(packed[i]) >> 16;
        if (id < static_cast<unsigned>(experts)) atomicExch(&mask[id], 1);
    }
}

// Ablation: same mask, grid and total bytes as stage_w13. A straightforward
// coalesced loop over 32-bit elements, leaving unrolling to the compiler.
extern "C" __global__ __launch_bounds__(kThreads) void stage_w13_scalar(
    const unsigned* __restrict__ host, unsigned* __restrict__ local,
    const int* __restrict__ mask, int first, int row_vecs) {
    const int e = blockIdx.y;
    if (!mask[first + e]) return;
    const Index row = Index(row_vecs) * 4;
    const Index start = Index(blockIdx.x) * kChunk * 4;
    const Index end = start + kChunk * 4;
    for (Index j = start + threadIdx.x; j < row && j < end; j += blockDim.x)
        local[Index(e) * row + j] = host[Index(first + e) * row + j];
}

// Coalesce on contiguous bytes, not on tokens: each (expert,chunk) is assigned
// exactly once, regardless of its frequency in the router's top-k output.
// A whole block exits for an inactive expert. Leave that HBM row untouched.
extern "C" __global__ __launch_bounds__(kThreads) void stage_w13(
    const uint4* __restrict__ host, uint4* __restrict__ local,
    const int* __restrict__ mask, int first, int row_vecs) {
    const int e = blockIdx.y;
    if (!mask[first + e]) return;
    const Index src = Index(first + e) * row_vecs;
    const Index dst = Index(e) * row_vecs;
    const int offset = blockIdx.x * kChunk + threadIdx.x;

    // Issue independent reads before stores to tolerate a long host link.
    uint4 regs[kVecs];
    #pragma unroll
    for (int v = 0; v < kVecs; ++v) {
        const int j = offset + v * kThreads;
        if (j < row_vecs) regs[v] = host[src + j];
    }
    #pragma unroll
    for (int v = 0; v < kVecs; ++v) {
        const int j = offset + v * kThreads;
        if (j < row_vecs) local[dst + j] = regs[v];
    }
}

// Traffic probe only. Model one weight scan per scheduled token tile.
// Separate per-warp checksums keep every load live without staging the output.
// This kernel performs NO GEMM and cannot substitute for layer latency.
extern "C" __global__ __launch_bounds__(kThreads) void scan_w13(
    const uint4* __restrict__ source, const int* __restrict__ tile_ids,
    unsigned* __restrict__ checksums, int row_vecs) {
    const Index row = Index(tile_ids[blockIdx.y]) * row_vecs;
    const int offset = blockIdx.x * kChunk + threadIdx.x;
    unsigned acc = 0;
    #pragma unroll
    for (int v = 0; v < kVecs; ++v) {
        const int j = offset + v * kThreads;
        if (j < row_vecs) {
            const uint4 x = source[row + j];
            acc ^= (x.x + x.y) ^ (x.z + x.w);
        }
    }
    #pragma unroll
    for (int d = 16; d; d >>= 1) acc ^= __shfl_down_sync(0xffffffff, acc, d);
    if ((threadIdx.x & 31) == 0) {
        const Index block = Index(blockIdx.y) * gridDim.x + blockIdx.x;
        checksums[block * (kThreads / 32) + threadIdx.x / 32] = acc;
    }
}
