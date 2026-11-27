#include "quant_gemm.cuh"
#include <cuda_runtime.h>

namespace {

// Must all be multiples of 4 (DP4A packs 4 int8 values per instruction) and
// BLOCK_K == BLOCK_N so a (BLOCK_M, BLOCK_N)-shaped block can cooperatively
// load both tiles with one element per thread.
constexpr int BLOCK_M = 32;
constexpr int BLOCK_N = 32;
constexpr int BLOCK_K = 32;

__global__ void gemm_int8_tiled_kernel(const int8_t* __restrict__ A,
                                        const int8_t* __restrict__ B,
                                        float* __restrict__ C,
                                        const float* __restrict__ scales_a,
                                        const float* __restrict__ scales_b,
                                        int M, int N, int K) {
    // As[m][k] = A tile, row-major -> contiguous along k for fixed m.
    // BsT[n][k] = B tile stored TRANSPOSED relative to global B, so it is
    // also contiguous along k for fixed n. This lets both operands be
    // packed into a single 32-bit word with a plain reinterpret_cast for
    // __dp4a, and keeps the global load of B coalesced (consecutive threads
    // load consecutive columns of the same row of B).
    __shared__ __align__(4) int8_t As[BLOCK_M][BLOCK_K];
    __shared__ __align__(4) int8_t BsT[BLOCK_N][BLOCK_K];

    int tx = threadIdx.x; // column within the tile (0..BLOCK_N-1)
    int ty = threadIdx.y; // row within the tile    (0..BLOCK_M-1)
    int row0 = blockIdx.y * BLOCK_M;
    int col0 = blockIdx.x * BLOCK_N;
    int row = row0 + ty;
    int col = col0 + tx;

    int32_t acc = 0;
    int num_tiles = (K + BLOCK_K - 1) / BLOCK_K;

    for (int t = 0; t < num_tiles; ++t) {
        int k0 = t * BLOCK_K;

        As[ty][tx] = (row < M && (k0 + tx) < K) ? A[row * K + k0 + tx] : int8_t(0);
        BsT[tx][ty] = ((k0 + ty) < K && col < N) ? B[(k0 + ty) * N + col] : int8_t(0);
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < BLOCK_K; kk += 4) {
            int32_t a_packed = *reinterpret_cast<const int32_t*>(&As[ty][kk]);
            int32_t b_packed = *reinterpret_cast<const int32_t*>(&BsT[tx][kk]);
            acc = __dp4a(a_packed, b_packed, acc);
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = static_cast<float>(acc) * scales_a[row] * scales_b[col];
    }
}

} // namespace

void gemm_int8_tiled(const int8_t* A, const int8_t* B, float* C,
                      const float* scales_a, const float* scales_b,
                      int M, int N, int K) {
    dim3 block(BLOCK_N, BLOCK_M);
    dim3 grid((N + BLOCK_N - 1) / BLOCK_N, (M + BLOCK_M - 1) / BLOCK_M);
    gemm_int8_tiled_kernel<<<grid, block>>>(A, B, C, scales_a, scales_b, M, N, K);
}
