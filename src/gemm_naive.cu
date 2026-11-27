#include "quant_gemm.cuh"
#include <cuda_runtime.h>

namespace {

__global__ void gemm_int8_naive_kernel(const int8_t* __restrict__ A,
                                        const int8_t* __restrict__ B,
                                        float* __restrict__ C,
                                        const float* __restrict__ scales_a,
                                        const float* __restrict__ scales_b,
                                        int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;

    int32_t acc = 0;
    for (int k = 0; k < K; ++k) {
        acc += static_cast<int32_t>(A[row * K + k]) * static_cast<int32_t>(B[k * N + col]);
    }
    C[row * N + col] = static_cast<float>(acc) * scales_a[row] * scales_b[col];
}

} // namespace

void gemm_int8_naive(const int8_t* A, const int8_t* B, float* C,
                      const float* scales_a, const float* scales_b,
                      int M, int N, int K) {
    dim3 block(16, 16);
    dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);
    gemm_int8_naive_kernel<<<grid, block>>>(A, B, C, scales_a, scales_b, M, N, K);
}
