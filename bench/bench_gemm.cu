#include "quant_gemm.cuh"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <vector>
#include <random>
#include <cstdio>
#include <functional>

namespace {

void check(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) { fprintf(stderr, "%s: %s\n", msg, cudaGetErrorString(err)); exit(1); }
}
void checkCublas(cublasStatus_t s, const char* msg) {
    if (s != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "%s: cublas error %d\n", msg, (int)s); exit(1); }
}

float time_kernel(const std::function<void()>& fn, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) fn();
    cudaDeviceSynchronize();
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    for (int i = 0; i < iters; ++i) fn();
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    float ms = 0;
    cudaEventElapsedTime(&ms, start, stop);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return ms / iters;
}

double tops(int M, int N, int K, float ms) {
    double flops = 2.0 * M * N * K;
    return flops / (ms / 1000.0) / 1e12;
}

} // namespace

int main() {
    cublasHandle_t handle;
    checkCublas(cublasCreate(&handle), "cublasCreate");

    std::vector<int> sizes = {512, 1024, 2048, 4096};
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> qdist(-127, 127);

    printf("Raw int8 GEMM throughput. Note: naive/tiled include fused dequant\n");
    printf("(scale_a[row]*scale_b[col]); the cuBLAS column only times the raw\n");
    printf("int32-accumulate GEMM, so it is a slight advantage to cuBLAS.\n\n");
    printf("%-8s %-12s %-12s %-12s %-12s %-12s %-12s\n",
           "size", "naive(ms)", "naive TOPS", "tiled(ms)", "tiled TOPS", "cuBLAS(ms)", "cuBLAS TOPS");

    for (int sz : sizes) {
        int M = sz, N = sz, K = sz;
        std::vector<int8_t> hA(M * K), hB(K * N);
        for (auto& v : hA) v = static_cast<int8_t>(qdist(rng));
        for (auto& v : hB) v = static_cast<int8_t>(qdist(rng));
        std::vector<float> hScalesA(M, 1.0f), hScalesB(N, 1.0f);

        int8_t *dA, *dB;
        float *dScalesA, *dScalesB, *dC;
        int32_t* dC_raw;
        check(cudaMalloc(&dA, (size_t)M * K), "dA");
        check(cudaMalloc(&dB, (size_t)K * N), "dB");
        check(cudaMalloc(&dScalesA, M * sizeof(float)), "scalesA");
        check(cudaMalloc(&dScalesB, N * sizeof(float)), "scalesB");
        check(cudaMalloc(&dC, (size_t)M * N * sizeof(float)), "dC");
        check(cudaMalloc(&dC_raw, (size_t)M * N * sizeof(int32_t)), "dC_raw");

        check(cudaMemcpy(dA, hA.data(), (size_t)M * K, cudaMemcpyHostToDevice), "copy A");
        check(cudaMemcpy(dB, hB.data(), (size_t)K * N, cudaMemcpyHostToDevice), "copy B");
        check(cudaMemcpy(dScalesA, hScalesA.data(), M * sizeof(float), cudaMemcpyHostToDevice), "copy scalesA");
        check(cudaMemcpy(dScalesB, hScalesB.data(), N * sizeof(float), cudaMemcpyHostToDevice), "copy scalesB");

        float ms_naive = time_kernel([&] {
            gemm_int8_naive(dA, dB, dC, dScalesA, dScalesB, M, N, K);
        }, 5, 20);

        float ms_tiled = time_kernel([&] {
            gemm_int8_tiled(dA, dB, dC, dScalesA, dScalesB, M, N, K);
        }, 5, 20);

        int32_t alpha = 1, beta = 0;
        float ms_cublas = time_kernel([&] {
            checkCublas(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                N, M, K, &alpha,
                dB, CUDA_R_8I, N,
                dA, CUDA_R_8I, K,
                &beta, dC_raw, CUDA_R_32I, N,
                CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT), "gemmEx");
        }, 5, 20);

        printf("%-8d %-12.4f %-12.2f %-12.4f %-12.2f %-12.4f %-12.2f\n",
               sz, ms_naive, tops(M, N, K, ms_naive), ms_tiled, tops(M, N, K, ms_tiled),
               ms_cublas, tops(M, N, K, ms_cublas));

        cudaFree(dA);
        cudaFree(dB);
        cudaFree(dScalesA);
        cudaFree(dScalesB);
        cudaFree(dC);
        cudaFree(dC_raw);
    }

    cublasDestroy(handle);
    return 0;
}
