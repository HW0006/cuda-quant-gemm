#include "quant_gemm.cuh"
#include <cuda_runtime.h>
#include <vector>
#include <random>
#include <cstdio>
#include <cmath>
#include <algorithm>

namespace {
void check(cudaError_t err, const char* msg) {
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: %s\n", msg, cudaGetErrorString(err));
        exit(1);
    }
}
}

int main() {
    const int M = 256, N = 256, K = 256;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float> hA(M * K), hB(K * N);
    for (auto& v : hA) v = dist(rng);
    for (auto& v : hB) v = dist(rng);

    // FP32 reference on CPU.
    std::vector<float> ref(M * N, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) {
            float a = hA[m * K + k];
            for (int n = 0; n < N; ++n) {
                ref[m * N + n] += a * hB[k * N + n];
            }
        }
    }

    float *dA_f, *dB_f, *dC_naive, *dC_tiled;
    int8_t *dA_q, *dB_q;
    float *dScalesA, *dScalesB;
    check(cudaMalloc(&dA_f, M * K * sizeof(float)), "malloc dA_f");
    check(cudaMalloc(&dB_f, K * N * sizeof(float)), "malloc dB_f");
    check(cudaMalloc(&dA_q, M * K * sizeof(int8_t)), "malloc dA_q");
    check(cudaMalloc(&dB_q, K * N * sizeof(int8_t)), "malloc dB_q");
    check(cudaMalloc(&dScalesA, M * sizeof(float)), "malloc scalesA");
    check(cudaMalloc(&dScalesB, N * sizeof(float)), "malloc scalesB");
    check(cudaMalloc(&dC_naive, M * N * sizeof(float)), "malloc C naive");
    check(cudaMalloc(&dC_tiled, M * N * sizeof(float)), "malloc C tiled");

    check(cudaMemcpy(dA_f, hA.data(), M * K * sizeof(float), cudaMemcpyHostToDevice), "copy A");
    check(cudaMemcpy(dB_f, hB.data(), K * N * sizeof(float), cudaMemcpyHostToDevice), "copy B");

    quantize_rows(dA_f, dA_q, dScalesA, M, K);
    quantize_cols(dB_f, dB_q, dScalesB, K, N);

    gemm_int8_naive(dA_q, dB_q, dC_naive, dScalesA, dScalesB, M, N, K);
    gemm_int8_tiled(dA_q, dB_q, dC_tiled, dScalesA, dScalesB, M, N, K);
    check(cudaDeviceSynchronize(), "sync");
    check(cudaGetLastError(), "kernel launch");

    std::vector<float> hC_naive(M * N), hC_tiled(M * N);
    check(cudaMemcpy(hC_naive.data(), dC_naive, M * N * sizeof(float), cudaMemcpyDeviceToHost), "copy C naive");
    check(cudaMemcpy(hC_tiled.data(), dC_tiled, M * N * sizeof(float), cudaMemcpyDeviceToHost), "copy C tiled");

    double max_err_vs_ref = 0.0, sum_abs_ref = 0.0, max_diff_naive_tiled = 0.0;
    for (int i = 0; i < M * N; ++i) {
        max_err_vs_ref = std::max(max_err_vs_ref, (double)std::fabs(hC_naive[i] - ref[i]));
        sum_abs_ref += std::fabs(ref[i]);
        max_diff_naive_tiled = std::max(max_diff_naive_tiled, (double)std::fabs(hC_naive[i] - hC_tiled[i]));
    }
    double mean_abs_ref = sum_abs_ref / (M * N);

    printf("naive vs tiled max abs diff: %.6g (same algorithm, should be ~0)\n", max_diff_naive_tiled);
    printf("int8 vs fp32 reference: max abs err %.6g, mean |ref| %.6g (quantization error, expected > 0)\n",
           max_err_vs_ref, mean_abs_ref);

    // naive and tiled run the exact same int32 accumulation, so they must
    // match almost exactly; the int8-vs-fp32 gap is quantization error and
    // is only sanity-checked against a loose bound.
    bool ok = max_diff_naive_tiled < 1e-3 && max_err_vs_ref < 0.5 * mean_abs_ref;
    printf(ok ? "PASS\n" : "FAIL\n");

    cudaFree(dA_f); cudaFree(dB_f); cudaFree(dA_q); cudaFree(dB_q);
    cudaFree(dScalesA); cudaFree(dScalesB); cudaFree(dC_naive); cudaFree(dC_tiled);

    return ok ? 0 : 1;
}
