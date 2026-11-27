#pragma once
#include <cstdint>

// All pointers are device pointers.

// Quantize a row-major MxK float matrix to int8, one symmetric scale per row.
// dst[r*cols+c] = round(src[r*cols+c] / scales[r]), clamped to [-127, 127].
void quantize_rows(const float* src, int8_t* dst, float* scales, int rows, int cols);

// Quantize a row-major KxN float matrix to int8, one symmetric scale per column.
// dst[r*cols+c] = round(src[r*cols+c] / scales[c]), clamped to [-127, 127].
void quantize_cols(const float* src, int8_t* dst, float* scales, int rows, int cols);

// C (MxN, row-major float) = dequant(A_int8 (MxK, row-major) @ B_int8 (KxN, row-major))
// scales_a has one entry per row of A (length M), scales_b one per column of B (length N).
// C[m*N+n] = (sum_k A[m*K+k] * B[k*N+n]) * scales_a[m] * scales_b[n]
void gemm_int8_naive(const int8_t* A, const int8_t* B, float* C,
                      const float* scales_a, const float* scales_b,
                      int M, int N, int K);

void gemm_int8_tiled(const int8_t* A, const int8_t* B, float* C,
                      const float* scales_a, const float* scales_b,
                      int M, int N, int K);
