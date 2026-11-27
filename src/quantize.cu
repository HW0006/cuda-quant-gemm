#include "quant_gemm.cuh"
#include <cuda_runtime.h>
#include <cmath>

namespace {

__global__ void row_max_abs_kernel(const float* src, float* row_max, int rows, int cols) {
    int row = blockIdx.x;
    if (row >= rows) return;
    extern __shared__ float sdata[];
    float local_max = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        local_max = fmaxf(local_max, fabsf(src[row * cols + c]));
    }
    sdata[threadIdx.x] = local_max;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            sdata[threadIdx.x] = fmaxf(sdata[threadIdx.x], sdata[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) row_max[row] = sdata[0];
}

__global__ void quantize_rows_kernel(const float* src, int8_t* dst, const float* row_max,
                                      float* scales, int rows, int cols) {
    int row = blockIdx.x;
    if (row >= rows) return;
    __shared__ float s;
    if (threadIdx.x == 0) {
        float scale = row_max[row] / 127.0f;
        s = scale > 0.0f ? scale : 1.0f;
        scales[row] = s;
    }
    __syncthreads();
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = src[row * cols + c] / s;
        int q = __float2int_rn(v);
        q = max(-127, min(127, q));
        dst[row * cols + c] = static_cast<int8_t>(q);
    }
}

__global__ void col_max_abs_kernel(const float* src, float* col_max, int rows, int cols) {
    int col = blockIdx.x;
    if (col >= cols) return;
    extern __shared__ float sdata[];
    float local_max = 0.0f;
    for (int r = threadIdx.x; r < rows; r += blockDim.x) {
        local_max = fmaxf(local_max, fabsf(src[r * cols + col]));
    }
    sdata[threadIdx.x] = local_max;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            sdata[threadIdx.x] = fmaxf(sdata[threadIdx.x], sdata[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) col_max[col] = sdata[0];
}

__global__ void quantize_cols_kernel(const float* src, int8_t* dst, const float* col_max,
                                      float* scales, int rows, int cols) {
    int col = blockIdx.x;
    if (col >= cols) return;
    __shared__ float s;
    if (threadIdx.x == 0) {
        float scale = col_max[col] / 127.0f;
        s = scale > 0.0f ? scale : 1.0f;
        scales[col] = s;
    }
    __syncthreads();
    for (int r = threadIdx.x; r < rows; r += blockDim.x) {
        float v = src[r * cols + col] / s;
        int q = __float2int_rn(v);
        q = max(-127, min(127, q));
        dst[r * cols + col] = static_cast<int8_t>(q);
    }
}

} // namespace

void quantize_rows(const float* src, int8_t* dst, float* scales, int rows, int cols) {
    float* row_max;
    cudaMalloc(&row_max, rows * sizeof(float));
    int threads = 256;
    row_max_abs_kernel<<<rows, threads, threads * sizeof(float)>>>(src, row_max, rows, cols);
    quantize_rows_kernel<<<rows, threads>>>(src, dst, row_max, scales, rows, cols);
    cudaFree(row_max);
}

void quantize_cols(const float* src, int8_t* dst, float* scales, int rows, int cols) {
    float* col_max;
    cudaMalloc(&col_max, cols * sizeof(float));
    int threads = 256;
    col_max_abs_kernel<<<cols, threads, threads * sizeof(float)>>>(src, col_max, rows, cols);
    quantize_cols_kernel<<<cols, threads>>>(src, dst, col_max, scales, rows, cols);
    cudaFree(col_max);
}
