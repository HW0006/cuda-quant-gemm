cmake_minimum_required(VERSION 3.18)
project(quant_gemm LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# DP4A needs compute capability >= 6.1. Override with
# -DCMAKE_CUDA_ARCHITECTURES=<arch> for your GPU if needed.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 70 75 80 86 89 90)
endif()

find_package(CUDAToolkit REQUIRED)

add_library(quant_gemm_lib
  src/quantize.cu
  src/gemm_naive.cu
  src/gemm_tiled.cu
)
target_include_directories(quant_gemm_lib PUBLIC include)

add_executable(test_correctness tests/test_correctness.cu)
target_link_libraries(test_correctness PRIVATE quant_gemm_lib CUDA::cudart)

add_executable(bench_gemm bench/bench_gemm.cu)
target_link_libraries(bench_gemm PRIVATE quant_gemm_lib CUDA::cudart CUDA::cublas)
