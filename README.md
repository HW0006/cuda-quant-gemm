# quant-gemm

A hand-written CUDA kernel for symmetric per-channel INT8 quantized GEMM,
the primitive behind quantized LLM inference (LLM.int8(), SmoothQuant,
and friends all reduce to: quantize activations per-row, weights per-column,
run an int8 GEMM, dequantize the int32 accumulator).

**Status: done for its defined scope.** It's built, correctness-verified, and
benchmarked against cuBLAS on real hardware (see "Status" below). It is not
a state-of-the-art kernel — tensor cores, int4, and register tiling are
listed under "Natural next steps" as optional future work, not gaps in what
this project set out to do.

**What it actually does:** matrix multiplication (`C = A @ B`) is the single
most expensive operation in neural network inference — it dominates the
compute cost of every LLM forward pass. This project speeds that up by
compressing the numbers involved from 32-bit floats down to 8-bit integers
before multiplying (quantization), which cuts memory traffic roughly 4x and
lets the GPU use faster integer instructions instead of floating-point ones.
That's the same trick production LLM-serving systems use to run models
cheaper and faster (LLM.int8(), SmoothQuant, etc.) — this project implements
that core kernel in isolation, on its own, and proves it is both correct and
faster than the naive version, rather than wiring up a full model.

## What's here

- **Quantization** (`src/quantize.cu`): symmetric int8 quantization, one
  scale per row of `A` and one scale per column of `B` — `scale = max(|x|) / 127`.
- **Naive kernel** (`src/gemm_naive.cu`): one thread per output element,
  straight-line int8 dot product accumulated in int32. Baseline for
  correctness and for measuring the win from tiling.
- **Tiled kernel** (`src/gemm_tiled.cu`): shared-memory tiling (32x32x32)
  plus [`__dp4a`](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#dot-product-of-4-int8-pairs-and-accumulate)
  — a single instruction that does a 4-wide int8 dot product with int32
  accumulate (needs compute capability >= 6.1, i.e. Pascal or newer). `B`'s
  tile is stored *transposed* in shared memory so both operands end up
  contiguous along `k`, which makes the `__dp4a` packing a plain
  `reinterpret_cast` instead of a byte-shuffle, and keeps the global load of
  `B` coalesced.
- Fused dequantization: the int32 accumulator is scaled by
  `scales_a[row] * scales_b[col]` exactly once, on the way out of the kernel —
  no separate dequant pass over `C`.
- **Correctness test** (`tests/test_correctness.cu`): compares against an
  FP32 CPU reference, and checks the naive and tiled kernels agree with each
  other almost exactly (they run the same int32 accumulation, so any
  meaningful divergence between them is a bug, not quantization noise).
- **Benchmark** (`bench/bench_gemm.cu`): naive vs. tiled vs. cuBLAS's native
  int8 GEMM (`cublasGemmEx` with `CUBLAS_COMPUTE_32I`) across several square
  sizes, reporting TOPS. The cuBLAS column times the raw int32 GEMM only
  (no fused dequant), which is a slight edge in cuBLAS's favor — noted in
  the program's own output too.

## Build

```bash
mkdir build && cd build
cmake .. -DCMAKE_CUDA_ARCHITECTURES=<your-sm-arch>   # e.g. 86 for RTX 30xx, 89 for 40xx
make -j
./test_correctness
./bench_gemm
```

If you omit `-DCMAKE_CUDA_ARCHITECTURES`, it builds for a broad set
(70/75/80/86/89/90).

## Status

Built and run on an NVIDIA A10 (compute capability 8.6, CUDA 12.8) via a
rented cloud instance. **That instance is not currently active** — it was
terminated after verification to stop billing, so the results below are a
record of a past run, not something currently live. To reproduce, rent any
GPU with compute capability >= 6.1 and follow the Build steps above.

`test_correctness`: naive and tiled kernels agree exactly (max abs diff 0,
as expected — same int32 accumulation); int8-vs-FP32 quantization error is
~3.6% relative (max abs err 0.156, mean |ref| 4.27) for `M=N=K=256`. PASS.

`bench_gemm` (square GEMM, TOPS):

| size | naive | tiled | cuBLAS |
|-----:|------:|------:|-------:|
| 512  | 1.73  | 5.30  | 15.20  |
| 1024 | 1.86  | 5.72  | 36.44  |
| 2048 | 1.69  | 5.95  | 49.31  |
| 4096 | 1.44  | 5.08  | 40.20  |

Tiling + `__dp4a` gives a consistent ~3x over the naive kernel. cuBLAS is
still 5-10x ahead of the tiled kernel — it uses tensor-core IMMA paths this
project doesn't attempt yet (see "Natural next steps").

## Natural next steps

- Register-tiling (each thread computing a small sub-tile, not one output
  element) for higher arithmetic intensity per shared-memory load.
- Tensor-core path via `mma.sync`/IMMA for Turing+ instead of `__dp4a`.
- Int4 weights (common in LLM quantization) instead of int8.
- Zero-point (asymmetric) quantization instead of symmetric-only.
