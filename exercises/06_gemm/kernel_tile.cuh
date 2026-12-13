// =============================================================================
//  Exercise 06 — matrix multiplication with CUDA Tile C++:   C = A * B
//
//  Only compiled with  cmake -DENABLE_TILE=ON  (CUDA Toolkit >= 13.3).
//  Tile kernels are launched with <<<grid, 1>>> (see 01_vector_add/kernel_tile.cuh).
//
//  Same signature and registration as in kernels.cu:
//      void my_impl(ex::Context& ctx, const ex::fvec& a, const ex::fvec& b, ex::fvec& c, int m, int n, int k);
//      REGISTER_GEMM("name", my_impl);
// =============================================================================
#pragma once
#include "problem.cuh"

#include <cuda_tile.h>

namespace ct = cuda::tiles;
using namespace ct::literals;

// ---------------------------------------------------------------------------
//  tile: placeholder that computes nothing (fails the check). Write it!
// ---------------------------------------------------------------------------
__tile_global__ void gemm_tile_kernel(float* a, float* b, float* c, int m, int n, int k) {}

inline void gemm_tile(ex::Context& ctx, const ex::fvec& a, const ex::fvec& b, ex::fvec& c, int m, int n, int k) {
  dim3 grid(1);  // choose the grid
  gemm_tile_kernel<<<grid, 1, 0, ctx.stream.get()>>>(const_cast<float*>(a.data()), const_cast<float*>(b.data()),
                                                     c.data(), m, n, k);
}
REGISTER_GEMM("tile", gemm_tile);

// ---------------------------------------------------------------------------
//  TODO: your versions
// ---------------------------------------------------------------------------
