// =============================================================================
//  Exercise 03 — matrix transpose with CUDA Tile C++:   out[ix][iy] = in[iy][ix]
//
//  Only compiled with  cmake -DENABLE_TILE=ON  (CUDA Toolkit >= 13.3).
//  Tile kernels are launched with <<<grid, 1>>> (see 01_vector_add/kernel_tile.cuh).
//
//  Same signature and registration as in kernels.cu:
//      void my_impl(ex::Context& ctx, const ex::fvec& in, ex::fvec& out, int ny, int nx);
//      REGISTER_TRANSPOSE("name", my_impl);
// =============================================================================
#pragma once
#include "problem.cuh"

#include <cuda_tile.h>

namespace ct = cuda::tiles;
using namespace ct::literals;

// ---------------------------------------------------------------------------
//  tile: placeholder that computes nothing (fails the check). Write it!
// ---------------------------------------------------------------------------
__tile_global__ void transpose_tile_kernel(float* in, float* out, int ny, int nx) {}

inline void transpose_tile(ex::Context& ctx, const ex::fvec& in, ex::fvec& out, int ny, int nx) {
  dim3 grid(1);  // choose the grid
  transpose_tile_kernel<<<grid, 1, 0, ctx.stream.get()>>>(const_cast<float*>(in.data()), out.data(), ny, nx);
}
REGISTER_TRANSPOSE("tile", transpose_tile);

// ---------------------------------------------------------------------------
//  TODO: your versions
// ---------------------------------------------------------------------------
