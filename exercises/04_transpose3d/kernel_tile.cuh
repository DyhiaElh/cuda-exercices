// =============================================================================
//  Exercise 04 — 3D transpose with CUDA Tile C++:   out[ix][iy][iz] = in[iz][iy][ix]
//
//  Only compiled with  cmake -DENABLE_TILE=ON  (CUDA Toolkit >= 13.3).
//  Tile kernels are launched with <<<grid, 1>>> (see 01_vector_add/kernel_tile.cuh).
//
//  Same signature and registration as in kernels.cu:
//      void my_impl(ex::Context& ctx, const ex::fvec& in, ex::fvec& out, int nz, int ny, int nx);
//      REGISTER_TRANSPOSE3D("name", my_impl);
// =============================================================================
#pragma once
#include "problem.cuh"

#include <cuda_tile.h>

namespace ct = cuda::tiles;
using namespace ct::literals;

// ---------------------------------------------------------------------------
//  tile: placeholder that computes nothing (fails the check). Write it!
// ---------------------------------------------------------------------------
__tile_global__ void transpose3d_tile_kernel(float* in, float* out, int nz, int ny, int nx) {}

inline void transpose3d_tile(ex::Context& ctx, const ex::fvec& in, ex::fvec& out, int nz, int ny, int nx) {
  dim3 grid(1);  // choose the grid
  transpose3d_tile_kernel<<<grid, 1, 0, ctx.stream.get()>>>(const_cast<float*>(in.data()), out.data(), nz, ny, nx);
}
REGISTER_TRANSPOSE3D("tile", transpose3d_tile);

// ---------------------------------------------------------------------------
//  TODO: your versions
// ---------------------------------------------------------------------------
