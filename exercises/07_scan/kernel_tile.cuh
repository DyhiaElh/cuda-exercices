// =============================================================================
//  Exercise 07 — inclusive scan with CUDA Tile C++:   out[i] = in[0] + ... + in[i]
//
//  Only compiled with  cmake -DENABLE_TILE=ON  (CUDA Toolkit >= 13.3).
//  Tile kernels are launched with <<<grid, 1>>> (see 01_vector_add/kernel_tile.cuh).
//
//  Same signature and registration as in kernels.cu:
//      void my_impl(ex::Context& ctx, const ex::fvec& in, ex::fvec& out);
//      REGISTER_SCAN("name", my_impl);
// =============================================================================
#pragma once
#include "problem.cuh"

#include <cuda_tile.h>

namespace ct = cuda::tiles;
using namespace ct::literals;

// ---------------------------------------------------------------------------
//  tile: placeholder that computes nothing (fails the check). Write it!
// ---------------------------------------------------------------------------
__tile_global__ void scan_tile_kernel(float* in, float* out, int n) {}

inline void scan_tile(ex::Context& ctx, const ex::fvec& in, ex::fvec& out) {
  dim3 grid(1);  // choose the grid
  scan_tile_kernel<<<grid, 1, 0, ctx.stream.get()>>>(const_cast<float*>(in.data()), out.data(), int(in.size()));
}
REGISTER_SCAN("tile", scan_tile);

// ---------------------------------------------------------------------------
//  TODO: your versions
// ---------------------------------------------------------------------------
