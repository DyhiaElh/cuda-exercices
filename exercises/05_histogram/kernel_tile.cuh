// =============================================================================
//  Exercise 05 — histogram with CUDA Tile C++:   hist[int(x * nbins)]++  for x in [0,1)
//
//  Only compiled with  cmake -DENABLE_TILE=ON  (CUDA Toolkit >= 13.3).
//  Tile kernels are launched with <<<grid, 1>>> (see 01_vector_add/kernel_tile.cuh).
//
//  Same signature and registration as in kernels.cu:
//      void my_impl(ex::Context& ctx, const ex::fvec& in, ex::dvec<unsigned>& hist);
//      REGISTER_HISTOGRAM("name", my_impl);
// =============================================================================
#pragma once
#include "problem.cuh"

#include <cuda_tile.h>

namespace ct = cuda::tiles;
using namespace ct::literals;

// ---------------------------------------------------------------------------
//  tile: placeholder that computes nothing (fails the check). Write it!
// ---------------------------------------------------------------------------
__tile_global__ void histogram_tile_kernel(float* in, unsigned* hist, int n, int nbins) {}

inline void histogram_tile(ex::Context& ctx, const ex::fvec& in, ex::dvec<unsigned>& hist) {
  dim3 grid(1);  // choose the grid
  histogram_tile_kernel<<<grid, 1, 0, ctx.stream.get()>>>(const_cast<float*>(in.data()), hist.data(), int(in.size()),
                                                          int(hist.size()));
}
REGISTER_HISTOGRAM("tile", histogram_tile);

// ---------------------------------------------------------------------------
//  TODO: your versions
// ---------------------------------------------------------------------------
