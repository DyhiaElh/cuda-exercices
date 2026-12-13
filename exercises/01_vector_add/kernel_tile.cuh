// =============================================================================
//  Exercise 01 — vector addition with CUDA Tile C++:   c[i] = a[i] + b[i]
//
//  Only compiled with  cmake -DENABLE_TILE=ON  (CUDA Toolkit >= 13.3).
//
//  A tile kernel is written for a whole block: you load / compute / store
//  tiles (small arrays whose dimensions are powers of two), the compiler maps
//  them to threads.  Launch it with  <<<num_blocks, 1>>>  (block size must be 1).
//
//  Same signature and registration as in kernels.cu:
//      void my_impl(ex::Context& ctx, const ex::fvec& a, const ex::fvec& b, ex::fvec& c);
//      REGISTER_VECTOR_ADD("name", my_impl);
// =============================================================================
#pragma once
#include "problem.cuh"

#include <cuda_tile.h>

namespace ct = cuda::tiles;
using namespace ct::literals;

// ---------------------------------------------------------------------------
//  tile naive: one tile of 128 elements per block
// ---------------------------------------------------------------------------
__tile_global__ void vector_add_tile_naive_kernel(float* a, float* b, float* c, int n) {
  // views of the arrays (n elements) cut into tiles of 128 elements
  auto a_view = ct::partition_view{ct::tensor_span{a, ct::extents{n}}, ct::shape{128_ic}};
  auto b_view = ct::partition_view{ct::tensor_span{b, ct::extents{n}}, ct::shape{128_ic}};
  auto c_view = ct::partition_view{ct::tensor_span{c, ct::extents{n}}, ct::shape{128_ic}};

  int bid = ct::bid().x;  // block index = tile index

  // masked load / store: elements past n are not read / written
  c_view.store_masked(a_view.load_masked(bid) + b_view.load_masked(bid), bid);
}

inline void vector_add_tile_naive(ex::Context& ctx, const ex::fvec& a, const ex::fvec& b, ex::fvec& c) {
  constexpr int tile_dim = 128;  // must match the tile shape in the kernel
  int n = int(c.size());
  int num_blocks = (n + tile_dim - 1) / tile_dim;
  // tile kernels take plain pointers and are launched with <<<num_blocks, 1>>>
  vector_add_tile_naive_kernel<<<num_blocks, 1, 0, ctx.stream.get()>>>(const_cast<float*>(a.data()),
                                                                       const_cast<float*>(b.data()), c.data(), n);
}
REGISTER_VECTOR_ADD("tile naive", vector_add_tile_naive);

// ---------------------------------------------------------------------------
//  TODO: your versions
// ---------------------------------------------------------------------------
