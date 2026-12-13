// =============================================================================
//  Exercise 02 — reduction with CUDA Tile C++:   out[0] = sum(in)
//
//  Only compiled with  cmake -DENABLE_TILE=ON  (CUDA Toolkit >= 13.3).
//  Tile kernels are launched with <<<num_blocks, 1>>> (see 01_vector_add/kernel_tile.cuh).
// =============================================================================
#pragma once
#include "problem.cuh"

#include <cuda_tile.h>

namespace ct = cuda::tiles;
using namespace ct::literals;

// ---------------------------------------------------------------------------
//  tile naive: each block sums one tile of 128 elements, then one atomic add
// ---------------------------------------------------------------------------
__tile_global__ void reduce_tile_naive_kernel(float* in, float* out, int n) {
  auto in_view = ct::partition_view{ct::tensor_span{in, ct::extents{n}}, ct::shape{128_ic}};

  int bid = ct::bid().x;  // block index = tile index

  auto tile_sum = ct::sum(in_view.load_masked(bid), 0_ic);  // elements past n are loaded as 0
  ct::atomic_add(out, (float)tile_sum, ct::memory_order_relaxed_t{}, ct::thread_scope_device_t{});
}

inline void reduce_tile_naive(ex::Context& ctx, const ex::fvec& in, ex::fvec& out) {
  constexpr int tile_dim = 128;  // must match the tile shape in the kernel
  int n = int(in.size());
  int num_blocks = (n + tile_dim - 1) / tile_dim;
  cuda::fill_bytes(ctx.stream, out, 0);  // out[0] = 0.f  (out holds garbage on entry)
  reduce_tile_naive_kernel<<<num_blocks, 1, 0, ctx.stream.get()>>>(const_cast<float*>(in.data()), out.data(), n);
}
REGISTER_REDUCE("tile naive", reduce_tile_naive);

// ---------------------------------------------------------------------------
//  TODO: your versions
// ---------------------------------------------------------------------------
