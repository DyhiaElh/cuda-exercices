// =============================================================================
//  Exercise 07 — inclusive scan with CUDA Tile C++:   out[i] = in[0] + ... + in[i]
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
//  tile naive: block b re-sums all the tiles before its own, then scans its tile
// ---------------------------------------------------------------------------
__tile_global__ void scan_tile_naive_kernel(float* in, float* out, int n) {
  auto in_view = ct::partition_view{ct::tensor_span{in, ct::extents{n}}, ct::shape{128_ic}};
  auto out_view = ct::partition_view{ct::tensor_span{out, ct::extents{n}}, ct::shape{128_ic}};

  int bid = ct::bid().x;  // block index = tile index

  float offset = 0.f;  // sum of all the elements before this tile
  for (auto t : ct::irange(0, bid)) offset += (float)ct::sum(in_view.load(t), 0_ic);

  out_view.store_masked(ct::partial_sum(in_view.load_masked(bid), 0_ic) + offset, bid);
}

inline void scan_tile_naive(ex::Context& ctx, const ex::fvec& in, ex::fvec& out) {
  constexpr int tile_dim = 128;  // must match the tile shape in the kernel
  int n = int(in.size());
  int num_blocks = (n + tile_dim - 1) / tile_dim;
  scan_tile_naive_kernel<<<num_blocks, 1, 0, ctx.stream.get()>>>(const_cast<float*>(in.data()), out.data(), n);
}
REGISTER_SCAN("tile naive", scan_tile_naive);

// ---------------------------------------------------------------------------
//  TODO: your versions
// ---------------------------------------------------------------------------
