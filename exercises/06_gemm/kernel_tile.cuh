// =============================================================================
//  Exercise 06 — matrix multiplication with CUDA Tile C++:   C = A * B
//
//  Only compiled with  cmake -DENABLE_TILE=ON  (CUDA Toolkit >= 13.3).
//  Tile kernels are launched with <<<grid, 1>>> (see 01_vector_add/kernel_tile.cuh).
// =============================================================================
#pragma once
#include "problem.cuh"

#include <cuda_tile.h>

namespace ct = cuda::tiles;
using namespace ct::literals;

// ---------------------------------------------------------------------------
//  tile naive: each block computes one 16 x 16 tile of C, looping over k by 16
// ---------------------------------------------------------------------------
__tile_global__ void gemm_tile_naive_kernel(float* a, float* b, float* c, int m, int n, int k) {
  using acc_tile = ct::tile<float, ct::shape<16, 16>>;
  auto a_view = ct::partition_view{ct::tensor_span{a, ct::extents{m, k}}, ct::shape{16_ic, 16_ic}};
  auto b_view = ct::partition_view{ct::tensor_span{b, ct::extents{k, n}}, ct::shape{16_ic, 16_ic}};
  auto c_view = ct::partition_view{ct::tensor_span{c, ct::extents{m, n}}, ct::shape{16_ic, 16_ic}};

  auto bid = ct::bid();  // bid.x: tile column of C, bid.y: tile row of C

  acc_tile acc = ct::zeros<acc_tile>();
  int num_k_tiles = (k + 15) / 16;
  for (auto kt : ct::irange(0, num_k_tiles))  // masked loads: zeros past m, n, k
    acc = ct::mma(a_view.load_masked(bid.y, kt), b_view.load_masked(kt, bid.x), acc);

  c_view.store_masked(acc, bid.y, bid.x);
}

inline void gemm_tile_naive(ex::Context& ctx, const ex::fvec& a, const ex::fvec& b, ex::fvec& c, int m, int n, int k) {
  constexpr int tile_dim = 16;  // must match the tile shape in the kernel
  dim3 grid((n + tile_dim - 1) / tile_dim, (m + tile_dim - 1) / tile_dim);
  gemm_tile_naive_kernel<<<grid, 1, 0, ctx.stream.get()>>>(const_cast<float*>(a.data()), const_cast<float*>(b.data()),
                                                           c.data(), m, n, k);
}
REGISTER_GEMM("tile naive", gemm_tile_naive);

// ---------------------------------------------------------------------------
//  TODO: your versions
// ---------------------------------------------------------------------------
