// =============================================================================
//  Exercise 05 — histogram with CUDA Tile C++:   hist[int(x * nbins)]++  for x in [0,1)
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
//  tile naive: each block takes one tile of 128 samples, one global atomic per sample
// ---------------------------------------------------------------------------
__tile_global__ void histogram_tile_naive_kernel(float* in, unsigned* hist, int n, int nbins) {
  using ones_tile = ct::tile<unsigned, ct::shape<128>>;
  auto in_view = ct::partition_view{ct::tensor_span{in, ct::extents{n}}, ct::shape{128_ic}};

  int bid = ct::bid().x;  // block index = tile index

  auto x = in_view.load_masked(ct::view_padding_nan_t{}, bid);  // NaN past n: never in [0, 1)
  auto valid = (x >= 0.f) && (x < 1.f);
  auto x_valid = ct::select(valid, x, ct::zeros<decltype(x)>());  // both branches must have the same tile type
  auto bin = ct::element_cast<int>(x_valid * float(nbins));
  ct::atomic_add_masked(hist + bin, ct::full<ones_tile>(1u), valid, ct::memory_order_relaxed_t{},
                        ct::thread_scope_device_t{});
}

inline void histogram_tile_naive(ex::Context& ctx, const ex::fvec& in, ex::dvec<unsigned>& hist) {
  constexpr int tile_dim = 128;  // must match the tile shape in the kernel
  int n = int(in.size());
  int num_blocks = (n + tile_dim - 1) / tile_dim;
  cuda::fill_bytes(ctx.stream, hist, 0);  // hist holds garbage on entry
  histogram_tile_naive_kernel<<<num_blocks, 1, 0, ctx.stream.get()>>>(const_cast<float*>(in.data()), hist.data(), n,
                                                                      int(hist.size()));
}
REGISTER_HISTOGRAM("tile naive", histogram_tile_naive);

// ---------------------------------------------------------------------------
//  TODO: your versions
// ---------------------------------------------------------------------------
