// =============================================================================
//  Exercise 03 — matrix transpose with CUDA Tile C++:   out[ix][iy] = in[iy][ix]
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
//  tile naive: each block transposes one 16 x 16 tile
// ---------------------------------------------------------------------------
__tile_global__ void transpose_tile_naive_kernel(float* in, float* out, int ny, int nx) {
  // 2D views (row-major) cut into 16 x 16 tiles
  auto in_view = ct::partition_view{ct::tensor_span{in, ct::extents{ny, nx}}, ct::shape{16_ic, 16_ic}};
  auto out_view = ct::partition_view{ct::tensor_span{out, ct::extents{nx, ny}}, ct::shape{16_ic, 16_ic}};

  auto bid = ct::bid();  // bid.x: tile index along x, bid.y: tile index along y

  out_view.store_masked(ct::transpose(in_view.load_masked(bid.y, bid.x)), bid.x, bid.y);
}

inline void transpose_tile_naive(ex::Context& ctx, const ex::fvec& in, ex::fvec& out, int ny, int nx) {
  constexpr int tile_dim = 16;  // must match the tile shape in the kernel
  dim3 grid((nx + tile_dim - 1) / tile_dim, (ny + tile_dim - 1) / tile_dim);
  transpose_tile_naive_kernel<<<grid, 1, 0, ctx.stream.get()>>>(const_cast<float*>(in.data()), out.data(), ny, nx);
}
REGISTER_TRANSPOSE("tile naive", transpose_tile_naive);

// ---------------------------------------------------------------------------
//  TODO: your versions
// ---------------------------------------------------------------------------
