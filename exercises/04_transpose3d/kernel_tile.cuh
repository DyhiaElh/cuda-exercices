// =============================================================================
//  Exercise 04 — 3D transpose with CUDA Tile C++:   out[ix][iy][iz] = in[iz][iy][ix]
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
//  tile naive: each block transposes one 8 x 8 x 8 tile
// ---------------------------------------------------------------------------
__tile_global__ void transpose3d_tile_naive_kernel(float* in, float* out, int nz, int ny, int nx) {
  // 3D views (row-major) cut into 8 x 8 x 8 tiles
  auto in_view = ct::partition_view{ct::tensor_span{in, ct::extents{nz, ny, nx}}, ct::shape{8_ic, 8_ic, 8_ic}};
  auto out_view = ct::partition_view{ct::tensor_span{out, ct::extents{nx, ny, nz}}, ct::shape{8_ic, 8_ic, 8_ic}};

  auto bid = ct::bid();  // tile index along x, y, z

  auto tile = in_view.load_masked(bid.z, bid.y, bid.x);
  out_view.store_masked(ct::permute(tile, ct::dimension_map{2_ic, 1_ic, 0_ic}), bid.x, bid.y, bid.z);
}

inline void transpose3d_tile_naive(ex::Context& ctx, const ex::fvec& in, ex::fvec& out, int nz, int ny, int nx) {
  constexpr int tile_dim = 8;  // must match the tile shape in the kernel
  dim3 grid((nx + tile_dim - 1) / tile_dim, (ny + tile_dim - 1) / tile_dim, (nz + tile_dim - 1) / tile_dim);
  transpose3d_tile_naive_kernel<<<grid, 1, 0, ctx.stream.get()>>>(const_cast<float*>(in.data()), out.data(), nz, ny,
                                                                  nx);
}
REGISTER_TRANSPOSE3D("tile naive", transpose3d_tile_naive);

// ---------------------------------------------------------------------------
//  TODO: your versions
// ---------------------------------------------------------------------------
