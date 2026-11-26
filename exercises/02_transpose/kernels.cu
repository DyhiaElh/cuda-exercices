// =============================================================================
//  Exercise 02 — matrix transpose:   out[c][r] = in[r][c]
//
//  `in` is rows x cols (row-major), `out` is cols x rows (row-major).
//
//  Signature:
//      void my_impl(ex::Context& ctx, const ex::fvec& in, ex::fvec& out, int rows, int cols);
//  Register with REGISTER_TRANSPOSE("name", my_impl).  Add as many as you like.
// =============================================================================
#include "problem.cuh"

// ---------------------------------------------------------------------------
//  naive: one thread per element, 2D grid.  Reads are coalesced, writes are
//  strided by `rows` -> poor memory efficiency.
// ---------------------------------------------------------------------------
struct transpose_naive_kernel {
  template <class Config>
  __device__ void operator()(Config config, cuda::std::span<const float> in, cuda::std::span<float> out, int rows,
                             int cols) {
    auto idx = cuda::gpu_thread.index(cuda::grid, config);  // 3D index of this thread in the grid
    int c = idx.x, r = idx.y;
    if (r < rows && c < cols) out[std::size_t(c) * rows + r] = in[std::size_t(r) * cols + c];
  }
};

void transpose_naive(ex::Context& ctx, const ex::fvec& in, ex::fvec& out, int rows, int cols) {
  constexpr int bx = 16, by = 16;
  dim3 grid((cols + bx - 1) / bx, (rows + by - 1) / by);
  auto config = cuda::make_config(cuda::grid_dims(grid), cuda::block_dims<bx, by>());
  cuda::launch(ctx.stream, config, transpose_naive_kernel{}, in, out, rows, cols);
}
REGISTER_TRANSPOSE("naive", transpose_naive);

// ---------------------------------------------------------------------------
//  TODO: your versions.  Ideas: tile through shared memory so that both
//  reads and writes are coalesced (__shared__ float tile[32][32]), then fix
//  the shared-memory bank conflicts (tile[32][33]), several elements per
//  thread (32x8 blocks), ...
// ---------------------------------------------------------------------------
