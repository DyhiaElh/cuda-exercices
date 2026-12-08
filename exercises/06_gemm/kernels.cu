// =============================================================================
//  Exercise 06 — matrix multiplication:   C = A * B   (m x k) * (k x n)
//
//  All matrices are row-major: A[i * k + p], B[p * n + j], C[i * n + j].
//
//  Signature:
//      void my_impl(ex::Context& ctx, const ex::fvec& a, const ex::fvec& b, ex::fvec& c, int m, int n, int k);
//  Register with REGISTER_GEMM("name", my_impl).  Add as many as you like.
// =============================================================================
#include "problem.cuh"

// ---------------------------------------------------------------------------
//  naive: one thread per element of C, each computes a dot product of length k
//  straight from global memory
// ---------------------------------------------------------------------------
struct gemm_naive_kernel {
  // classic CUDA:  __global__ void gemm_naive_kernel(const float* a, const float* b, float* c, int m, int n, int k)
  template <class Config>
  __device__ void operator()(Config config, cuda::std::span<const float> a, cuda::std::span<const float> b,
                             cuda::std::span<float> c, int m, int n, int k) {
    auto idx = cuda::gpu_thread.index(cuda::grid, config);  // 3D index of this thread in the grid
    int j = idx.x;  // column of C   classic CUDA: int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = idx.y;  // row of C      classic CUDA: int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < m && j < n) {
      float sum = 0.f;
      for (int p = 0; p < k; ++p) sum += a[std::size_t(i) * k + p] * b[std::size_t(p) * n + j];
      c[std::size_t(i) * n + j] = sum;
    }
  }
};

void gemm_naive(ex::Context& ctx, const ex::fvec& a, const ex::fvec& b, ex::fvec& c, int m, int n, int k) {
  constexpr int bx = 16, by = 16;
  dim3 grid((n + bx - 1) / bx, (m + by - 1) / by);
  auto config = cuda::make_config(cuda::grid_dims(grid), cuda::block_dims<bx, by>());
  cuda::launch(ctx.stream, config, gemm_naive_kernel{}, a, b, c, m, n, k);
  // classic CUDA: gemm_naive_kernel<<<grid, dim3(bx, by), 0, stream>>>(a_ptr, b_ptr, c_ptr, m, n, k);
}
REGISTER_GEMM("naive", gemm_naive);

// ---------------------------------------------------------------------------
//  TODO: your versions
// ---------------------------------------------------------------------------
