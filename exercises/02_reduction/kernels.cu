// =============================================================================
//  Exercise 02 — reduction:   out[0] = sum(in)
//
//  Signature:
//      void my_impl(ex::Context& ctx, const ex::fvec& in, ex::fvec& out);   // out.size() == 1
//  Register with REGISTER_REDUCE("name", my_impl).  Add as many as you like.
//
//  Need temporary device memory?  Use the persistent scratch pad (see README):
//      auto& tmp = ctx.scratch<float>(count);
//  It is NOT cleared between calls: re-initialise what you need yourself.
// =============================================================================
#include "problem.cuh"
#include <cub/cub.cuh>

// ---------------------------------------------------------------------------
//  naive: every thread atomically adds its element to out[0]
// ---------------------------------------------------------------------------
struct reduce_naive_kernel {
  template <class Config>
  __device__ void operator()(Config config, cuda::std::span<const float> in, cuda::std::span<float> out) {
    auto tid_g = cuda::gpu_thread.rank(cuda::grid, config);
    if (tid_g < in.size()) cuda::atomic_ref<float, cuda::thread_scope_device>(out[0]).fetch_add(in[tid_g]);
  }
};

void reduce_naive(ex::Context& ctx, const ex::fvec& in, ex::fvec& out) {
  cuda::fill_bytes(ctx.stream, out, 0);  // out[0] = 0.f  (out holds garbage on entry)
  constexpr int block_dim = 13;
  auto config = cuda::distribute<block_dim>(int(in.size()));
  cuda::launch(ctx.stream, config, reduce_naive_kernel{}, in, out);
}
REGISTER_REDUCE("naive", reduce_naive);

// ---------------------------------------------------------------------------
//  TODO: your versions
// ---------------------------------------------------------------------------
struct reduce_kernel {
  template <class Config>
  __device__ void operator()(Config config, cuda::std::span<const float> in, cuda::std::span<float> out) {

    float thread_sum = 0.0f;
    auto i = cuda::gpu_thread.rank(cuda::grid, config);
    const auto stride = cuda::gpu_thread.count(cuda::grid, config);
    for (size_t t = i; t < in.size(); t += stride) {
        thread_sum += (in[t]);
    }

    auto smem = cuda::dynamic_shared_memory(config);
    auto j = cuda::gpu_thread.rank(cuda::block, config);

    if (j == 0 ) smem[0] = 0.0f;
    //__syncthreads();
    cuda::atomic_ref<float, cuda::thread_scope_block> (smem[0]).fetch_add(thread_sum);
    __syncthreads();

    if ( j == 0) {
      cuda::atomic_ref<float, cuda::thread_scope_device> result(out[0]);
      result.fetch_add(smem[0]);
    }           
  }
};

void reduce(ex::Context& ctx, const ex::fvec& in, ex::fvec& out) {
  cuda::fill_bytes(ctx.stream, out, 0);  // out[0] = 0.f  (out holds garbage on entry)
 // constexpr int threads_per_block = 128;
  auto config = cuda::make_config(cuda::grid_dims(256), cuda::block_dims<512>(), cuda::dynamic_shared_memory<float[]>(512));
  cuda::launch(ctx.stream, config, reduce_kernel{}, in, out);
}
REGISTER_REDUCE("dyhia_ada", reduce);
