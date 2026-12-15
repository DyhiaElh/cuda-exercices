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
  constexpr int block_dim = 64;
  auto config = cuda::distribute<block_dim>(int(in.size()));
  cuda::launch(ctx.stream, config, reduce_naive_kernel{}, in, out);
}
REGISTER_REDUCE("naive", reduce_naive);

// ---------------------------------------------------------------------------
//  TODO: your versions
// ---------------------------------------------------------------------------

// grid stride loop
// nthread_g times less gmem atomics
struct reduce_grid_stride_loop_kernel {
  template <class Config>
  __device__ void operator()(Config config, cuda::std::span<const float> in, cuda::std::span<float> out) {
    auto tid_g = cuda::gpu_thread.rank(cuda::grid, config);
    auto nthreads_g = cuda::gpu_thread.count(cuda::grid, config);

    float thread_sum = 0.0;

    for (auto i = tid_g; i < in.size(); i += nthreads_g) {
      thread_sum += in[i];
    }

    cuda::atomic_ref<float, cuda::thread_scope_device>(out[0]).fetch_add(thread_sum);
  }
};

void reduce_grid_stride_loop(ex::Context& ctx, const ex::fvec& in, ex::fvec& out) {
  cuda::fill_bytes(ctx.stream, out, 0);  // out[0] = 0.f  (out holds garbage on entry)

  constexpr int block_dim = 256;  // threads per block
  const int num_blocks = ctx.num_sms * (ctx.max_threads_per_multiprocessor / (2 * block_dim));

  // std::cout<<num_blocks*block_dim<<std::endl;

  auto config = cuda::make_config(cuda::grid_dims(num_blocks), cuda::block_dims<block_dim>());

  cuda::launch(ctx.stream, config, reduce_grid_stride_loop_kernel{}, in, out);
}
REGISTER_REDUCE("+ grid_stride_loop ", reduce_grid_stride_loop);

// smem
struct reduce_smem_kernel {
  template <class Config>
  __device__ void operator()(Config config, cuda::std::span<const float> in, cuda::std::span<float> out) {
    float thread_sum = 0.0f;
    auto tid_g = cuda::gpu_thread.rank(cuda::grid, config);
    const auto nthreads_g = cuda::gpu_thread.count(cuda::grid, config);
    for (size_t i = tid_g; i < in.size(); i += nthreads_g) {
      thread_sum += (in[i]);
    }

    auto smem_sum = cuda::dynamic_shared_memory(config);
    auto tid_b = cuda::gpu_thread.rank(cuda::block, config);

    if (tid_b == 0) smem_sum[0] = 0.0f;
    //__syncthreads();
    cuda::atomic_ref<float, cuda::thread_scope_block>(smem_sum[0]).fetch_add(thread_sum);
    __syncthreads();

    if (tid_b == 0) {
      cuda::atomic_ref<float, cuda::thread_scope_device> result(out[0]);
      result.fetch_add(smem_sum[0]);
    }
  }
};

void reduce_smem(ex::Context& ctx, const ex::fvec& in, ex::fvec& out) {
  cuda::fill_bytes(ctx.stream, out, 0);  // out[0] = 0.f  (out holds garbage on entry)
  // constexpr int block_dim = 128;
  constexpr int num_blocks = 256, block_dim = 512;
  auto config = cuda::make_config(cuda::grid_dims(num_blocks), cuda::block_dims<block_dim>(),
                                  cuda::dynamic_shared_memory<float[]>(512));
  cuda::launch(ctx.stream, config, reduce_smem_kernel{}, in, out);
}
REGISTER_REDUCE("+ smem", reduce_smem);
