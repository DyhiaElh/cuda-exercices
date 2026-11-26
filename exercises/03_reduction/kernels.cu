// =============================================================================
//  Exercise 03 — reduction:   out[0] = sum(in)
//
//  Signature:
//      void my_impl(ex::Context& ctx, const ex::fvec& in, ex::fvec& out);   // out.size() == 1
//  Register with REGISTER_REDUCE("name", my_impl).  Add as many as you like.
//
//  Need a temporary buffer for block partial sums (multi-pass / cascading
//  reduction)?  Use the persistent scratch pad:
//      auto& partials = ctx.scratch<float>(num_blocks);
//  It is NOT cleared between calls: re-initialise what you need yourself.
// =============================================================================
#include "problem.cuh"

// ---------------------------------------------------------------------------
//  naive: each block reduces its 256 elements in shared memory with the
//  classic "interleaved addressing" tree (divergent warps, bank conflicts),
//  then thread 0 atomically adds the block result to out[0].
// ---------------------------------------------------------------------------
struct reduce_naive_kernel {
  static constexpr int block = 256;

  template <class Config>
  __device__ void operator()(Config config, cuda::std::span<const float> in, cuda::std::span<float> out) {
    __shared__ float smem[block];
    unsigned tid = cuda::gpu_thread.rank(cuda::block, config);  // index inside the block
    auto i = cuda::gpu_thread.rank(cuda::grid, config);         // global index
    smem[tid] = i < in.size() ? in[i] : 0.f;
    __syncthreads();
    for (unsigned s = 1; s < block; s *= 2) {
      if (tid % (2 * s) == 0) smem[tid] += smem[tid + s];
      __syncthreads();
    }
    if (tid == 0) cuda::atomic_ref<float, cuda::thread_scope_device>(out[0]).fetch_add(smem[0]);
  }
};

void reduce_naive(ex::Context& ctx, const ex::fvec& in, ex::fvec& out) {
  cuda::fill_bytes(ctx.stream, out, 0);  // out[0] = 0.f  (out holds garbage on entry)
  auto config = cuda::distribute<reduce_naive_kernel::block>(int(in.size()));
  cuda::launch(ctx.stream, config, reduce_naive_kernel{}, in, out);
}
REGISTER_REDUCE("naive", reduce_naive);

// ---------------------------------------------------------------------------
//  TODO: your versions.  Classic steps (M. Harris, "Optimizing Parallel
//  Reduction in CUDA"): sequential addressing, first add during load,
//  unroll the last warp / warp shuffles (__shfl_down_sync), many elements
//  per thread (grid-stride), float4 loads, two-pass with ctx.scratch
//  instead of atomics, ...
// ---------------------------------------------------------------------------
