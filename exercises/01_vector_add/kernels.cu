// =============================================================================
//  Exercise 01 — vector addition:   c[i] = a[i] + b[i]
//
//  This is YOUR file.  Each implementation is a host function with signature
//
//      void my_impl(ex::Context& ctx, const ex::fvec& a, const ex::fvec& b, ex::fvec& c);
//
//  registered with REGISTER_VECTOR_ADD("name", my_impl).  Register as many as
//  you like (here or in any new .cu file in this folder) — they are all tested
//  and benchmarked.  See common/harness.cuh for what `ctx` offers.
// =============================================================================
#include "problem.cuh"

// ---------------------------------------------------------------------------
//  naive: one thread per element
// ---------------------------------------------------------------------------
struct vector_add_naive_kernel {
  template <class Config>
  __device__ void operator()(Config config, cuda::std::span<const float> a, cuda::std::span<const float> b,
                             cuda::std::span<float> c) {
    auto i = cuda::gpu_thread.rank(cuda::grid, config);  // global thread index
    if (i < c.size()) c[i] = a[i] + b[i];
  }
};

void vector_add_naive(ex::Context& ctx, const ex::fvec& a, const ex::fvec& b, ex::fvec& c) {
  constexpr int threads_per_block = 256;
  auto config = cuda::distribute<threads_per_block>(int(c.size()));  // enough blocks to cover n
  cuda::launch(ctx.stream, config, vector_add_naive_kernel{}, a, b, c);
}
REGISTER_VECTOR_ADD("naive", vector_add_naive);

// ---------------------------------------------------------------------------
//  TODO: your versions.  Ideas: grid-stride loop, several elements per
//  thread, vectorized float4 loads (careful with the tail!).
// ---------------------------------------------------------------------------
// void vector_add_v1(ex::Context& ctx, const ex::fvec& a, const ex::fvec& b, ex::fvec& c) { ... }
// REGISTER_VECTOR_ADD("v1", vector_add_v1);
