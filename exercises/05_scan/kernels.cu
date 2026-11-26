// =============================================================================
//  Exercise 05 — inclusive scan:   out[i] = in[0] + ... + in[i]
//
//  Signature:
//      void my_impl(ex::Context& ctx, const ex::fvec& in, ex::fvec& out);
//  Register with REGISTER_SCAN("name", my_impl).  Add as many as you like.
//
//  Persistent scratch pad (block sums, look-back flags, tile counter, ...):
//      auto& sums  = ctx.scratch<float>(num_blocks, /*slot*/ 0);
//      auto& flags = ctx.scratch<unsigned>(num_blocks, /*slot*/ 1);
//  It is NOT cleared between calls: re-initialise what you need yourself.
// =============================================================================
#include "problem.cuh"

// ---------------------------------------------------------------------------
//  naive: "scan-then-propagate", recursive.
//    1. every block scans its 256 elements in shared memory (Hillis-Steele,
//       O(n log n) work) and stores its total in block_sums
//    2. block_sums is scanned recursively (same algorithm)
//    3. every block b > 0 adds block_sums[b-1] to its elements
//  Reads and writes the data ~2x more than needed.
// ---------------------------------------------------------------------------
constexpr int scan_block = 256;

struct block_scan_kernel {
  template <class Config>
  __device__ void operator()(Config config, cuda::std::span<const float> in, cuda::std::span<float> out,
                             cuda::std::span<float> block_sums) {
    __shared__ float smem[scan_block];
    unsigned tid = cuda::gpu_thread.rank(cuda::block, config);
    auto i = cuda::gpu_thread.rank(cuda::grid, config);
    smem[tid] = i < in.size() ? in[i] : 0.f;
    __syncthreads();
    for (unsigned off = 1; off < scan_block; off *= 2) {
      float v = tid >= off ? smem[tid - off] : 0.f;
      __syncthreads();
      smem[tid] += v;
      __syncthreads();
    }
    if (i < out.size()) out[i] = smem[tid];
    if (tid == scan_block - 1 && !block_sums.empty()) block_sums[cuda::block.rank(cuda::grid, config)] = smem[tid];
  }
};

struct add_block_offsets_kernel {
  template <class Config>
  __device__ void operator()(Config config, cuda::std::span<float> out, cuda::std::span<const float> scanned_sums) {
    auto b = cuda::block.rank(cuda::grid, config);
    auto i = cuda::gpu_thread.rank(cuda::grid, config);
    if (b > 0 && i < out.size()) out[i] += scanned_sums[b - 1];
  }
};

// `level` selects a different scratch slot at each recursion depth
static void scan_naive_rec(ex::Context& ctx, const ex::fvec& in, ex::fvec& out, int level) {
  int n = int(in.size());
  auto config = cuda::distribute<scan_block>(n);
  int num_blocks = (n + scan_block - 1) / scan_block;
  if (num_blocks == 1) {
    cuda::launch(ctx.stream, config, block_scan_kernel{}, in, out, cuda::std::span<float>{});
    return;
  }
  auto& sums = ctx.scratch<float>(num_blocks, level);
  cuda::launch(ctx.stream, config, block_scan_kernel{}, in, out, sums);
  scan_naive_rec(ctx, sums, sums, level + 1);  // in-place scan of the block sums
  cuda::launch(ctx.stream, config, add_block_offsets_kernel{}, out, sums);
}

void scan_naive(ex::Context& ctx, const ex::fvec& in, ex::fvec& out) { scan_naive_rec(ctx, in, out, 0); }
REGISTER_SCAN("naive", scan_naive);

// ---------------------------------------------------------------------------
//  TODO: your versions.  Steps: work-efficient block scan (Blelloch) or
//  warp-shuffle scans (__shfl_up_sync), several elements per thread,
//  reduce-then-scan (reads input twice, writes once), and finally the
//  single-pass "decoupled look-back" scan (Merrill & Garland 2016), which
//  needs per-block flags in ctx.scratch reset at every call.
// ---------------------------------------------------------------------------
