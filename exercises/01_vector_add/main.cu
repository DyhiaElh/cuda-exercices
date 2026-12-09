// Test bed for exercise 01 (you do not need to edit this file).
#include "problem.cuh"

#include <cub/device/device_transform.cuh>

struct VecAdd {
  using Fn = VecAddFn;
  struct Case {
    std::size_t n;
    std::string label() const { return "n=" + std::to_string(n); }
    double bytes() const { return 3.0 * n * sizeof(float); }
  };
  static const char* name() { return "01 vector add: c = a + b"; }
  static const char* reference_name() { return "cub Transform"; }

  std::vector<Case> check_cases() {
    return {{1},    {2},    {3},    {31},   {32},    {33},    {255},           {256},       {257},
            {1000}, {1023}, {1024}, {1025}, {65535}, {65537}, {(1 << 20) + 7}, {10'000'019}};
  }
  Case bench_case(const ex::Args& a) { return {std::size_t(a.get("n", 1 << 27))}; }

  std::vector<float> ref;
  std::unique_ptr<ex::fvec> a, b, c;

  void setup(ex::Context& ctx, const Case& cs) {
    auto ha = ex::random_floats(cs.n), hb = ex::random_floats(cs.n);
    ref.resize(cs.n);
    for (std::size_t i = 0; i < cs.n; ++i) ref[i] = ha[i] + hb[i];
    c.reset();
    a = std::make_unique<ex::fvec>(cuda::make_buffer<float>(ctx.stream, ctx.pool, ha));
    b = std::make_unique<ex::fvec>(cuda::make_buffer<float>(ctx.stream, ctx.pool, hb));
    c = std::make_unique<ex::fvec>(ctx.alloc<float>(cs.n));
  }
  void poison(ex::Context& ctx) { cuda::fill_bytes(ctx.stream, *c, 0xFF); }
  void run(ex::Context& ctx, const Fn& f) { f(ctx, *a, *b, *c); }
  std::string verify(ex::Context& ctx) {
    auto h = ex::to_host(ctx.stream, *c);
    for (std::size_t i = 0; i < h.size(); ++i)
      if (!(h[i] == ref[i]))
        return "c[" + std::to_string(i) + "] = " + std::to_string(h[i]) + ", expected " + std::to_string(ref[i]);
    return "";
  }

  Fn reference() {
    return [](ex::Context& ctx, const ex::fvec& a, const ex::fvec& b, ex::fvec& c) {
      auto err = cub::DeviceTransform::Transform(cuda::std::make_tuple(a.data(), b.data()), c.data(), c.size(),
                                                 cuda::std::plus<float>{}, ctx.stream);
      if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    };
  }
};

int main(int argc, char** argv) { return ex::run_exercise<VecAdd>(argc, argv); }
