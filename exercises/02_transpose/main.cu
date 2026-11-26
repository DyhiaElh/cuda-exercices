// Test bed for exercise 02 (you do not need to edit this file).
#include "problem.cuh"

struct Transpose {
  using Fn = TransposeFn;
  struct Case {
    int rows, cols;
    std::string label() const { return std::to_string(rows) + "x" + std::to_string(cols); }
    double bytes() const { return 2.0 * rows * cols * sizeof(float); }
  };
  static const char* name() { return "02 matrix transpose"; }
  // There is no transpose in CUB: a plain device memcpy of the same matrix is
  // the practical speed of light.
  static const char* reference_name() { return "memcpy"; }

  std::vector<Case> check_cases() {
    return {{1, 1},     {1, 1000},   {1000, 1},  {2, 3},     {31, 33},   {32, 32},   {33, 31},
            {64, 64},   {100, 257},  {257, 100}, {1024, 1024}, {1023, 1025}, {4097, 2049}};
  }
  Case bench_case(const ex::Args& a) { return {int(a.get("rows", 8192)), int(a.get("cols", 8192))}; }

  Case cs{};
  std::vector<float> ref;
  std::unique_ptr<ex::fvec> in, out;
  bool is_ref_run = false;

  void setup(ex::Context& ctx, const Case& c) {
    cs = c;
    auto h = ex::random_floats(std::size_t(c.rows) * c.cols);
    ref.resize(h.size());
    for (int r = 0; r < c.rows; ++r)
      for (int k = 0; k < c.cols; ++k) ref[std::size_t(k) * c.rows + r] = h[std::size_t(r) * c.cols + k];
    out.reset();
    in = std::make_unique<ex::fvec>(cuda::make_buffer<float>(ctx.stream, ctx.pool, h));
    out = std::make_unique<ex::fvec>(ctx.alloc<float>(h.size()));
  }
  void poison(ex::Context& ctx) { cuda::fill_bytes(ctx.stream, *out, 0xFF); }
  void run(ex::Context& ctx, const Fn& f) {
    is_ref_run = false;  // set back to true by the reference itself
    f(ctx, *in, *out, cs.rows, cs.cols);
  }
  std::string verify(ex::Context& ctx) {
    auto h = ex::to_host(ctx.stream, *out);
    if (is_ref_run) return "";  // the memcpy reference obviously does not transpose
    for (std::size_t i = 0; i < h.size(); ++i)
      if (!(h[i] == ref[i]))
        return "out[" + std::to_string(i / cs.rows) + "][" + std::to_string(i % cs.rows) +
               "] = " + std::to_string(h[i]) + ", expected " + std::to_string(ref[i]);
    return "";
  }

  Fn reference() {
    return [this](ex::Context& ctx, const ex::fvec& in, ex::fvec& out, int, int) {
      is_ref_run = true;
      cuda::copy_bytes(ctx.stream, in, out);
    };
  }
};

int main(int argc, char** argv) { return ex::run_exercise<Transpose>(argc, argv); }
