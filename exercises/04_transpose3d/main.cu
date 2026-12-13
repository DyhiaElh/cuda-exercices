// Test bed for exercise 04 (you do not need to edit this file).
#include "problem.cuh"

struct Transpose3d {
  using Fn = Transpose3dFn;
  struct Case {
    int nz, ny, nx;
    std::string label() const { return std::to_string(nz) + "x" + std::to_string(ny) + "x" + std::to_string(nx); }
    double bytes() const { return 2.0 * nz * ny * nx * sizeof(float); }
  };
  // There is no transpose in CUB: no reference, compare to %SOL only.
  static const char* name() { return "04 3D transpose"; }

  std::vector<Case> check_cases() {
    return {{1, 1, 1},    {1, 1, 1000}, {1000, 1, 1}, {1, 1000, 1},   {2, 3, 5},     {31, 33, 35},
            {32, 32, 32}, {17, 1, 513}, {513, 1, 17}, {100, 70, 129}, {3, 257, 255}, {255, 3, 257}};
  }
  Case bench_case(const ex::Args& a) { return {int(a.get("nz", 512)), int(a.get("ny", 512)), int(a.get("nx", 512))}; }

  Case cs{};
  std::vector<float> ref;
  std::unique_ptr<ex::fvec> in, out;

  void setup(ex::Context& ctx, const Case& c) {
    cs = c;
    auto h = ex::random_floats(std::size_t(c.nz) * c.ny * c.nx);
    ref.resize(h.size());
    for (int iz = 0; iz < c.nz; ++iz)
      for (int iy = 0; iy < c.ny; ++iy)
        for (int ix = 0; ix < c.nx; ++ix)
          ref[(std::size_t(ix) * c.ny + iy) * c.nz + iz] = h[(std::size_t(iz) * c.ny + iy) * c.nx + ix];
    out.reset();
    in = std::make_unique<ex::fvec>(cuda::make_buffer<float>(ctx.stream, ctx.pool, h));
    out = std::make_unique<ex::fvec>(ctx.alloc<float>(h.size()));
  }
  void poison(ex::Context& ctx) { cuda::fill_bytes(ctx.stream, *out, 0xFF); }
  void run(ex::Context& ctx, const Fn& f) { f(ctx, *in, *out, cs.nz, cs.ny, cs.nx); }
  std::string verify(ex::Context& ctx) {
    auto h = ex::to_host(ctx.stream, *out);
    for (std::size_t i = 0; i < h.size(); ++i)
      if (!(h[i] == ref[i]))
        return "out[" + std::to_string(i / (std::size_t(cs.ny) * cs.nz)) + "][" + std::to_string(i / cs.nz % cs.ny) +
               "][" + std::to_string(i % cs.nz) + "] = " + std::to_string(h[i]) + ", expected " +
               std::to_string(ref[i]);
    return "";
  }
};

int main(int argc, char** argv) { return ex::run_exercise<Transpose3d>(argc, argv); }
