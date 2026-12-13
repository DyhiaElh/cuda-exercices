// Test bed for exercise 03 (you do not need to edit this file).
#include "problem.cuh"

#include <cublas_v2.h>

namespace {

void cublas_check(cublasStatus_t s, const char* what) {
  if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(what) + ": " + cublasGetStatusString(s));
}

}  // namespace

struct Transpose {
  using Fn = TransposeFn;
  struct Case {
    int ny, nx;
    std::string label() const { return std::to_string(ny) + "x" + std::to_string(nx); }
    double bytes() const { return 2.0 * ny * nx * sizeof(float); }
  };
  static const char* name() { return "03 matrix transpose"; }
  static const char* reference_name() { return "cublasSgeam"; }

  cublasHandle_t handle{};
  Transpose() { cublas_check(cublasCreate(&handle), "cublasCreate"); }
  ~Transpose() { cublasDestroy(handle); }
  Transpose(const Transpose&) = delete;
  Transpose& operator=(const Transpose&) = delete;

  std::vector<Case> check_cases() {
    return {{1, 1},   {1, 1000},  {1000, 1},  {2, 3},       {31, 33},     {32, 32},    {33, 31},
            {64, 64}, {100, 257}, {257, 100}, {1024, 1024}, {1023, 1025}, {4097, 2049}};
  }
  Case bench_case(const ex::Args& a) { return {int(a.get("ny", 8192)), int(a.get("nx", 8192))}; }

  Case cs{};
  std::vector<float> ref;
  std::unique_ptr<ex::fvec> in, out;

  void setup(ex::Context& ctx, const Case& c) {
    cs = c;
    auto h = ex::random_floats(std::size_t(c.ny) * c.nx);
    ref.resize(h.size());
    for (int iy = 0; iy < c.ny; ++iy)
      for (int ix = 0; ix < c.nx; ++ix) ref[std::size_t(ix) * c.ny + iy] = h[std::size_t(iy) * c.nx + ix];
    out.reset();
    in = std::make_unique<ex::fvec>(cuda::make_buffer<float>(ctx.stream, ctx.pool, h));
    out = std::make_unique<ex::fvec>(ctx.alloc<float>(h.size()));
  }
  void poison(ex::Context& ctx) { cuda::fill_bytes(ctx.stream, *out, 0xFF); }
  void run(ex::Context& ctx, const Fn& f) { f(ctx, *in, *out, cs.ny, cs.nx); }
  std::string verify(ex::Context& ctx) {
    auto h = ex::to_host(ctx.stream, *out);
    for (std::size_t i = 0; i < h.size(); ++i)
      if (!(h[i] == ref[i]))
        return "out[" + std::to_string(i / cs.ny) + "][" + std::to_string(i % cs.ny) + "] = " + std::to_string(h[i]) +
               ", expected " + std::to_string(ref[i]);
    return "";
  }

  // cuBLAS is column-major: row-major `in` (ny x nx) is a column-major nx x ny matrix A (lda = nx),
  // row-major `out` (nx x ny) a column-major ny x nx matrix C (ldc = ny).  C = 1 * A^T + 0 * C.
  Fn reference() {
    return [this](ex::Context& ctx, const ex::fvec& in, ex::fvec& out, int ny, int nx) {
      const float one = 1.f, zero = 0.f;
      cublas_check(cublasSetStream(handle, ctx.stream.get()), "cublasSetStream");
      cublas_check(cublasSgeam(handle, CUBLAS_OP_T, CUBLAS_OP_N, ny, nx, &one, in.data(), nx, &zero, out.data(), ny,
                               out.data(), ny),
                   "cublasSgeam");
    };
  }
};

int main(int argc, char** argv) { return ex::run_exercise<Transpose>(argc, argv); }
