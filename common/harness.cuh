// =============================================================================
//  harness.cuh — shared test bed for all exercises.  You should not need to
//  edit this file: write your kernels in exercises/<NN>/kernels.cu (or in any
//  new .cu file you drop in that folder).
// =============================================================================
#pragma once

#include <cuda/algorithm>
#include <cuda/buffer>
#include <cuda/devices>
#include <cuda/launch>
#include <cuda/memory_pool>
#include <cuda/std/span>
#include <cuda/stream>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <concepts>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <utility>
#include <vector>

namespace ex {

// ---------------------------------------------------------------------------
//  Device vectors.  `fvec` is what every exercise uses.  Passing one of these
//  to cuda::launch hands the kernel a cuda::std::span<float> (or
//  span<const float> if the buffer is const).
// ---------------------------------------------------------------------------
template <class T>
using dvec = cuda::device_buffer<T>;
using fvec = dvec<float>;

// ---------------------------------------------------------------------------
//  Context: everything an implementation gets besides its inputs/outputs.
//
//    ctx.stream          the stream to launch on (always use it!)
//    ctx.device          the device
//    ctx.num_sms         number of SMs (handy for persistent / grid-stride kernels)
//    ctx.alloc<T>(n)     allocate a fresh device vector (stream ordered)
//    ctx.scratch<T>(n)   persistent scratch pad, see below
//
//  SCRATCH PAD
//    auto& tmp = ctx.scratch<float>(n);        // slot 0
//    auto& flags = ctx.scratch<unsigned>(m, 1); // slot 1, another type
//
//  - Returns a device vector of exactly `n` elements.
//  - The SAME memory is returned on every call with the same (slot, type, n):
//    it persists across correctness runs and benchmark iterations, so you pay
//    the allocation only once (during warm-up, never in the timed region).
//  - It is NOT re-initialised for you.  On first allocation it is filled with
//    0xFF bytes (NaN for floats).  If your algorithm needs zeros / flags reset,
//    clear it yourself, e.g.  cuda::fill_bytes(ctx.stream, tmp, 0);
//  - Each implementation has its own private scratch slots.
// ---------------------------------------------------------------------------
class Context {
 public:
  cuda::device_ref device;
  cuda::stream_ref stream;
  cuda::device_memory_pool_ref pool;
  int num_sms;

  Context(cuda::device_ref dev, cuda::stream_ref s)
      : device(dev),
        stream(s),
        pool(cuda::device_default_memory_pool(dev)),
        num_sms(dev.attribute(cuda::device_attributes::multiprocessor_count)) {}

  template <class T = float>
  dvec<T> alloc(std::size_t n) {
    return cuda::make_buffer<T>(stream, pool, n, cuda::no_init);
  }

  template <class T = float>
  dvec<T>& scratch(std::size_t n, int slot = 0) {
    auto& s = slots_[slot];
    if (s && s->type() != typeid(T))
      throw std::runtime_error("ctx.scratch: slot " + std::to_string(slot) +
                               " already holds another element type");
    auto* h = static_cast<Holder<T>*>(s.get());
    if (!h || h->buf.size() != n) {
      s.reset();  // free old one first
      auto nh = std::make_unique<Holder<T>>(alloc<T>(n));
      cuda::fill_bytes(stream, nh->buf, 0xFF);
      h = nh.get();
      s = std::move(nh);
    }
    return h->buf;
  }

 private:
  struct HolderBase {
    virtual ~HolderBase() = default;
    virtual const std::type_info& type() const = 0;
  };
  template <class T>
  struct Holder : HolderBase {
    explicit Holder(dvec<T>&& b) : buf(std::move(b)) {}
    const std::type_info& type() const override { return typeid(T); }
    dvec<T> buf;
  };
  std::map<int, std::unique_ptr<HolderBase>> slots_;
};

// ---------------------------------------------------------------------------
//  Registry of implementations.  Each exercise defines its own function type
//  and a REGISTER_xxx macro on top of this.
// ---------------------------------------------------------------------------
template <class Fn>
struct Registry {
  std::vector<std::pair<std::string, Fn>> impls;
  static Registry& get() {
    static Registry r;
    return r;
  }
  bool add(const std::string& name, Fn fn) {
    impls.emplace_back(name, std::move(fn));
    return true;
  }
};

#define EX_CAT2(a, b) a##b
#define EX_CAT(a, b) EX_CAT2(a, b)
#define EX_REGISTER(FnType, name, fn) \
  static const bool EX_CAT(ex_registered_, __COUNTER__) = ::ex::Registry<FnType>::get().add(name, fn)

// ---------------------------------------------------------------------------
//  Command line:  --key value  or  --flag
// ---------------------------------------------------------------------------
struct Args {
  std::map<std::string, std::string> kv;
  Args(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      if (a.rfind("--", 0) != 0) throw std::runtime_error("bad argument: " + a);
      a = a.substr(2);
      if (i + 1 < argc && std::strncmp(argv[i + 1], "--", 2) != 0)
        kv[a] = argv[++i];
      else
        kv[a] = "1";
    }
  }
  bool has(const std::string& k) const { return kv.count(k) != 0; }
  long long get(const std::string& k, long long def) const {
    auto it = kv.find(k);
    return it == kv.end() ? def : std::stoll(it->second);
  }
  std::string str(const std::string& k, const std::string& def = "") const {
    auto it = kv.find(k);
    return it == kv.end() ? def : it->second;
  }
};

// ---------------------------------------------------------------------------
//  Small helpers for problems
// ---------------------------------------------------------------------------
template <class T>
std::vector<T> to_host(cuda::stream_ref s, const dvec<T>& d) {
  std::vector<T> h(d.size());
  cuda::copy_bytes(s, d, h);
  s.sync();
  return h;
}

inline std::mt19937_64& rng() {
  static std::mt19937_64 g(12345);
  return g;
}

// Random non-zero integers in [-4, 4] stored as float.  Any partial sum of
// these stays far below 2^24, so float sums are EXACT whatever the summation
// order: reductions / scans can be checked bit-exactly.
inline std::vector<float> random_small_ints(std::size_t n) {
  std::uniform_int_distribution<int> d(0, 7);
  std::vector<float> v(n);
  for (auto& x : v) {
    int k = d(rng());
    x = float(k < 4 ? k - 4 : k - 3);
  }
  return v;
}

inline std::vector<float> random_floats(std::size_t n, float lo = -1.f, float hi = 1.f) {
  std::uniform_real_distribution<float> d(lo, hi);
  std::vector<float> v(n);
  for (auto& x : v) x = d(rng());
  return v;
}

inline std::string fmt_bytes(double b) {
  char buf[64];
  if (b >= 1e9)
    std::snprintf(buf, sizeof buf, "%.2f GB", b / 1e9);
  else if (b >= 1e6)
    std::snprintf(buf, sizeof buf, "%.2f MB", b / 1e6);
  else
    std::snprintf(buf, sizeof buf, "%.2f KB", b / 1e3);
  return buf;
}

// ---------------------------------------------------------------------------
//  GPU info / speed of light
// ---------------------------------------------------------------------------
struct GpuInfo {
  std::string name;
  int sms = 0;
  double peak_bw = 0;    // theoretical DRAM bandwidth (bytes/s)
  double memcpy_bw = 0;  // measured device-to-device copy bandwidth (bytes/s)
  int l2_bytes = 0;
  int fp32_lanes = 0;     // FP32 FMA units per SM
  double clock_hz = 0;    // peak SM clock
  double fp32_peak = 0;   // theoretical FP32 FLOP/s (no tensor cores): SMs x lanes x 2 x clock
};

// FP32 FMA units per SM: 64 on sm_60, sm_7x and sm_80 (A100), 128 on the others
// (sm_61, sm_86, sm_89, sm_90 H100, sm_100, sm_120, ...).
inline int fp32_lanes_per_sm(int major, int minor) {
  if ((major == 6 && minor == 0) || major == 7 || (major == 8 && minor == 0)) return 64;
  return 128;
}

// ---------------------------------------------------------------------------
//  Timing: median of `iters` back-to-back runs, after `warmup` runs.
// ---------------------------------------------------------------------------
struct Timing {
  double median_s = 0, min_s = 0;
  int runs = 0;
};

class Bench {
 public:
  explicit Bench(Context& ctx) : ctx_(ctx) {}

  // Implementations slower than `slow_s` per call are timed only once.
  template <class F>
  Timing time(F&& run, int warmup, int iters, double slow_s = 0.5) {
    if (warmup > 0) {
      cuda::timed_event start(ctx_.stream);
      run();
      cuda::timed_event stop(ctx_.stream);
      stop.sync();
      double first = double((stop - start).count()) * 1e-9;
      if (first > slow_s) return {first, first, 1};
    }
    for (int i = 1; i < warmup; ++i) run();
    ctx_.stream.sync();
    std::vector<double> t;
    for (int i = 0; i < iters; ++i) {
      cuda::timed_event start(ctx_.stream);
      run();
      cuda::timed_event stop(ctx_.stream);
      stop.sync();
      t.push_back(double((stop - start).count()) * 1e-9);  // ns -> s
    }
    std::sort(t.begin(), t.end());
    return {t[t.size() / 2], t.front(), iters};
  }

 private:
  Context& ctx_;
};

inline GpuInfo query_gpu(Context& ctx) {
  GpuInfo g;
  auto d = ctx.device;
  g.name = std::string(d.name());
  g.sms = ctx.num_sms;
  double clock_khz = d.attribute(cuda::device_attributes::memory_clock_rate);
  double bus_bits = d.attribute(cuda::device_attributes::global_memory_bus_width);
  g.peak_bw = 2.0 * clock_khz * 1e3 * bus_bits / 8.0;  // DDR: 2 transfers / clock
  g.l2_bytes = d.attribute(cuda::device_attributes::l2_cache_size);
  g.fp32_lanes = fp32_lanes_per_sm(d.attribute(cuda::device_attributes::compute_capability_major),
                                   d.attribute(cuda::device_attributes::compute_capability_minor));
  g.clock_hz = double(d.attribute(cuda::device_attributes::clock_rate)) * 1e3;  // kHz -> Hz
  g.fp32_peak = 2.0 * g.sms * g.fp32_lanes * g.clock_hz;                        // 1 FMA = 2 FLOP

  // measured memcpy bandwidth (read + write), 256 MB
  const std::size_t n = std::size_t(1) << 26;
  auto a = ctx.alloc<float>(n), b = ctx.alloc<float>(n);
  cuda::fill_bytes(ctx.stream, a, 0);
  Bench bench(ctx);
  auto t = bench.time([&] { cuda::copy_bytes(ctx.stream, a, b); }, 3, 20);
  g.memcpy_bw = 2.0 * n * sizeof(float) / t.median_s;
  return g;
}

// ---------------------------------------------------------------------------
//  The generic driver.  A Problem must provide:
//
//    using Fn = std::function<...>;            implementation signature
//    struct Case { std::string label() const; double bytes() const; };
//                                              optional: double flops() const;
//                                              -> compute-bound problem, timed
//                                                 in GFLOP/s vs the FP32 peak
//    static const char* name();
//    std::vector<Case> check_cases();          corner cases for correctness
//    Case bench_case(const Args&);             big case for benchmarking
//    void setup(Context&, const Case&);        create inputs + host reference
//    void poison(Context&);                    fill outputs with garbage
//    void run(Context&, const Fn&);            call the implementation
//    std::string verify(Context&);             "" if OK, else an error message
//    Fn reference();                           CUB (or memcpy) baseline
//    static const char* reference_name();
// ---------------------------------------------------------------------------
template <class Case>
concept ComputeBound = requires(const Case& c) {
  { c.flops() } -> std::convertible_to<double>;
};

template <class Problem>
int run_exercise(int argc, char** argv) {
  using Fn = typename Problem::Fn;
  constexpr bool compute_bound = ComputeBound<typename Problem::Case>;
  try {
    Args args(argc, argv);
    if (args.has("help")) {
      std::printf(
          "usage: %s [--impl name1,name2] [--check-only] [--bench-only] [--no-ref]\n"
          "          [--iters N] [--warmup N] [problem options, see README]\n",
          argv[0]);
      return 0;
    }
    const bool do_check = !args.has("bench-only");
    const bool do_bench = !args.has("check-only");
    const int iters = int(args.get("iters", 20));
    const int warmup = int(args.get("warmup", 3));

    cuda::device_ref dev = cuda::devices[0];
    cuda::stream stream{dev};
    Context main_ctx(dev, stream);
    GpuInfo gpu = query_gpu(main_ctx);

    std::printf("=== %s ===\n", Problem::name());
#ifndef NDEBUG
    std::printf("WARNING: debug build, timings are meaningless (use -DCMAKE_BUILD_TYPE=Release)\n");
#endif
    std::printf("GPU: %s, %d SMs, L2 %s\n", gpu.name.c_str(), gpu.sms, fmt_bytes(gpu.l2_bytes).c_str());
    std::printf("DRAM bandwidth: theoretical %.0f GB/s, measured memcpy %.0f GB/s (%.0f%%)\n", gpu.peak_bw / 1e9,
                gpu.memcpy_bw / 1e9, 100 * gpu.memcpy_bw / gpu.peak_bw);
    if (compute_bound)
      std::printf("FP32 peak (no tensor cores): %.1f TFLOP/s = %d SMs x %d FMA/clock x 2 FLOP x %.2f GHz\n",
                  gpu.fp32_peak / 1e12, gpu.sms, gpu.fp32_lanes, gpu.clock_hz / 1e9);
    std::printf("\n");

    // ---- select implementations
    Problem prob;
    std::vector<std::pair<std::string, Fn>> impls;
    if (!args.has("no-ref")) impls.emplace_back(std::string("[ref] ") + Problem::reference_name(), prob.reference());
    std::string filter = args.str("impl");
    auto selected = [&](const std::string& n) {
      if (filter.empty()) return true;
      std::size_t p = 0;
      while (p <= filter.size()) {
        std::size_t q = filter.find(',', p);
        if (q == std::string::npos) q = filter.size();
        if (filter.substr(p, q - p) == n) return true;
        p = q + 1;
      }
      return false;
    };
    for (auto& [n, f] : Registry<Fn>::get().impls)
      if (selected(n)) impls.emplace_back(n, f);

    std::vector<std::unique_ptr<Context>> ctxs;
    for (std::size_t i = 0; i < impls.size(); ++i) ctxs.push_back(std::make_unique<Context>(dev, stream));
    std::vector<bool> ok(impls.size(), true);

    // ---- correctness on corner cases (each case run twice: catches scratch
    //      buffers / outputs that are not re-initialised between calls)
    if (do_check) {
      auto cases = prob.check_cases();
      std::printf("Correctness (%zu cases, each run twice):\n", cases.size());
      for (std::size_t i = 0; i < impls.size(); ++i) {
        std::string err;
        for (auto& c : cases) {
          prob.setup(main_ctx, c);
          for (int rep = 0; rep < 2 && err.empty(); ++rep) {
            prob.poison(main_ctx);
            prob.run(*ctxs[i], impls[i].second);
            err = prob.verify(main_ctx);
            if (!err.empty()) err = c.label() + (rep ? " (2nd call)" : "") + ": " + err;
          }
          if (!err.empty()) break;
        }
        ok[i] = err.empty();
        std::printf("  %-30s %s %s\n", impls[i].first.c_str(), ok[i] ? "PASS" : "FAIL", err.c_str());
      }
      std::printf("\n");
    }

    // ---- benchmark
    if (do_bench) {
      auto c = prob.bench_case(args);
      prob.setup(main_ctx, c);
      // Memory-bound problems are measured in GB/s against the DRAM bandwidth,
      // compute-bound ones (Case::flops()) in GFLOP/s against the FP32 peak.
      double work = 0, peak = 0;
      if constexpr (compute_bound) {
        work = c.flops();
        peak = gpu.fp32_peak;
        std::printf("Benchmark: %s, %.1f GFLOP, median of %d runs\n", c.label().c_str(), work / 1e9, iters);
        std::printf("  %-30s %10s %10s %8s %8s  %s\n", "impl", "time(us)", "GFLOP/s", "%SOL", "vs ref", "check");
        std::printf("  %-30s %10.1f %10.0f %7.0f%% %8s\n", "[SOL] FP32 peak", work / peak * 1e6, peak / 1e9, 100.0, "");
      } else {
        work = c.bytes();
        peak = gpu.peak_bw;
        std::printf("Benchmark: %s, %s moved, median of %d runs\n", c.label().c_str(), fmt_bytes(work).c_str(), iters);
        std::printf("  %-30s %10s %10s %8s %8s %8s  %s\n", "impl", "time(us)", "GB/s", "%SOL", "%memcpy", "vs ref",
                    "check");
        std::printf("  %-30s %10.1f %10.0f %7.0f%% %8s %8s\n", "[SOL] DRAM roofline", work / peak * 1e6, peak / 1e9,
                    100.0, "", "");
      }
      double ref_t = 0;
      Bench bench(main_ctx);
      for (std::size_t i = 0; i < impls.size(); ++i) {
        if (!ok[i]) {
          std::printf("  %-30s %10s   (skipped: failed correctness)\n", impls[i].first.c_str(), "-");
          continue;
        }
        prob.poison(main_ctx);
        auto t = bench.time([&] { prob.run(*ctxs[i], impls[i].second); }, warmup, iters);
        std::string err = prob.verify(main_ctx);  // still correct after many calls?
        if (i == 0 && !args.has("no-ref")) ref_t = t.median_s;
        double rate = work / t.median_s;  // bytes/s or FLOP/s
        char vs[32] = "";
        if (ref_t > 0) std::snprintf(vs, sizeof vs, "%.2fx", ref_t / t.median_s);
        std::string check = err.empty() ? std::string("ok") : "FAIL: " + err;
        if constexpr (compute_bound)
          std::printf("  %-30s %10.1f %10.0f %7.0f%% %8s  %s\n", impls[i].first.c_str(), t.median_s * 1e6, rate / 1e9,
                      100 * rate / peak, vs, check.c_str());
        else
          std::printf("  %-30s %10.1f %10.0f %7.0f%% %7.0f%% %8s  %s\n", impls[i].first.c_str(), t.median_s * 1e6,
                      rate / 1e9, 100 * rate / peak, 100 * rate / gpu.memcpy_bw, vs, check.c_str());
        if (t.runs == 1) std::printf("  %-30s (slow: timed once)\n", "");
      }
      if constexpr (compute_bound)
        std::printf("\n  %%SOL    = achieved FLOP/s / theoretical FP32 peak (CUDA cores, no tensor cores)\n");
      else
        std::printf(
            "\n  %%SOL    = achieved bandwidth / theoretical DRAM bandwidth\n"
            "  %%memcpy = achieved bandwidth / measured device memcpy bandwidth (practical ceiling)\n");
      std::printf("  vs ref  = speed relative to the [ref] row (>1 means faster than the reference)\n");
    }
    return 0;
  } catch (std::exception& e) {
    std::fprintf(stderr,
                 "\nERROR: %s\n"
                 "Hint: run under `compute-sanitizer` to locate out-of-bounds accesses.\n",
                 e.what());
    return 1;
  }
}

}  // namespace ex
