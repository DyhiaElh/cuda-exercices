// Exercise 01 — vector addition (easy)
//
//   c[i] = a[i] + b[i]      for i in [0, n),   n = c.size() = a.size() = b.size()
//
// n can be anything >= 1 (odd sizes, not a multiple of the block size, ...).
#pragma once
#include "harness.cuh"

using VecAddFn = std::function<void(ex::Context& ctx, const ex::fvec& a, const ex::fvec& b, ex::fvec& c)>;

#define REGISTER_VECTOR_ADD(name, fn) EX_REGISTER(VecAddFn, name, fn)
