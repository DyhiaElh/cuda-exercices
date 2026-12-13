// Exercise 03 — matrix transpose (medium)
//
//   in  : ny x nx matrix, row-major     in[iy * nx + ix]
//   out : nx x ny matrix, row-major     out[ix * ny + iy] = in[iy * nx + ix]
//
// ny and nx can be anything >= 1 (not multiples of 32, 1 x N, N x 1, ...).
#pragma once
#include "harness.cuh"

using TransposeFn = std::function<void(ex::Context& ctx, const ex::fvec& in, ex::fvec& out, int ny, int nx)>;

#define REGISTER_TRANSPOSE(name, fn) EX_REGISTER(TransposeFn, name, fn)
