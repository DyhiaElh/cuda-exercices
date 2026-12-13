// Exercise 04 — 3D transpose (medium)
//
//   in  : nz x ny x nx array, row-major     in[(iz * ny + iy) * nx + ix]
//   out : nx x ny x nz array, row-major     out[(ix * ny + iy) * nz + iz] = in[(iz * ny + iy) * nx + ix]
//
//   i.e.  out[ix][iy][iz] = in[iz][iy][ix]   (first and last axes swapped)
//
// nz, ny, nx can be anything >= 1.
#pragma once
#include "harness.cuh"

using Transpose3dFn = std::function<void(ex::Context& ctx, const ex::fvec& in, ex::fvec& out, int nz, int ny, int nx)>;

#define REGISTER_TRANSPOSE3D(name, fn) EX_REGISTER(Transpose3dFn, name, fn)
