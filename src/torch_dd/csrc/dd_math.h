// Double-double primitives shared by the CPU and CUDA kernels.
//
// The operation ORDER in every function mirrors the pure-torch reference in
// core.py exactly, so results are bit-identical (two_prod uses fma instead
// of the Dekker split, but both compute the mathematically identical exact
// (p, e) pair). Exception: dd_sqrt seeds Newton with std::sqrt, which is
// correctly rounded, while torch.sqrt on CPU is not — the lo component may
// differ from the python path by 1 ulp there. Compile with
// -ffp-contract=off (host) / --fmad=false (device) so no additional
// contraction is introduced; explicit fma() calls are preserved regardless.

#pragma once

#include <cmath>

#if defined(__CUDACC__)
#define DD_HOSTDEV __host__ __device__ __forceinline__
#else
#define DD_HOSTDEV inline
#endif

namespace torch_dd {

struct dd2 {
  double hi;
  double lo;
};

DD_HOSTDEV void two_sum(double a, double b, double& s, double& e) {
  double ss = a + b;
  double bb = ss - a;
  double ee = (a - (ss - bb)) + (b - bb);
  s = ss;
  e = ee;
}

DD_HOSTDEV void quick_two_sum(double a, double b, double& s, double& e) {
  double ss = a + b;
  double ee = b - (ss - a);
  s = ss;
  e = ee;
}

DD_HOSTDEV void two_prod(double a, double b, double& p, double& e) {
  double pp = a * b;
  double ee = fma(a, b, -pp);
  p = pp;
  e = ee;
}

DD_HOSTDEV dd2 dd_add(const dd2& x, const dd2& y) {
  double s1, s2, t1, t2;
  two_sum(x.hi, y.hi, s1, s2);
  two_sum(x.lo, y.lo, t1, t2);
  s2 = s2 + t1;
  quick_two_sum(s1, s2, s1, s2);
  s2 = s2 + t2;
  dd2 r;
  quick_two_sum(s1, s2, r.hi, r.lo);
  return r;
}

// Sloppy addition (QD library default): 11 fp64 ops vs 20 for the accurate
// variant. Error is O(2**-106 * (|x| + |y|)) — absolute in the operand
// magnitudes rather than relative to the result — which matches the
// sum-of-|terms| error bounds used for dot-product accumulation. Used only
// inside mm, where the profile shows the FP64 pipe is the bottleneck.
DD_HOSTDEV dd2 dd_add_sloppy(const dd2& x, const dd2& y) {
  double s, e;
  two_sum(x.hi, y.hi, s, e);
  e = e + (x.lo + y.lo);
  dd2 r;
  quick_two_sum(s, e, r.hi, r.lo);
  return r;
}

DD_HOSTDEV dd2 dd_neg(const dd2& x) { return {-x.hi, -x.lo}; }

DD_HOSTDEV dd2 dd_sub(const dd2& x, const dd2& y) { return dd_add(x, dd_neg(y)); }

DD_HOSTDEV dd2 dd_abs(const dd2& x) { return x.hi < 0.0 ? dd_neg(x) : x; }

DD_HOSTDEV dd2 dd_add_d(const dd2& x, double d) {
  double s1, s2;
  two_sum(x.hi, d, s1, s2);
  s2 = s2 + x.lo;
  dd2 r;
  quick_two_sum(s1, s2, r.hi, r.lo);
  return r;
}

DD_HOSTDEV dd2 dd_mul(const dd2& x, const dd2& y) {
  double p1, p2;
  two_prod(x.hi, y.hi, p1, p2);
  p2 = p2 + (x.hi * y.lo + x.lo * y.hi);
  dd2 r;
  quick_two_sum(p1, p2, r.hi, r.lo);
  return r;
}

DD_HOSTDEV dd2 dd_mul_d(const dd2& x, double d) {
  double p1, p2;
  two_prod(x.hi, d, p1, p2);
  p2 = p2 + x.lo * d;
  dd2 r;
  quick_two_sum(p1, p2, r.hi, r.lo);
  return r;
}

// Exact power-of-two scale 2**-e from the exponent field of y_hi, clamped
// so the scale stays a normal number. Mirrors the integer bit computation
// of the python path exactly (frexp/ldexp are avoided there because
// Inductor's CPU backend miscompiles their vectorized pattern).
DD_HOSTDEV double dd_div_scale(double y_hi) {
#if defined(__CUDA_ARCH__)
  long long bits = __double_as_longlong(y_hi);
#else
  long long bits;
  __builtin_memcpy(&bits, &y_hi, sizeof(bits));
#endif
  long long e = ((bits >> 52) & 0x7FF) - 1022;
  if (e > 1022) {
    e = 1022;
  }
  long long sbits = (1023 - e) << 52;
#if defined(__CUDA_ARCH__)
  return __longlong_as_double(sbits);
#else
  double s;
  __builtin_memcpy(&s, &sbits, sizeof(s));
  return s;
#endif
}

// Long division with three refinement steps (QD accurate variant). Used on
// CPU, where float64 divides are pipelined/vectorized and this measures
// ~30% faster than the reciprocal scheme below.
DD_HOSTDEV dd2 dd_div_long(const dd2& x, const dd2& y) {
  double q1 = x.hi / y.hi;
  dd2 r = dd_sub(x, dd_mul_d(y, q1));
  double q2 = r.hi / y.hi;
  r = dd_sub(r, dd_mul_d(y, q2));
  double q3 = r.hi / y.hi;
  double qh, ql;
  quick_two_sum(q1, q2, qh, ql);
  return dd_add_d({qh, ql}, q3);
}

// Reciprocal + Newton correction (DWDivDW3 scheme). One float64 divide
// instead of three serially dependent ones — a ~2x win on CUDA, where
// float64 divides are expensive instruction sequences. Operands are
// pre-scaled by an exact power of two so the quotient is unchanged while
// the Newton correction terms stay out of the subnormal range for any
// magnitude of y. fma(-ys.hi, t, 1.0) is bit-identical to the python
// path's (1.0 - p) - e with Dekker two_prod.
DD_HOSTDEV dd2 dd_div(const dd2& x, const dd2& y) {
  double s = dd_div_scale(y.hi);
  dd2 xs{x.hi * s, x.lo * s};
  dd2 ys{y.hi * s, y.lo * s};
  double t = 1.0 / ys.hi;
  double r_hi = fma(-ys.hi, t, 1.0);
  double r_lo = -(ys.lo * t);
  double e_hi, e_lo;
  two_sum(r_hi, r_lo, e_hi, e_lo);
  dd2 m = dd_add_d(dd_mul_d({e_hi, e_lo}, t), t);
  return dd_mul(xs, m);
}

DD_HOSTDEV dd2 dd_sqrt(const dd2& x) {
  if (x.hi == 0.0) {
    return {0.0, 0.0};
  }
  double inv = 1.0 / sqrt(x.hi);
  double ax = x.hi * inv;
  double p, e;
  two_prod(ax, ax, p, e);
  dd2 diff = dd_sub(x, {p, e});
  double corr = diff.hi * (inv * 0.5);
  dd2 r;
  two_sum(ax, corr, r.hi, r.lo);
  return r;
}

// Comparison modes shared with the python wrapper: keep in sync with
// core.py (_CMP_MODES).
enum CmpMode : int64_t { kEq = 0, kNe = 1, kLt = 2, kLe = 3, kGt = 4, kGe = 5 };

DD_HOSTDEV bool dd_cmp(const dd2& x, const dd2& y, int64_t mode) {
  switch (mode) {
    case kEq:
      return x.hi == y.hi && x.lo == y.lo;
    case kNe:
      return !(x.hi == y.hi && x.lo == y.lo);
    case kLt:
      return x.hi < y.hi || (x.hi == y.hi && x.lo < y.lo);
    case kLe:
      return x.hi < y.hi || (x.hi == y.hi && x.lo <= y.lo);
    case kGt:
      return y.hi < x.hi || (y.hi == x.hi && y.lo < x.lo);
    default:  // kGe
      return y.hi < x.hi || (y.hi == x.hi && y.lo <= x.lo);
  }
}

struct AddOp {
  DD_HOSTDEV dd2 operator()(const dd2& x, const dd2& y) const { return dd_add(x, y); }
};
struct SubOp {
  DD_HOSTDEV dd2 operator()(const dd2& x, const dd2& y) const { return dd_sub(x, y); }
};
struct MulOp {
  DD_HOSTDEV dd2 operator()(const dd2& x, const dd2& y) const { return dd_mul(x, y); }
};
struct DivOp {
  DD_HOSTDEV dd2 operator()(const dd2& x, const dd2& y) const { return dd_div(x, y); }
};
struct DivLongOp {
  DD_HOSTDEV dd2 operator()(const dd2& x, const dd2& y) const { return dd_div_long(x, y); }
};
struct NegOp {
  DD_HOSTDEV dd2 operator()(const dd2& x) const { return dd_neg(x); }
};
struct AbsOp {
  DD_HOSTDEV dd2 operator()(const dd2& x) const { return dd_abs(x); }
};
struct SqrtOp {
  DD_HOSTDEV dd2 operator()(const dd2& x) const { return dd_sqrt(x); }
};
struct AddDOp {
  DD_HOSTDEV dd2 operator()(const dd2& x, double d) const { return dd_add_d(x, d); }
};
struct MulDOp {
  DD_HOSTDEV dd2 operator()(const dd2& x, double d) const { return dd_mul_d(x, d); }
};

}  // namespace torch_dd
