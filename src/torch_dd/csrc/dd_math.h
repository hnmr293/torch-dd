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

DD_HOSTDEV dd2 dd_div(const dd2& x, const dd2& y) {
  double q1 = x.hi / y.hi;
  dd2 r = dd_sub(x, dd_mul_d(y, q1));
  double q2 = r.hi / y.hi;
  r = dd_sub(r, dd_mul_d(y, q2));
  double q3 = r.hi / y.hi;
  double qh, ql;
  quick_two_sum(q1, q2, qh, ql);
  return dd_add_d({qh, ql}, q3);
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
