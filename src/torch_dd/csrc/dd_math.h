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
  // A non-finite hi sum poisons the error terms (inf - inf = nan inside
  // two_sum, turning even the hi word into nan); fall back to the IEEE
  // double result so inf/nan propagate as they would in float64.
  if (!isfinite(s1)) return {s1, 0.0};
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
  if (!isfinite(s1)) return {s1, 0.0};
  s2 = s2 + x.lo;
  dd2 r;
  quick_two_sum(s1, s2, r.hi, r.lo);
  return r;
}

DD_HOSTDEV dd2 dd_mul(const dd2& x, const dd2& y) {
  double p1, p2;
  two_prod(x.hi, y.hi, p1, p2);
  // A non-finite leading product poisons the error term (inf - inf = nan
  // inside two_prod's fma); fall back to the IEEE product, mirroring dd_add.
  if (!isfinite(p1)) return {p1, 0.0};
  p2 = p2 + (x.hi * y.lo + x.lo * y.hi);
  dd2 r;
  quick_two_sum(p1, p2, r.hi, r.lo);
  return r;
}

DD_HOSTDEV dd2 dd_mul_d(const dd2& x, double d) {
  double p1, p2;
  two_prod(x.hi, d, p1, p2);
  if (!isfinite(p1)) return {p1, 0.0};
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

// ---------------------------------------------------------------------------
// Transcendental functions (QD algorithms). Every function mirrors the
// torch-composition in mathfn.py operation by operation, using the same
// exact hex constants as dd_const.py, so the backends agree to DD accuracy
// (bit-identical except where the f64 seed primitives log/sqrt differ by
// 1 ulp between torch and libm).

DD_HOSTDEV dd2 dd_ln2() { return {0x1.62e42fefa39efp-1, 0x1.abc9e3b39803fp-56}; }

DD_HOSTDEV dd2 dd_two_pi() { return {0x1.921fb54442d18p+2, 0x1.1a62633145c07p-52}; }

DD_HOSTDEV dd2 dd_pi_over_2() { return {0x1.921fb54442d18p+0, 0x1.1a62633145c07p-54}; }

DD_HOSTDEV dd2 dd_pi_over_16() { return {0x1.921fb54442d18p-3, 0x1.1a62633145c07p-57}; }

DD_HOSTDEV dd2 dd_inv_two_pi() { return {0x1.45f306dc9c883p-3, -0x1.6b01ec5417056p-57}; }

DD_HOSTDEV dd2 dd_sin_pi16(int i) {
  const dd2 table[5] = {
    {0.0, 0.0},
    {0x1.8f8b83c69a60bp-3, -0x1.26d19b9ff8d82p-57},
    {0x1.87de2a6aea963p-2, -0x1.72cedd3d5a610p-57},
    {0x1.1c73b39ae68c8p-1, 0x1.b25dd267f6600p-55},
    {0x1.6a09e667f3bcdp-1, -0x1.bdd3413b26456p-55},
  };
  return table[i];
}

DD_HOSTDEV dd2 dd_cos_pi16(int i) {
  const dd2 table[5] = {
    {1.0, 0.0},
    {0x1.f6297cff75cb0p-1, 0x1.562172a361fd3p-56},
    {0x1.d906bcf328d46p-1, 0x1.457e610231ac2p-56},
    {0x1.a9b66290ea1a3p-1, 0x1.9f630e8b6dac8p-60},
    {0x1.6a09e667f3bcdp-1, -0x1.bdd3413b26456p-55},
  };
  return table[i];
}

DD_HOSTDEV dd2 dd_inv_fact(int i) {
  const dd2 table[21] = {
    {1.0, 0.0},
    {1.0, 0.0},
    {0.5, 0.0},
    {0x1.5555555555555p-3, 0x1.5555555555555p-57},
    {0x1.5555555555555p-5, 0x1.5555555555555p-59},
    {0x1.1111111111111p-7, 0x1.1111111111111p-63},
    {0x1.6c16c16c16c17p-10, -0x1.f49f49f49f49fp-65},
    {0x1.a01a01a01a01ap-13, 0x1.a01a01a01a01ap-73},
    {0x1.a01a01a01a01ap-16, 0x1.a01a01a01a01ap-76},
    {0x1.71de3a556c734p-19, -0x1.c154f8ddc6c00p-73},
    {0x1.27e4fb7789f5cp-22, 0x1.cbbc05b4fa99ap-76},
    {0x1.ae64567f544e4p-26, -0x1.c062e06d1f209p-80},
    {0x1.1eed8eff8d898p-29, -0x1.2aec959e14c06p-83},
    {0x1.6124613a86d09p-33, 0x1.f28e0cc748ebep-87},
    {0x1.93974a8c07c9dp-37, 0x1.05d6f8a2efd1fp-92},
    {0x1.ae7f3e733b81fp-41, 0x1.1d8656b0ee8cbp-97},
    {0x1.ae7f3e733b81fp-45, 0x1.1d8656b0ee8cbp-101},
    {0x1.952c77030ad4ap-49, 0x1.ac981465ddc6cp-103},
    {0x1.6827863b97d97p-53, 0x1.eec01221a8b0bp-107},
    {0x1.2f49b46814157p-57, 0x1.2650f61dbdcb4p-112},
    {0x1.e542ba4020225p-62, 0x1.ea72b4afe3c2fp-120},
  };
  return table[i];
}

constexpr double kExpUnderflow = -746.0;
constexpr double kTanhSaturation = 40.0;
constexpr double kSinhSmall = 0.05;

DD_HOSTDEV dd2 dd_half(const dd2& x) { return {x.hi * 0.5, x.lo * 0.5}; }
DD_HOSTDEV dd2 dd_twice(const dd2& x) { return {x.hi * 2.0, x.lo * 2.0}; }

DD_HOSTDEV dd2 dd_exp(const dd2& x) {
  double m = nearbyint(x.hi / dd_ln2().hi);
  if (isnan(m)) {
    m = 0.0;
  }
  if (m > 1100.0) m = 1100.0;
  if (m < -1100.0) m = -1100.0;
  dd2 r = dd_sub(x, dd_mul_d(dd_ln2(), m));
  r = {r.hi * (1.0 / 512.0), r.lo * (1.0 / 512.0)};
  dd2 p = dd_mul(r, r);
  dd2 s = dd_add(r, dd_half(p));
  for (int i = 3; i <= 10; ++i) {
    p = dd_mul(p, r);
    s = dd_add(s, dd_mul(p, dd_inv_fact(i)));
  }
  for (int i = 0; i < 9; ++i) {
    s = dd_add(dd_mul(s, s), dd_twice(s));
  }
  s = dd_add_d(s, 1.0);
  int mi = static_cast<int>(m);
  dd2 out{ldexp(s.hi, mi), ldexp(s.lo, mi)};
  if (x.hi < kExpUnderflow) {
    out = {0.0, 0.0};
  }
  return out;
}

DD_HOSTDEV dd2 dd_log(const dd2& x) {
  if (x.hi == 0.0) {
    return {-INFINITY, 0.0};
  }
  if (isinf(x.hi) && x.hi > 0.0) {
    return {INFINITY, 0.0};
  }
  double y0 = log(x.hi);
  dd2 y{y0, 0.0};
  dd2 e = dd_exp(dd_neg(y));
  return dd_add(y, dd_add_d(dd_mul(x, e), -1.0));
}

DD_HOSTDEV dd2 dd_sin_taylor(const dd2& t) {
  dd2 t2 = dd_mul(t, t);
  dd2 p = dd_mul(t, t2);
  dd2 s = dd_sub(t, dd_mul(p, dd_inv_fact(3)));
  bool negative = false;
  for (int i = 5; i < 20; i += 2) {
    p = dd_mul(p, t2);
    dd2 term = dd_mul(p, dd_inv_fact(i));
    s = negative ? dd_sub(s, term) : dd_add(s, term);
    negative = !negative;
  }
  return s;
}

DD_HOSTDEV void dd_sincos(const dd2& x, dd2& sin_x, dd2& cos_x) {
  double q = nearbyint(dd_mul(x, dd_inv_two_pi()).hi);
  dd2 z = dd_sub(x, dd_mul_d(dd_two_pi(), q));
  double j = nearbyint(z.hi / dd_pi_over_2().hi);
  dd2 r = dd_sub(z, dd_mul_d(dd_pi_over_2(), j));
  double k2 = nearbyint(r.hi / dd_pi_over_16().hi);
  dd2 t = dd_sub(r, dd_mul_d(dd_pi_over_16(), k2));

  dd2 st = dd_sin_taylor(t);
  dd2 ct = dd_sqrt(dd_add_d(dd_neg(dd_mul(st, st)), 1.0));

  double ka_f = isnan(k2) ? 0.0 : fabs(k2);
  int ka = ka_f > 4.0 ? 4 : static_cast<int>(ka_f);
  double sgn = (k2 > 0.0) - (k2 < 0.0);
  dd2 u = dd_cos_pi16(ka);
  dd2 v{dd_sin_pi16(ka).hi * sgn, dd_sin_pi16(ka).lo * sgn};

  dd2 s1 = dd_add(dd_mul(u, st), dd_mul(v, ct));
  dd2 c1 = dd_sub(dd_mul(u, ct), dd_mul(v, st));

  if (j == 1.0) {
    sin_x = c1;
    cos_x = dd_neg(s1);
  } else if (j == -1.0) {
    sin_x = dd_neg(c1);
    cos_x = s1;
  } else if (j == 2.0 || j == -2.0) {
    sin_x = dd_neg(s1);
    cos_x = dd_neg(c1);
  } else {
    sin_x = s1;
    cos_x = c1;
  }
}

DD_HOSTDEV dd2 dd_sin(const dd2& x) {
  dd2 s, c;
  dd_sincos(x, s, c);
  return s;
}

DD_HOSTDEV dd2 dd_cos(const dd2& x) {
  dd2 s, c;
  dd_sincos(x, s, c);
  return c;
}

DD_HOSTDEV dd2 dd_tan(const dd2& x) {
  dd2 s, c;
  dd_sincos(x, s, c);
  return dd_div(s, c);
}

DD_HOSTDEV dd2 dd_sinh_taylor(const dd2& t) {
  dd2 t2 = dd_mul(t, t);
  dd2 p = dd_mul(t, t2);
  dd2 s = dd_add(t, dd_mul(p, dd_inv_fact(3)));
  for (int i = 5; i < 18; i += 2) {
    p = dd_mul(p, t2);
    s = dd_add(s, dd_mul(p, dd_inv_fact(i)));
  }
  return s;
}

DD_HOSTDEV dd2 dd_sinh(const dd2& x) {
  if (x.hi > 709.79) {
    return {INFINITY, 0.0};
  }
  if (x.hi < -709.79) {
    return {-INFINITY, 0.0};
  }
  if (fabs(x.hi) <= kSinhSmall) {
    return dd_sinh_taylor(x);
  }
  dd2 e = dd_exp(x);
  dd2 recip = dd_div({1.0, 0.0}, e);
  return dd_half(dd_sub(e, recip));
}

DD_HOSTDEV dd2 dd_cosh(const dd2& x) {
  if (fabs(x.hi) > 709.79) {
    return {INFINITY, 0.0};
  }
  dd2 e = dd_exp(x);
  dd2 recip = dd_div({1.0, 0.0}, e);
  return dd_half(dd_add(e, recip));
}

DD_HOSTDEV dd2 dd_tanh(const dd2& x) {
  if (fabs(x.hi) >= kTanhSaturation) {
    double sgn = (x.hi > 0.0) - (x.hi < 0.0);
    return {sgn, 0.0};
  }
  if (fabs(x.hi) <= kSinhSmall) {
    dd2 s = dd_sinh_taylor(x);
    dd2 c = dd_sqrt(dd_add_d(dd_mul(s, s), 1.0));
    return dd_div(s, c);
  }
  dd2 e = dd_exp(x);
  dd2 recip = dd_div({1.0, 0.0}, e);
  return dd_div(dd_sub(e, recip), dd_add(e, recip));
}

DD_HOSTDEV dd2 dd_rsqrt(const dd2& x) {
  if (x.hi == 0.0) {
    return {INFINITY, 0.0};
  }
  // 1/sqrt(+inf) = 0; the Newton residual would otherwise form inf*0 = nan.
  if (isinf(x.hi) && x.hi > 0.0) {
    return {0.0, 0.0};
  }
  double y0 = 1.0 / sqrt(x.hi);
  dd2 y{y0, 0.0};
  dd2 resid = dd_add_d(dd_neg(dd_mul(x, dd_mul(y, y))), 1.0);
  return dd_add(y, dd_mul(y, dd_half(resid)));
}

DD_HOSTDEV dd2 dd_pow(const dd2& x, const dd2& y) {
  return dd_exp(dd_mul(y, dd_log(x)));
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
struct ExpOp {
  DD_HOSTDEV dd2 operator()(const dd2& x) const { return dd_exp(x); }
};
struct LogOp {
  DD_HOSTDEV dd2 operator()(const dd2& x) const { return dd_log(x); }
};
struct SinOp {
  DD_HOSTDEV dd2 operator()(const dd2& x) const { return dd_sin(x); }
};
struct CosOp {
  DD_HOSTDEV dd2 operator()(const dd2& x) const { return dd_cos(x); }
};
struct TanOp {
  DD_HOSTDEV dd2 operator()(const dd2& x) const { return dd_tan(x); }
};
struct SinhOp {
  DD_HOSTDEV dd2 operator()(const dd2& x) const { return dd_sinh(x); }
};
struct CoshOp {
  DD_HOSTDEV dd2 operator()(const dd2& x) const { return dd_cosh(x); }
};
struct TanhOp {
  DD_HOSTDEV dd2 operator()(const dd2& x) const { return dd_tanh(x); }
};
struct RsqrtOp {
  DD_HOSTDEV dd2 operator()(const dd2& x) const { return dd_rsqrt(x); }
};
struct PowOp {
  DD_HOSTDEV dd2 operator()(const dd2& x, const dd2& y) const { return dd_pow(x, y); }
};

}  // namespace torch_dd
