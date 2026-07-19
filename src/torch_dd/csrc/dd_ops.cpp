// CPU implementations and operator registration for torch_dd native ops.
//
// All kernels expect float64, contiguous, same-shape (already broadcast)
// inputs on the same device; the python wrapper in core.py guarantees this.

#include <ATen/Parallel.h>
#include <torch/extension.h>

#include <tuple>

#include "dd_math.h"

namespace torch_dd {
namespace {

using at::Tensor;

void check_inputs(std::initializer_list<const Tensor*> ts) {
  const Tensor* first = *ts.begin();
  for (const Tensor* t : ts) {
    TORCH_CHECK(t->scalar_type() == at::kDouble, "torch_dd: float64 tensors required");
    TORCH_CHECK(t->is_contiguous(), "torch_dd: contiguous tensors required");
    TORCH_CHECK(t->device() == first->device(), "torch_dd: all operands must be on the same device");
    TORCH_CHECK(t->numel() == first->numel(), "torch_dd: operands must have equal numel");
  }
}

template <typename Op>
std::tuple<Tensor, Tensor> binary_cpu_impl(const Tensor& ah, const Tensor& al,
                                           const Tensor& bh, const Tensor& bl) {
  check_inputs({&ah, &al, &bh, &bl});
  Tensor oh = at::empty_like(ah);
  Tensor ol = at::empty_like(ah);
  const double* pah = ah.const_data_ptr<double>();
  const double* pal = al.const_data_ptr<double>();
  const double* pbh = bh.const_data_ptr<double>();
  const double* pbl = bl.const_data_ptr<double>();
  double* poh = oh.mutable_data_ptr<double>();
  double* pol = ol.mutable_data_ptr<double>();
  at::parallel_for(0, ah.numel(), 2048, [&](int64_t begin, int64_t end) {
    Op op;
    for (int64_t i = begin; i < end; ++i) {
      dd2 r = op(dd2{pah[i], pal[i]}, dd2{pbh[i], pbl[i]});
      poh[i] = r.hi;
      pol[i] = r.lo;
    }
  });
  return {oh, ol};
}

template <typename Op>
std::tuple<Tensor, Tensor> unary_cpu_impl(const Tensor& ah, const Tensor& al) {
  check_inputs({&ah, &al});
  Tensor oh = at::empty_like(ah);
  Tensor ol = at::empty_like(ah);
  const double* pah = ah.const_data_ptr<double>();
  const double* pal = al.const_data_ptr<double>();
  double* poh = oh.mutable_data_ptr<double>();
  double* pol = ol.mutable_data_ptr<double>();
  at::parallel_for(0, ah.numel(), 2048, [&](int64_t begin, int64_t end) {
    Op op;
    for (int64_t i = begin; i < end; ++i) {
      dd2 r = op(dd2{pah[i], pal[i]});
      poh[i] = r.hi;
      pol[i] = r.lo;
    }
  });
  return {oh, ol};
}

template <typename Op>
std::tuple<Tensor, Tensor> scalar_cpu_impl(const Tensor& ah, const Tensor& al,
                                           const Tensor& b) {
  check_inputs({&ah, &al, &b});
  Tensor oh = at::empty_like(ah);
  Tensor ol = at::empty_like(ah);
  const double* pah = ah.const_data_ptr<double>();
  const double* pal = al.const_data_ptr<double>();
  const double* pb = b.const_data_ptr<double>();
  double* poh = oh.mutable_data_ptr<double>();
  double* pol = ol.mutable_data_ptr<double>();
  at::parallel_for(0, ah.numel(), 2048, [&](int64_t begin, int64_t end) {
    Op op;
    for (int64_t i = begin; i < end; ++i) {
      dd2 r = op(dd2{pah[i], pal[i]}, pb[i]);
      poh[i] = r.hi;
      pol[i] = r.lo;
    }
  });
  return {oh, ol};
}

Tensor cmp_cpu(const Tensor& ah, const Tensor& al, const Tensor& bh,
               const Tensor& bl, int64_t mode) {
  check_inputs({&ah, &al, &bh, &bl});
  Tensor out = at::empty_like(ah, ah.options().dtype(at::kBool));
  const double* pah = ah.const_data_ptr<double>();
  const double* pal = al.const_data_ptr<double>();
  const double* pbh = bh.const_data_ptr<double>();
  const double* pbl = bl.const_data_ptr<double>();
  bool* po = out.mutable_data_ptr<bool>();
  at::parallel_for(0, ah.numel(), 2048, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) {
      po[i] = dd_cmp(dd2{pah[i], pal[i]}, dd2{pbh[i], pbl[i]}, mode);
    }
  });
  return out;
}

// Input (rows, k) -> per-row sequential DD accumulation, output (rows,).
std::tuple<Tensor, Tensor> sum_rows_cpu(const Tensor& ah, const Tensor& al) {
  check_inputs({&ah, &al});
  TORCH_CHECK(ah.dim() == 2, "torch_dd: sum_dd_rows expects a 2-D input");
  int64_t rows = ah.size(0);
  int64_t k = ah.size(1);
  Tensor oh = at::empty({rows}, ah.options());
  Tensor ol = at::empty({rows}, ah.options());
  const double* pah = ah.const_data_ptr<double>();
  const double* pal = al.const_data_ptr<double>();
  double* poh = oh.mutable_data_ptr<double>();
  double* pol = ol.mutable_data_ptr<double>();
  at::parallel_for(0, rows, 1, [&](int64_t begin, int64_t end) {
    for (int64_t r = begin; r < end; ++r) {
      dd2 acc{0.0, 0.0};
      const double* rh = pah + r * k;
      const double* rl = pal + r * k;
      for (int64_t i = 0; i < k; ++i) {
        acc = dd_add(acc, dd2{rh[i], rl[i]});
      }
      poh[r] = acc.hi;
      pol[r] = acc.lo;
    }
  });
  return {oh, ol};
}

std::tuple<Tensor, Tensor> mm_cpu(const Tensor& ah, const Tensor& al,
                                  const Tensor& bh, const Tensor& bl) {
  TORCH_CHECK(ah.dim() == 2 && bh.dim() == 2, "torch_dd: mm_dd expects 2-D operands");
  TORCH_CHECK(ah.size(1) == bh.size(0), "torch_dd: mm_dd shape mismatch");
  check_inputs({&ah, &al});
  check_inputs({&bh, &bl});
  int64_t n = ah.size(0), k = ah.size(1), m = bh.size(1);
  Tensor oh = at::empty({n, m}, ah.options());
  Tensor ol = at::empty({n, m}, ah.options());
  const double* pah = ah.const_data_ptr<double>();
  const double* pal = al.const_data_ptr<double>();
  const double* pbh = bh.const_data_ptr<double>();
  const double* pbl = bl.const_data_ptr<double>();
  double* poh = oh.mutable_data_ptr<double>();
  double* pol = ol.mutable_data_ptr<double>();
  // i-k-j loop order: the inner j loop is branch-free elementwise DD math
  // over contiguous rows, which the compiler auto-vectorizes (AVX + FMA).
  // The per-(i, j) accumulation order over kk is unchanged.
  at::parallel_for(0, n, 1, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) {
      double* oh_row = poh + i * m;
      double* ol_row = pol + i * m;
      for (int64_t j = 0; j < m; ++j) {
        oh_row[j] = 0.0;
        ol_row[j] = 0.0;
      }
      for (int64_t kk = 0; kk < k; ++kk) {
        const dd2 a{pah[i * k + kk], pal[i * k + kk]};
        const double* bh_row = pbh + kk * m;
        const double* bl_row = pbl + kk * m;
        for (int64_t j = 0; j < m; ++j) {
          dd2 r = dd_add_sloppy(dd2{oh_row[j], ol_row[j]},
                                dd_mul(a, dd2{bh_row[j], bl_row[j]}));
          oh_row[j] = r.hi;
          ol_row[j] = r.lo;
        }
      }
    }
  });
  return {oh, ol};
}

}  // namespace
}  // namespace torch_dd

TORCH_LIBRARY(torch_dd, m) {
  m.def("add_dd(Tensor ah, Tensor al, Tensor bh, Tensor bl) -> (Tensor, Tensor)");
  m.def("sub_dd(Tensor ah, Tensor al, Tensor bh, Tensor bl) -> (Tensor, Tensor)");
  m.def("mul_dd(Tensor ah, Tensor al, Tensor bh, Tensor bl) -> (Tensor, Tensor)");
  m.def("div_dd(Tensor ah, Tensor al, Tensor bh, Tensor bl) -> (Tensor, Tensor)");
  m.def("add_dd_d(Tensor ah, Tensor al, Tensor b) -> (Tensor, Tensor)");
  m.def("mul_dd_d(Tensor ah, Tensor al, Tensor b) -> (Tensor, Tensor)");
  m.def("neg_dd(Tensor ah, Tensor al) -> (Tensor, Tensor)");
  m.def("abs_dd(Tensor ah, Tensor al) -> (Tensor, Tensor)");
  m.def("sqrt_dd(Tensor ah, Tensor al) -> (Tensor, Tensor)");
  m.def("exp_dd(Tensor ah, Tensor al) -> (Tensor, Tensor)");
  m.def("log_dd(Tensor ah, Tensor al) -> (Tensor, Tensor)");
  m.def("sin_dd(Tensor ah, Tensor al) -> (Tensor, Tensor)");
  m.def("cos_dd(Tensor ah, Tensor al) -> (Tensor, Tensor)");
  m.def("tan_dd(Tensor ah, Tensor al) -> (Tensor, Tensor)");
  m.def("sinh_dd(Tensor ah, Tensor al) -> (Tensor, Tensor)");
  m.def("cosh_dd(Tensor ah, Tensor al) -> (Tensor, Tensor)");
  m.def("tanh_dd(Tensor ah, Tensor al) -> (Tensor, Tensor)");
  m.def("rsqrt_dd(Tensor ah, Tensor al) -> (Tensor, Tensor)");
  m.def("pow_dd(Tensor ah, Tensor al, Tensor bh, Tensor bl) -> (Tensor, Tensor)");
  m.def("cmp_dd(Tensor ah, Tensor al, Tensor bh, Tensor bl, int mode) -> Tensor");
  m.def("sum_dd_rows(Tensor ah, Tensor al) -> (Tensor, Tensor)");
  m.def("mm_dd(Tensor ah, Tensor al, Tensor bh, Tensor bl) -> (Tensor, Tensor)");
  // CUDA-only helpers for the Ozaki-scheme mm (see ozaki.py).
  m.def("ozaki_slice(Tensor hi, Tensor lo, Tensor e, int slices, int slice_bits) -> Tensor");
  m.def("ozaki_acc(Tensor levels, Tensor ef, int slice_bits) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(torch_dd, CPU, m) {
  m.impl("add_dd", torch_dd::binary_cpu_impl<torch_dd::AddOp>);
  m.impl("sub_dd", torch_dd::binary_cpu_impl<torch_dd::SubOp>);
  m.impl("mul_dd", torch_dd::binary_cpu_impl<torch_dd::MulOp>);
  m.impl("div_dd", torch_dd::binary_cpu_impl<torch_dd::DivLongOp>);
  m.impl("add_dd_d", torch_dd::scalar_cpu_impl<torch_dd::AddDOp>);
  m.impl("mul_dd_d", torch_dd::scalar_cpu_impl<torch_dd::MulDOp>);
  m.impl("neg_dd", torch_dd::unary_cpu_impl<torch_dd::NegOp>);
  m.impl("abs_dd", torch_dd::unary_cpu_impl<torch_dd::AbsOp>);
  m.impl("sqrt_dd", torch_dd::unary_cpu_impl<torch_dd::SqrtOp>);
  m.impl("exp_dd", torch_dd::unary_cpu_impl<torch_dd::ExpOp>);
  m.impl("log_dd", torch_dd::unary_cpu_impl<torch_dd::LogOp>);
  m.impl("sin_dd", torch_dd::unary_cpu_impl<torch_dd::SinOp>);
  m.impl("cos_dd", torch_dd::unary_cpu_impl<torch_dd::CosOp>);
  m.impl("tan_dd", torch_dd::unary_cpu_impl<torch_dd::TanOp>);
  m.impl("sinh_dd", torch_dd::unary_cpu_impl<torch_dd::SinhOp>);
  m.impl("cosh_dd", torch_dd::unary_cpu_impl<torch_dd::CoshOp>);
  m.impl("tanh_dd", torch_dd::unary_cpu_impl<torch_dd::TanhOp>);
  m.impl("rsqrt_dd", torch_dd::unary_cpu_impl<torch_dd::RsqrtOp>);
  m.impl("pow_dd", torch_dd::binary_cpu_impl<torch_dd::PowOp>);
  m.impl("cmp_dd", torch_dd::cmp_cpu);
  m.impl("sum_dd_rows", torch_dd::sum_rows_cpu);
  m.impl("mm_dd", torch_dd::mm_cpu);
}
