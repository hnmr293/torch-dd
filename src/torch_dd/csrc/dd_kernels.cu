// CUDA implementations for torch_dd native ops.
//
// Compiled with --fmad=false: automatic mul+add contraction is disabled so
// the EFT expression order is preserved; the explicit fma() calls in
// dd_math.h are unaffected by this flag.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>

#include <algorithm>
#include <tuple>

#include "dd_math.h"

namespace torch_dd {
namespace {

using at::Tensor;

constexpr int kThreads = 256;

int blocks_for(int64_t n) {
  return static_cast<int>(std::min<int64_t>((n + kThreads - 1) / kThreads, 65535));
}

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
__global__ void binary_kernel(const double* ah, const double* al, const double* bh,
                              const double* bl, double* oh, double* ol, int64_t n) {
  Op op;
  int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += stride) {
    dd2 r = op(dd2{ah[i], al[i]}, dd2{bh[i], bl[i]});
    oh[i] = r.hi;
    ol[i] = r.lo;
  }
}

template <typename Op>
__global__ void unary_kernel(const double* ah, const double* al, double* oh,
                             double* ol, int64_t n) {
  Op op;
  int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += stride) {
    dd2 r = op(dd2{ah[i], al[i]});
    oh[i] = r.hi;
    ol[i] = r.lo;
  }
}

template <typename Op>
__global__ void scalar_kernel(const double* ah, const double* al, const double* b,
                              double* oh, double* ol, int64_t n) {
  Op op;
  int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += stride) {
    dd2 r = op(dd2{ah[i], al[i]}, b[i]);
    oh[i] = r.hi;
    ol[i] = r.lo;
  }
}

__global__ void cmp_kernel(const double* ah, const double* al, const double* bh,
                           const double* bl, bool* out, int64_t mode, int64_t n) {
  int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += stride) {
    out[i] = dd_cmp(dd2{ah[i], al[i]}, dd2{bh[i], bl[i]}, mode);
  }
}

// One block per row: each thread accumulates a strided slice sequentially,
// then the block combines the partials with a shared-memory pairwise tree.
__global__ void sum_rows_kernel(const double* ah, const double* al, double* oh,
                                double* ol, int64_t k) {
  __shared__ double shi[kThreads];
  __shared__ double slo[kThreads];
  int64_t row = blockIdx.x;
  const double* rh = ah + row * k;
  const double* rl = al + row * k;
  dd2 acc{0.0, 0.0};
  for (int64_t i = threadIdx.x; i < k; i += blockDim.x) {
    acc = dd_add(acc, dd2{rh[i], rl[i]});
  }
  shi[threadIdx.x] = acc.hi;
  slo[threadIdx.x] = acc.lo;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      dd2 r = dd_add(dd2{shi[threadIdx.x], slo[threadIdx.x]},
                     dd2{shi[threadIdx.x + s], slo[threadIdx.x + s]});
      shi[threadIdx.x] = r.hi;
      slo[threadIdx.x] = r.lo;
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    oh[row] = shi[0];
    ol[row] = slo[0];
  }
}

// Tiled matmul: 32x32 output tile per block, 16x16 threads computing 2x2
// outputs each, with shared-memory staging of A and B tiles. Out-of-range
// tile slots are zero-padded, which is an exact no-op for the DD
// accumulation. Each K partition processes ascending tiles and terms; split
// partials are combined in ascending partition order below.
constexpr int kTileDim = 32;
constexpr int kTileK = 16;
constexpr int kSplitKMin = 512;
constexpr int kMaxSplitK = 8;
constexpr int kSplitKTargetBlocks = 128;

__global__ void mm_tiled_kernel(const double* ah, const double* al,
                                const double* bh, const double* bl, double* oh,
                                double* ol, int64_t n, int64_t k, int64_t m) {
  __shared__ double as_hi[kTileDim][kTileK];
  __shared__ double as_lo[kTileDim][kTileK];
  __shared__ double bs_hi[kTileK][kTileDim];
  __shared__ double bs_lo[kTileK][kTileDim];

  const int64_t row0 = static_cast<int64_t>(blockIdx.y) * kTileDim;
  const int64_t col0 = static_cast<int64_t>(blockIdx.x) * kTileDim;
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int r_base = threadIdx.y * 2;
  const int c_base = threadIdx.x * 2;
  const int64_t k_tiles = (k + kTileK - 1) / kTileK;
  const int64_t tiles_per_split =
      (k_tiles + static_cast<int64_t>(gridDim.z) - 1) / gridDim.z;
  const int64_t first_tile = static_cast<int64_t>(blockIdx.z) * tiles_per_split;
  const int64_t last_tile = min(k_tiles, first_tile + tiles_per_split);

  dd2 acc[2][2] = {};
  for (int64_t tile = first_tile; tile < last_tile; ++tile) {
    int64_t kk0 = tile * kTileK;
    for (int idx = tid; idx < kTileDim * kTileK; idx += kTileDim * kTileDim / 4) {
      int r = idx / kTileK;
      int c = idx % kTileK;
      int64_t gi = row0 + r;
      int64_t gk = kk0 + c;
      bool ok = gi < n && gk < k;
      as_hi[r][c] = ok ? ah[gi * k + gk] : 0.0;
      as_lo[r][c] = ok ? al[gi * k + gk] : 0.0;
    }
    for (int idx = tid; idx < kTileK * kTileDim; idx += kTileDim * kTileDim / 4) {
      int r = idx / kTileDim;
      int c = idx % kTileDim;
      int64_t gk = kk0 + r;
      int64_t gj = col0 + c;
      bool ok = gk < k && gj < m;
      bs_hi[r][c] = ok ? bh[gk * m + gj] : 0.0;
      bs_lo[r][c] = ok ? bl[gk * m + gj] : 0.0;
    }
    __syncthreads();
    for (int kk = 0; kk < kTileK; ++kk) {
      const dd2 a0{as_hi[r_base][kk], as_lo[r_base][kk]};
      const dd2 a1{as_hi[r_base + 1][kk], as_lo[r_base + 1][kk]};
      const dd2 b0{bs_hi[kk][c_base], bs_lo[kk][c_base]};
      const dd2 b1{bs_hi[kk][c_base + 1], bs_lo[kk][c_base + 1]};
      acc[0][0] = dd_add_sloppy(acc[0][0], dd_mul(a0, b0));
      acc[0][1] = dd_add_sloppy(acc[0][1], dd_mul(a0, b1));
      acc[1][0] = dd_add_sloppy(acc[1][0], dd_mul(a1, b0));
      acc[1][1] = dd_add_sloppy(acc[1][1], dd_mul(a1, b1));
    }
    __syncthreads();
  }
  for (int ri = 0; ri < 2; ++ri) {
    for (int cj = 0; cj < 2; ++cj) {
      int64_t gi = row0 + r_base + ri;
      int64_t gj = col0 + c_base + cj;
      if (gi < n && gj < m) {
        int64_t offset = static_cast<int64_t>(blockIdx.z) * n * m + gi * m + gj;
        oh[offset] = acc[ri][cj].hi;
        ol[offset] = acc[ri][cj].lo;
      }
    }
  }
}

// Combine contiguous K-partials in a fixed order. Accurate DD addition keeps
// the extra split reductions well inside the matrix-product error contract.
__global__ void mm_split_k_reduce_kernel(const double* partial_hi,
                                         const double* partial_lo, double* oh,
                                         double* ol, int64_t elements,
                                         int splits) {
  int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x;
       i < elements; i += stride) {
    dd2 acc{partial_hi[i], partial_lo[i]};
    for (int split = 1; split < splits; ++split) {
      int64_t offset = static_cast<int64_t>(split) * elements + i;
      acc = dd_add(acc, dd2{partial_hi[offset], partial_lo[offset]});
    }
    oh[i] = acc.hi;
    ol[i] = acc.lo;
  }
}

int split_k_factor(int64_t n, int64_t k, int64_t m) {
  if (k < kSplitKMin) {
    return 1;
  }
  int64_t output_blocks = ((n + kTileDim - 1) / kTileDim) *
                          ((m + kTileDim - 1) / kTileDim);
  int64_t k_tiles = (k + kTileK - 1) / kTileK;
  int splits = 1;
  while (splits < kMaxSplitK && splits * 2 <= k_tiles &&
         output_blocks * splits < kSplitKTargetBlocks) {
    splits *= 2;
  }
  return splits;
}

// Extract signed (2**slice_bits/2)-bounded digits of hi+lo scaled by 2**-e.
// One thread per element; all extraction steps are exact DD operations.
__global__ void ozaki_slice_kernel(const double* hi, const double* lo,
                                   const int* e, int8_t* out, int64_t n,
                                   int64_t slices, double step) {
  int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += stride) {
    dd2 r{ldexp(hi[i], -e[i]), ldexp(lo[i], -e[i])};
    for (int64_t t = 0; t < slices; ++t) {
      r.hi *= step;
      r.lo *= step;
      double c = nearbyint(r.hi);
      out[t * n + i] = static_cast<int8_t>(c);
      r = dd_add_d(r, -c);
    }
  }
}

// Accumulate the per-level sums into a DD result, smallest level first.
// levels is (num_levels, n) row-major; the ldexp weight equals the exact
// two-step power-of-two scaling of the python fallback.
__global__ void ozaki_acc_kernel(const double* levels, const int* ef, double* oh,
                                 double* ol, int64_t n, int64_t num_levels,
                                 int64_t slice_bits) {
  int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += stride) {
    dd2 acc{0.0, 0.0};
    for (int64_t l = num_levels - 1; l >= 0; --l) {
      int exp2w = ef[i] - static_cast<int>(slice_bits * (l + 2));
      acc = dd_add_d(acc, ldexp(levels[l * n + i], exp2w));
    }
    oh[i] = acc.hi;
    ol[i] = acc.lo;
  }
}

Tensor ozaki_slice_cuda(const Tensor& hi, const Tensor& lo, const Tensor& e,
                        int64_t slices, int64_t slice_bits) {
  check_inputs({&hi, &lo});
  TORCH_CHECK(e.scalar_type() == at::kInt && e.is_contiguous() &&
                  e.numel() == hi.numel(),
              "torch_dd: ozaki_slice expects a contiguous int32 exponent tensor");
  int64_t n = hi.numel();
  Tensor out = at::empty({slices, n}, hi.options().dtype(at::kChar));
  if (n > 0) {
    ozaki_slice_kernel<<<blocks_for(n), kThreads, 0,
                         at::cuda::getCurrentCUDAStream()>>>(
        hi.const_data_ptr<double>(), lo.const_data_ptr<double>(),
        e.const_data_ptr<int>(), out.mutable_data_ptr<int8_t>(), n, slices,
        static_cast<double>(1LL << slice_bits));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return out;
}

std::tuple<Tensor, Tensor> ozaki_acc_cuda(const Tensor& levels, const Tensor& ef,
                                          int64_t slice_bits) {
  TORCH_CHECK(levels.scalar_type() == at::kDouble && levels.is_contiguous() &&
                  levels.dim() == 2,
              "torch_dd: ozaki_acc expects a contiguous (levels, n) float64 tensor");
  TORCH_CHECK(ef.scalar_type() == at::kInt && ef.is_contiguous() &&
                  ef.numel() == levels.size(1),
              "torch_dd: ozaki_acc expects a contiguous int32 exponent tensor");
  int64_t n = levels.size(1);
  Tensor oh = at::empty({n}, levels.options());
  Tensor ol = at::empty({n}, levels.options());
  if (n > 0) {
    ozaki_acc_kernel<<<blocks_for(n), kThreads, 0,
                       at::cuda::getCurrentCUDAStream()>>>(
        levels.const_data_ptr<double>(), ef.const_data_ptr<int>(),
        oh.mutable_data_ptr<double>(), ol.mutable_data_ptr<double>(), n,
        levels.size(0), slice_bits);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {oh, ol};
}

template <typename Op>
std::tuple<Tensor, Tensor> binary_cuda_impl(const Tensor& ah, const Tensor& al,
                                            const Tensor& bh, const Tensor& bl) {
  check_inputs({&ah, &al, &bh, &bl});
  Tensor oh = at::empty_like(ah);
  Tensor ol = at::empty_like(ah);
  int64_t n = ah.numel();
  if (n > 0) {
    binary_kernel<Op><<<blocks_for(n), kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
        ah.const_data_ptr<double>(), al.const_data_ptr<double>(),
        bh.const_data_ptr<double>(), bl.const_data_ptr<double>(),
        oh.mutable_data_ptr<double>(), ol.mutable_data_ptr<double>(), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {oh, ol};
}

template <typename Op>
std::tuple<Tensor, Tensor> unary_cuda_impl(const Tensor& ah, const Tensor& al) {
  check_inputs({&ah, &al});
  Tensor oh = at::empty_like(ah);
  Tensor ol = at::empty_like(ah);
  int64_t n = ah.numel();
  if (n > 0) {
    unary_kernel<Op><<<blocks_for(n), kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
        ah.const_data_ptr<double>(), al.const_data_ptr<double>(),
        oh.mutable_data_ptr<double>(), ol.mutable_data_ptr<double>(), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {oh, ol};
}

template <typename Op>
std::tuple<Tensor, Tensor> scalar_cuda_impl(const Tensor& ah, const Tensor& al,
                                            const Tensor& b) {
  check_inputs({&ah, &al, &b});
  Tensor oh = at::empty_like(ah);
  Tensor ol = at::empty_like(ah);
  int64_t n = ah.numel();
  if (n > 0) {
    scalar_kernel<Op><<<blocks_for(n), kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
        ah.const_data_ptr<double>(), al.const_data_ptr<double>(),
        b.const_data_ptr<double>(), oh.mutable_data_ptr<double>(),
        ol.mutable_data_ptr<double>(), n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {oh, ol};
}

Tensor cmp_cuda(const Tensor& ah, const Tensor& al, const Tensor& bh,
                const Tensor& bl, int64_t mode) {
  check_inputs({&ah, &al, &bh, &bl});
  Tensor out = at::empty_like(ah, ah.options().dtype(at::kBool));
  int64_t n = ah.numel();
  if (n > 0) {
    cmp_kernel<<<blocks_for(n), kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
        ah.const_data_ptr<double>(), al.const_data_ptr<double>(),
        bh.const_data_ptr<double>(), bl.const_data_ptr<double>(),
        out.mutable_data_ptr<bool>(), mode, n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return out;
}

std::tuple<Tensor, Tensor> sum_rows_cuda(const Tensor& ah, const Tensor& al) {
  check_inputs({&ah, &al});
  TORCH_CHECK(ah.dim() == 2, "torch_dd: sum_dd_rows expects a 2-D input");
  int64_t rows = ah.size(0);
  int64_t k = ah.size(1);
  Tensor oh = at::empty({rows}, ah.options());
  Tensor ol = at::empty({rows}, ah.options());
  if (rows > 0) {
    sum_rows_kernel<<<static_cast<int>(rows), kThreads, 0,
                      at::cuda::getCurrentCUDAStream()>>>(
        ah.const_data_ptr<double>(), al.const_data_ptr<double>(),
        oh.mutable_data_ptr<double>(), ol.mutable_data_ptr<double>(), k);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {oh, ol};
}

std::tuple<Tensor, Tensor> mm_cuda(const Tensor& ah, const Tensor& al,
                                   const Tensor& bh, const Tensor& bl) {
  TORCH_CHECK(ah.dim() == 2 && bh.dim() == 2, "torch_dd: mm_dd expects 2-D operands");
  TORCH_CHECK(ah.size(1) == bh.size(0), "torch_dd: mm_dd shape mismatch");
  check_inputs({&ah, &al});
  check_inputs({&bh, &bl});
  int64_t n = ah.size(0), k = ah.size(1), m = bh.size(1);
  Tensor oh = at::empty({n, m}, ah.options());
  Tensor ol = at::empty({n, m}, ah.options());
  if (n * m > 0) {
    int splits = split_k_factor(n, k, m);
    Tensor partial_hi = splits == 1 ? oh : at::empty({splits, n, m}, ah.options());
    Tensor partial_lo = splits == 1 ? ol : at::empty({splits, n, m}, ah.options());
    dim3 block(kTileDim / 2, kTileDim / 2);
    dim3 grid((m + kTileDim - 1) / kTileDim,
              (n + kTileDim - 1) / kTileDim, splits);
    mm_tiled_kernel<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
        ah.const_data_ptr<double>(), al.const_data_ptr<double>(),
        bh.const_data_ptr<double>(), bl.const_data_ptr<double>(),
        partial_hi.mutable_data_ptr<double>(), partial_lo.mutable_data_ptr<double>(),
        n, k, m);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (splits > 1) {
      mm_split_k_reduce_kernel<<<blocks_for(n * m), kThreads, 0,
                                 at::cuda::getCurrentCUDAStream()>>>(
          partial_hi.const_data_ptr<double>(), partial_lo.const_data_ptr<double>(),
          oh.mutable_data_ptr<double>(), ol.mutable_data_ptr<double>(), n * m,
          splits);
      C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
  }
  return {oh, ol};
}

}  // namespace
}  // namespace torch_dd

TORCH_LIBRARY_IMPL(torch_dd, CUDA, m) {
  m.impl("add_dd", torch_dd::binary_cuda_impl<torch_dd::AddOp>);
  m.impl("sub_dd", torch_dd::binary_cuda_impl<torch_dd::SubOp>);
  m.impl("mul_dd", torch_dd::binary_cuda_impl<torch_dd::MulOp>);
  m.impl("div_dd", torch_dd::binary_cuda_impl<torch_dd::DivOp>);
  m.impl("add_dd_d", torch_dd::scalar_cuda_impl<torch_dd::AddDOp>);
  m.impl("mul_dd_d", torch_dd::scalar_cuda_impl<torch_dd::MulDOp>);
  m.impl("neg_dd", torch_dd::unary_cuda_impl<torch_dd::NegOp>);
  m.impl("abs_dd", torch_dd::unary_cuda_impl<torch_dd::AbsOp>);
  m.impl("sqrt_dd", torch_dd::unary_cuda_impl<torch_dd::SqrtOp>);
  m.impl("exp_dd", torch_dd::unary_cuda_impl<torch_dd::ExpOp>);
  m.impl("log_dd", torch_dd::unary_cuda_impl<torch_dd::LogOp>);
  m.impl("sin_dd", torch_dd::unary_cuda_impl<torch_dd::SinOp>);
  m.impl("cos_dd", torch_dd::unary_cuda_impl<torch_dd::CosOp>);
  m.impl("tan_dd", torch_dd::unary_cuda_impl<torch_dd::TanOp>);
  m.impl("sinh_dd", torch_dd::unary_cuda_impl<torch_dd::SinhOp>);
  m.impl("cosh_dd", torch_dd::unary_cuda_impl<torch_dd::CoshOp>);
  m.impl("tanh_dd", torch_dd::unary_cuda_impl<torch_dd::TanhOp>);
  m.impl("rsqrt_dd", torch_dd::unary_cuda_impl<torch_dd::RsqrtOp>);
  m.impl("pow_dd", torch_dd::binary_cuda_impl<torch_dd::PowOp>);
  m.impl("cmp_dd", torch_dd::cmp_cuda);
  m.impl("sum_dd_rows", torch_dd::sum_rows_cuda);
  m.impl("mm_dd", torch_dd::mm_cuda);
  m.impl("ozaki_slice", torch_dd::ozaki_slice_cuda);
  m.impl("ozaki_acc", torch_dd::ozaki_acc_cuda);
}
