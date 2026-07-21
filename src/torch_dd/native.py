"""Loader and switch for the native (C++/CUDA) backend.

The extension is JIT-compiled on first use via torch.utils.cpp_extension
and cached under ~/.cache/torch_extensions. If the toolchain is missing or
the build fails, the library silently falls back to the pure-torch
implementation; the failure is kept in ``load_error()`` for inspection.
"""

import glob
import os
from pathlib import Path

import torch

_loaded = False
_load_error: Exception | None = None
_enabled = True


def _cuda_home_matching_torch() -> str | None:
    """Pick a /usr/local/cuda-* install whose major matches torch's CUDA."""
    if torch.version.cuda is None:
        return None
    major = torch.version.cuda.split(".")[0]
    candidates = sorted(glob.glob(f"/usr/local/cuda-{major}*"))
    with_nvcc = [
        c for c in candidates if os.path.exists(os.path.join(c, "bin", "nvcc"))
    ]
    return with_nvcc[-1] if with_nvcc else None


def _load() -> bool:
    global _loaded, _load_error
    if _loaded or _load_error is not None:
        return _loaded
    if "CUDA_HOME" not in os.environ:
        home = _cuda_home_matching_torch()
        if home is not None:
            os.environ["CUDA_HOME"] = home
    try:
        from torch.utils.cpp_extension import load

        src = Path(__file__).resolve().parent / "csrc"
        sources = [str(src / "dd_ops.cpp")]
        if torch.cuda.is_available():
            sources.append(str(src / "dd_kernels.cu"))
        load(
            name="torch_dd_native",
            sources=sources,
            extra_cflags=["-O3", "-march=native", "-ffp-contract=off"],
            # -ccbin=g++: nvcc defaults to `gcc` as the host compiler, which
            # on this kind of setup may be a PPA gcc without its C++ backend.
            extra_cuda_cflags=["-O3", "--fmad=false", "-ccbin=g++"],
            is_python_module=False,
            verbose=False,
        )
        _register_fakes()
        _loaded = True
    except Exception as e:  # noqa: BLE001 - any build failure means fallback
        _load_error = e
    return _loaded


def is_available() -> bool:
    """True if the native extension is built and registered."""
    return _load()


def load_error() -> Exception | None:
    """The build failure that disabled the native backend, if any."""
    return _load_error


def enable(flag: bool) -> None:
    """Turn the native backend on/off (falls back to the pure-torch path)."""
    global _enabled
    _enabled = flag


def is_enabled() -> bool:
    return _enabled and is_available()


def _register_fakes() -> None:
    """Meta implementations so the ops are traceable under torch.compile."""

    def pair(ah, al, *args, **kwargs):
        return torch.empty_like(ah), torch.empty_like(al)

    for name in (
        "add_dd",
        "sub_dd",
        "mul_dd",
        "div_dd",
        "add_dd_d",
        "mul_dd_d",
        "neg_dd",
        "abs_dd",
        "sqrt_dd",
        "exp_dd",
        "log_dd",
        "sin_dd",
        "cos_dd",
        "tan_dd",
        "sinh_dd",
        "cosh_dd",
        "tanh_dd",
        "rsqrt_dd",
        "pow_dd",
    ):
        torch.library.register_fake(f"torch_dd::{name}")(pair)

    @torch.library.register_fake("torch_dd::cmp_dd")
    def _(ah, al, bh, bl, mode):
        return torch.empty_like(ah, dtype=torch.bool)

    @torch.library.register_fake("torch_dd::sum_dd_rows")
    def _(ah, al):
        return ah.new_empty((ah.size(0),)), ah.new_empty((ah.size(0),))

    @torch.library.register_fake("torch_dd::mm_dd")
    def _(ah, al, bh, bl):
        shape = (ah.size(0), bh.size(1))
        return ah.new_empty(shape), ah.new_empty(shape)

    @torch.library.register_fake("torch_dd::ozaki_slice")
    def _(hi, lo, e, slices, slice_bits):
        return hi.new_empty((slices, hi.numel()), dtype=torch.int8)

    @torch.library.register_fake("torch_dd::ozaki_acc")
    def _(levels, ef, slice_bits):
        n = levels.size(1)
        return levels.new_empty((n,)), levels.new_empty((n,))
