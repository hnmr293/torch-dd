"""torch-dd: double-double (emulated quad precision) arithmetic for PyTorch."""

from .core import (
    DD,
    abs,  # noqa: A004
    add,
    add_d,
    div,
    eq,
    from_hilo,
    from_tensor,
    ge,
    gt,
    le,
    lt,
    mm,
    mul,
    mul_d,
    ne,
    neg,
    sqrt,
    sub,
    sum,  # noqa: A004
    to_tensor,
)
from .eft import quick_two_sum, split, two_prod, two_sum
from .tensor import DDTensor, ddtensor

__all__ = [
    "DD",
    "DDTensor",
    "abs",
    "add",
    "add_d",
    "ddtensor",
    "div",
    "eq",
    "from_hilo",
    "from_tensor",
    "ge",
    "gt",
    "le",
    "lt",
    "mm",
    "mul",
    "mul_d",
    "ne",
    "neg",
    "quick_two_sum",
    "split",
    "sqrt",
    "sub",
    "sum",
    "to_tensor",
    "two_prod",
    "two_sum",
]
