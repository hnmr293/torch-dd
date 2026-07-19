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
    mul,
    mul_d,
    ne,
    neg,
    sub,
    to_tensor,
)
from .eft import quick_two_sum, split, two_prod, two_sum

__all__ = [
    "DD",
    "abs",
    "add",
    "add_d",
    "div",
    "eq",
    "from_hilo",
    "from_tensor",
    "ge",
    "gt",
    "le",
    "lt",
    "mul",
    "mul_d",
    "ne",
    "neg",
    "quick_two_sum",
    "split",
    "sub",
    "to_tensor",
    "two_prod",
    "two_sum",
]
