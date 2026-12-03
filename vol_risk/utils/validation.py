"""Shared boundary validators for public API inputs."""

from __future__ import annotations

from typing import TYPE_CHECKING, TypeAlias

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

FloatArray: TypeAlias = NDArray[np.float64]


def finite_array(value: ArrayLike, name: str) -> FloatArray:
    """Convert to a finite float64 array without silently discarding imaginary parts."""
    try:
        array = np.asarray(value)
    except (TypeError, ValueError) as exc:
        msg = f"{name} must be a real numeric array."
        raise ValueError(msg) from exc
    if np.iscomplexobj(array):
        msg = f"{name} must contain real values."
        raise TypeError(msg)
    try:
        array = np.asarray(array, dtype=float)
    except (TypeError, ValueError) as exc:
        msg = f"{name} must be a real numeric array."
        raise ValueError(msg) from exc
    if not np.all(np.isfinite(array)):
        msg = f"{name} must contain finite values."
        raise ValueError(msg)
    return array


def positive_int(value: object, name: str) -> int:
    """Require a non-boolean integer >= 1 and return it as a Python int."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        msg = f"{name} must be a positive integer."
        raise ValueError(msg)
    return int(value)


def non_negative_int(value: object, name: str) -> int:
    """Require a non-boolean integer >= 0 and return it as a Python int."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
        msg = f"{name} must be a non-negative integer."
        raise ValueError(msg)
    return int(value)
