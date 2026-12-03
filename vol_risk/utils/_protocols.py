"""Shared array, interpolation and calendar contracts."""

import datetime as dt
from collections.abc import Callable
from typing import Protocol, runtime_checkable

import jax.numpy as jnp
import numpy as np

Array = np.ndarray | jnp.ndarray


@runtime_checkable
class Interpolator(Protocol):
    """Protocol for IVS interpolation."""

    def __call__(self, x: Array, xp: Array, fp: Array, *args, **kwargs) -> Array: ...


Curve = tuple[Array, Interpolator]


@runtime_checkable
class DayCountCalendar(Protocol):
    """Protocol for computing year-fraction between two dates."""

    def year_fraction(self, start: dt.datetime | np.ndarray, end: dt.datetime | np.ndarray) -> float | np.ndarray:
        raise NotImplementedError


Transform = tuple[
    Callable[[float], float],  # constrain   (flat → readable)
    Callable[[float], float],  # unconstrain (readable → flat)
]
