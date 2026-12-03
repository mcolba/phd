"""Model parameter and valuation contracts."""

from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from vol_risk.utils._protocols import Array
from vol_risk.vol_surface._protocols import VolInterpolator, VolSurface


@dataclass(frozen=True, slots=True)
class ModelParams(Mapping[str, Any]):
    """Base class for model parameters."""

    def __iter__(self) -> Iterator[str]:
        return iter(self.__dataclass_fields__)

    def __len__(self) -> int:
        return len(self.__dataclass_fields__)

    def __getitem__(self, key: str) -> Any:
        try:
            return getattr(self, key)
        except AttributeError:
            raise KeyError(key) from None


class ValuationModel(ABC):
    """Valuation model.

    Can be used both for interpolation and valuation of vanillas.
    """

    params: Array

    @abstractmethod
    def __call__(self, t, k) -> Array:
        """Thanks to this we can use an option pricer as interpolator."""

    @abstractmethod
    def value(self):
        """Value of put and cal options."""
        ...

    @abstractmethod
    def make_vol_interpolator(self) -> VolInterpolator:
        """Returns an VolInterpolator protocol that can be used to construct a VolSurface."""
        ...

    @abstractmethod
    def make_surface(self, t: Array, k: Array) -> VolSurface: ...
