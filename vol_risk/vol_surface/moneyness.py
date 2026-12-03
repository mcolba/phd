from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from vol_risk.models.black76 import (
    black76_undisc_fwd_delta,
    black76_undisc_fwd_delta_to_strike,
)
from vol_risk.models.linear import LinearEquityMarket, make_simple_linear_market

MONEYNESS_REGISTRY = {}


def register_moneyness(key: str) -> callable:
    def decorator(cls: type) -> type:
        MONEYNESS_REGISTRY[key] = cls
        return cls

    return decorator


@dataclass(frozen=True)
class Moneyness(ABC):
    """Abstract base class for moneyness calculations."""

    le: LinearEquityMarket
    requires_sigma: bool = False

    @abstractmethod
    def value(self, *args, **kwargs) -> ArrayLike:
        raise NotImplementedError

    @abstractmethod
    def invert(self, *args, **kwargs) -> ArrayLike:
        raise NotImplementedError


@register_moneyness("base")
@register_moneyness("k")
@dataclass(frozen=True)
class Strike(Moneyness):
    """Strike moneyness: K."""

    def value(self, *, strike: ArrayLike, **_) -> ArrayLike:
        return strike

    def invert(self, *, moneyness: ArrayLike, **_) -> ArrayLike:
        return moneyness


@register_moneyness("ks")
@dataclass(frozen=True)
class SpotMoneyness(Moneyness):
    """Spot moneyness: K/S."""

    def value(self, *, strike: ArrayLike, **_) -> ArrayLike:
        return strike / self.le.spot

    def invert(self, *, moneyness: ArrayLike, **_) -> ArrayLike:
        return self.le.spot * moneyness


@register_moneyness("kf")
@dataclass(frozen=True)
class FwdMoneyness(Moneyness):
    """Forward moneyness: K/F."""

    def value(self, *, strike: ArrayLike, tau: ArrayLike, **_) -> ArrayLike:
        return strike / self.le.fwd(tau)

    def invert(self, *, moneyness: ArrayLike, tau: ArrayLike, **_) -> ArrayLike:
        return self.le.fwd(tau) * moneyness


@register_moneyness("lkf")
@dataclass(frozen=True)
class LogFwdMoneyness(Moneyness):
    """Log-forward moneyness: log(K/F)."""

    def value(self, *, strike: ArrayLike, tau: ArrayLike, **_) -> ArrayLike:
        return np.log(strike / self.le.fwd(tau))

    def invert(self, *, moneyness: ArrayLike, tau: ArrayLike, **_) -> ArrayLike:
        return self.le.fwd(tau) * np.exp(moneyness)


@register_moneyness("lkft")
@dataclass(frozen=True)
class TauScaledLogFwdMoneyness(Moneyness):
    """Standardized log-forward moneyness: log(K/F) / sqrt(tau)."""

    def value(self, *, strike: ArrayLike, tau: ArrayLike, **_) -> ArrayLike:
        scaling = 1 / np.sqrt(tau)
        return np.log(strike / self.le.fwd(tau)) * scaling

    def invert(self, *, moneyness: ArrayLike, tau: ArrayLike, **_) -> ArrayLike:
        scaling = 1 / np.sqrt(tau)
        return np.exp(moneyness / scaling) * self.le.fwd(tau)


@register_moneyness("slkf")
@dataclass(frozen=True)
class StdLogFwdMoneyness(Moneyness):
    """Standardized log-forward moneyness: log(K/F) / (sqrt(tau) * sigma)."""

    requires_sigma: bool = True

    def value(self, *, strike: ArrayLike, tau: ArrayLike, sigma: ArrayLike, **_) -> ArrayLike:
        scaling = 1 / (np.sqrt(tau) * sigma)
        return np.log(strike / self.le.fwd(tau)) * scaling

    def invert(self, *, moneyness: ArrayLike, tau: ArrayLike, sigma: ArrayLike, **_) -> ArrayLike:
        scaling = 1 / (np.sqrt(tau) * sigma)
        return np.exp(moneyness / scaling) * self.le.fwd(tau)


@register_moneyness("delta")
@dataclass(frozen=True)
class DeltaMoneyness(Moneyness):
    """Forward delta moneyness: delta(K, tau, sigma)."""

    requires_sigma: bool = True

    def value(self, *, strike: ArrayLike, tau: ArrayLike, sigma: ArrayLike, **_) -> ArrayLike:
        return black76_undisc_fwd_delta(
            fwd=self.le.fwd(tau),
            strike=strike,
            tau=tau,
            sigma=sigma,
            is_call=True,
        )

    def invert(self, *, moneyness: ArrayLike, tau: ArrayLike, sigma: ArrayLike, **_) -> ArrayLike:
        return black76_undisc_fwd_delta_to_strike(
            delta=moneyness,
            fwd=self.le.fwd(tau),
            tau=tau,
            sigma=sigma,
            is_call=True,
        )


@dataclass(frozen=True, slots=True)
class MoneynessGrid:
    """Rectangular ``(moneyness, tau)`` output grid in a registered moneyness convention.

    Sigma-dependent conventions (``slkf``, ``delta``) use a fixed reference volatility,
    either a scalar or one value per maturity, so strikes do not depend on model IVs.

    Attributes:
        moneyness: Strictly increasing or arbitrary finite coordinate values.
        taus: Positive maturities in years.
        moneyness_type: Key in ``MONEYNESS_REGISTRY``.
        sigma: Reference volatility for sigma-dependent conventions, otherwise ``None``.
    """

    moneyness: tuple[float, ...]
    taus: tuple[float, ...]
    moneyness_type: str = "ks"
    sigma: float | tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if self.moneyness_type not in MONEYNESS_REGISTRY:
            msg = f"Unknown moneyness_type {self.moneyness_type!r}; choose from {sorted(MONEYNESS_REGISTRY)}."
            raise ValueError(msg)
        money = np.asarray(self.moneyness, dtype=float)
        taus = np.asarray(self.taus, dtype=float)
        if money.ndim != 1 or money.size == 0 or not np.all(np.isfinite(money)):
            msg = "moneyness must be a non-empty one-dimensional grid of finite values."
            raise ValueError(msg)
        if taus.ndim != 1 or taus.size == 0 or not np.all(np.isfinite(taus)) or np.any(taus <= 0.0):
            msg = "taus must be a non-empty one-dimensional grid of finite positive values."
            raise ValueError(msg)
        if self.moneyness_type in ("base", "k", "ks", "kf") and np.any(money <= 0.0):
            msg = f"{self.moneyness_type!r} moneyness values must be strictly positive."
            raise ValueError(msg)
        if self.moneyness_type == "delta" and np.any((money <= 0.0) | (money >= 1.0)):
            msg = "Call delta moneyness values must lie strictly between zero and one."
            raise ValueError(msg)
        requires_sigma = bool(getattr(MONEYNESS_REGISTRY[self.moneyness_type], "requires_sigma", False))
        if self.sigma is None:
            if requires_sigma:
                msg = f"sigma is required for moneyness_type={self.moneyness_type!r}."
                raise ValueError(msg)
            return
        sigma = np.asarray(self.sigma, dtype=float)
        if sigma.ndim != 0 and sigma.shape != taus.shape:
            msg = "sigma must be a scalar or one value per maturity."
            raise ValueError(msg)
        if not np.all(np.isfinite(sigma)) or np.any(sigma <= 0.0):
            msg = "sigma must contain finite, strictly positive reference volatilities."
            raise ValueError(msg)

    @property
    def shape(self) -> tuple[int, int]:
        """Return ``(n_taus, n_moneyness)``."""
        return len(self.taus), len(self.moneyness)

    def _converter(self, lin_mkt: LinearEquityMarket | None) -> Moneyness:
        if lin_mkt is None:
            lin_mkt = make_simple_linear_market()
        if not isinstance(lin_mkt, LinearEquityMarket):
            msg = "lin_mkt must be a LinearEquityMarket instance."
            raise TypeError(msg)
        if not np.isfinite(lin_mkt.spot) or lin_mkt.spot <= 0.0:
            msg = "lin_mkt.spot must be finite and positive."
            raise ValueError(msg)
        return MONEYNESS_REGISTRY[self.moneyness_type](le=lin_mkt)

    def _sigma_column(self) -> np.ndarray | None:
        if self.sigma is None:
            return None
        return np.broadcast_to(np.asarray(self.sigma, dtype=float), (len(self.taus),))[:, None]

    def strikes(self, lin_mkt: LinearEquityMarket | None = None) -> np.ndarray:
        """Return strikes using ``lin_mkt`` or the default zero-rate/yield market."""
        converter = self._converter(lin_mkt)
        taus = np.asarray(self.taus, dtype=float)[:, None]
        money = np.asarray(self.moneyness, dtype=float)[None, :]
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            strikes = converter.invert(moneyness=money, tau=taus, sigma=self._sigma_column())
        strikes = np.asarray(np.broadcast_to(strikes, self.shape), dtype=float)
        if not np.all(np.isfinite(strikes)) or np.any(strikes <= 0.0):
            msg = "Output strikes must be finite and positive; check the moneyness grid, maturities and market."
            raise ValueError(msg)
        return strikes

    def atm(self, lin_mkt: LinearEquityMarket | None = None) -> np.ndarray:
        """Return forward-ATM coordinates using ``lin_mkt`` or the default market."""
        converter = self._converter(lin_mkt)
        taus = np.asarray(self.taus, dtype=float)
        sigma = self._sigma_column()
        with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
            atm = converter.value(strike=converter.le.fwd(taus), tau=taus, sigma=None if sigma is None else sigma[:, 0])
        atm = np.asarray(np.broadcast_to(atm, taus.shape), dtype=float)
        if not np.all(np.isfinite(atm)):
            msg = "Forward-ATM coordinates must be finite; check the maturities, market and reference volatility."
            raise ValueError(msg)
        return atm
