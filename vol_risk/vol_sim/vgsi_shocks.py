"""VGSI-specific residual dependence configuration and shock composition."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real
from typing import TYPE_CHECKING, Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy.stats import invgauss

from vol_risk.utils.validation import finite_array, positive_int

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from vol_risk.vol_sim.var import VAR, VARParams

FloatArray: TypeAlias = NDArray[np.float64]

ResidualDistribution = Literal["gaussian", "shared_nig"]
_N_FACTOR_STATE = 4


@dataclass(frozen=True, slots=True)
class ResidualDependenceConfig:
    """Cross-sectional dependence settings for residual ``v0`` innovations."""

    distribution: ResidualDistribution = "gaussian"
    inverse_gaussian_shape: float = 8.0

    def __post_init__(self) -> None:
        if not isinstance(self.distribution, str):
            msg = "distribution must be 'gaussian' or 'shared_nig'."
            raise TypeError(msg)
        if self.distribution not in ("gaussian", "shared_nig"):
            msg = "distribution must be 'gaussian' or 'shared_nig'."
            raise ValueError(msg)
        shape = self.inverse_gaussian_shape
        if isinstance(shape, (bool, np.bool_)) or not isinstance(shape, Real):
            msg = "inverse_gaussian_shape must be a finite positive number."
            raise TypeError(msg)
        shape_float = float(shape)
        if not np.isfinite(shape_float) or shape_float <= 0.0:
            msg = "inverse_gaussian_shape must be finite and positive."
            raise ValueError(msg)
        object.__setattr__(self, "inverse_gaussian_shape", shape_float)


@dataclass(frozen=True, slots=True)
class MarketShockDraw:
    """State/return shocks together with the iid drivers used to construct them."""

    state_innovations: FloatArray
    return_shocks: FloatArray
    gaussian_iid: FloatArray
    shared_nig_uniform: FloatArray | None


def apply_residual_v0_scale(innovations: ArrayLike, scales: ArrayLike, n_names: int) -> FloatArray:
    """Multiply each row's residual ``v0`` innovations by one shared scale."""
    positive_int(n_names, "n_names")
    innovations_arr = finite_array(innovations, "innovations")
    if innovations_arr.ndim != 2 or innovations_arr.shape[1] != _N_FACTOR_STATE * (1 + n_names):
        msg = f"innovations must have shape (n_paths, {_N_FACTOR_STATE * (1 + n_names)})."
        raise ValueError(msg)
    scales_arr = finite_array(scales, "scales")
    if scales_arr.shape != (innovations_arr.shape[0],):
        msg = "scales must contain one value per innovation row."
        raise ValueError(msg)
    if np.any(scales_arr < 0.0):
        msg = "scales must be non-negative."
        raise ValueError(msg)
    result = innovations_arr.copy()
    blocks = result.reshape(result.shape[0], 1 + n_names, _N_FACTOR_STATE)
    blocks[:, 1:, 0] *= scales_arr[:, np.newaxis]
    return result


def _check_dependence(dependence: object, n_names: int) -> None:
    if not isinstance(dependence, ResidualDependenceConfig):
        msg = "dependence must be a ResidualDependenceConfig instance."
        raise TypeError(msg)
    positive_int(n_names, "n_names")


def draw_market_shocks(
    model: VAR,
    params: VARParams,
    rng: np.random.Generator,
    dependence_rng: np.random.Generator,
    n_paths: int,
    *,
    dependence: ResidualDependenceConfig,
    n_names: int,
) -> tuple[FloatArray, FloatArray]:
    """Draw VGSI state/return shocks and optionally mix residual ``v0`` magnitudes."""
    _check_dependence(dependence, n_names)
    innovations, extra_shocks = model.draw_shocks(params, rng, n_paths=n_paths)
    if dependence.distribution == "gaussian":
        return innovations, extra_shocks
    w = dependence_rng.wald(mean=1.0, scale=dependence.inverse_gaussian_shape, size=n_paths)
    mixed = apply_residual_v0_scale(innovations, np.sqrt(w), n_names)
    return mixed, extra_shocks


def draw_market_shocks_with_innovations(
    model: VAR,
    params: VARParams,
    rng: np.random.Generator,
    dependence_rng: np.random.Generator,
    n_paths: int,
    *,
    dependence: ResidualDependenceConfig,
    n_names: int,
) -> MarketShockDraw:
    """Draw market shocks and retain their pre-transform random innovations."""
    _check_dependence(dependence, n_names)
    innovations, extra_shocks, gaussian_iid = model.draw_shocks_with_iid(params, rng, n_paths=n_paths)
    if dependence.distribution == "gaussian":
        return MarketShockDraw(innovations, extra_shocks, gaussian_iid, None)
    shape = dependence.inverse_gaussian_shape
    w = dependence_rng.wald(mean=1.0, scale=shape, size=n_paths)
    mixed = apply_residual_v0_scale(innovations, np.sqrt(w), n_names)
    uniform = np.asarray(invgauss.cdf(w, mu=1.0 / shape, scale=shape), dtype=float)
    return MarketShockDraw(mixed, extra_shocks, gaussian_iid, uniform)


def market_shocks_from_innovations(
    model: VAR,
    params: VARParams,
    gaussian_iid: ArrayLike,
    shared_nig_uniform: ArrayLike | None,
    *,
    dependence: ResidualDependenceConfig,
    n_names: int,
) -> MarketShockDraw:
    """Rebuild market shocks from stored iid normals (N, M) and optional inverse-Gaussian PITs (N,).

    This is the deterministic inverse of :func:`draw_market_shocks_with_innovations`:
    the same innovations reproduce the same shocks, and historical innovations can be
    replayed under the current parameters.
    """
    _check_dependence(dependence, n_names)
    innovations, extra_shocks = model.transform_shocks(params, gaussian_iid)
    iid = np.asarray(gaussian_iid, dtype=float)
    if dependence.distribution == "gaussian":
        if shared_nig_uniform is not None:
            msg = "shared_nig_uniform must be None under gaussian residual dependence."
            raise ValueError(msg)
        return MarketShockDraw(innovations, extra_shocks, iid, None)
    if shared_nig_uniform is None:
        msg = "shared_nig residual dependence requires shared_nig_uniform."
        raise ValueError(msg)
    uniform = finite_array(shared_nig_uniform, "shared_nig_uniform")
    if uniform.shape != (iid.shape[0],) or np.any(uniform <= 0.0) or np.any(uniform >= 1.0):
        msg = "shared_nig_uniform must contain one value in (0, 1) per innovation row."
        raise ValueError(msg)
    shape = dependence.inverse_gaussian_shape
    w = np.asarray(invgauss.ppf(uniform, mu=1.0 / shape, scale=shape), dtype=float)
    mixed = apply_residual_v0_scale(innovations, np.sqrt(w), n_names)
    return MarketShockDraw(mixed, extra_shocks, iid, uniform)
