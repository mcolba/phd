"""VGSI FFT configuration, maturity-specific grids and shared model-derived tail sizing."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass, replace
from functools import partial
from math import isclose, isfinite
from numbers import Real
from typing import TYPE_CHECKING, Literal

import jax
import jax.numpy as jnp
import numpy as np

from vol_risk.models.numerical.control_variates import make_bs_control_jax
from vol_risk.models.numerical.fourier.fft import (
    JaxFFTCallEngineParams,
    JaxFFTCallGrid,
    fft_call_price_at_grid_targets,
    fft_call_price_on_grid,
    make_jax_fft_aligned_call_grid,
    make_jax_fft_call_grid,
)
from vol_risk.models.vg_base import SMALL_NU, VGParams
from vol_risk.models.vgsi import VGSIParams, _control_sigma, make_vgsi_cf

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray

    FloatArray = NDArray[np.float64]

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------


def _base_grid_size(value: int, *, grid_type: str) -> int:
    """Validate the requested FFT length for one grid-construction policy."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 2:
        msg = "base_grid_size must be an integer greater than one."
        raise ValueError(msg)
    if grid_type == "regular" and value & (value - 1):
        msg = "base_grid_size must be a power of two for regular grids."
        raise ValueError(msg)
    return value


def _next_power_of_two(value: int) -> int:
    """Return the smallest power of two greater than or equal to ``value``."""
    return 1 << (value - 1).bit_length()


def _fixed_tail_rate_tuple(value: object) -> tuple[float, ...]:
    """Normalize a non-empty sequence of finite positive tail rates."""
    if value is None:
        msg = "fixed_tail_rates must be non-empty when decay_policy='fixed'."
        raise ValueError(msg)
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        msg = "fixed_tail_rates must be a non-empty sequence."
        raise TypeError(msg)
    raw_rates = tuple(value)
    if not raw_rates:
        msg = "fixed_tail_rates must be non-empty when decay_policy='fixed'."
        raise ValueError(msg)
    if any(isinstance(rate, bool) for rate in raw_rates):
        msg = "fixed_tail_rates must contain only finite positive values."
        raise ValueError(msg)
    try:
        normalized = tuple(float(rate) for rate in raw_rates)
    except (TypeError, ValueError) as error:
        msg = "fixed_tail_rates must contain only finite positive values."
        raise ValueError(msg) from error
    if any(not isfinite(rate) or rate <= 0.0 for rate in normalized):
        msg = "fixed_tail_rates must contain only finite positive values."
        raise ValueError(msg)
    return normalized


@dataclass(frozen=True, slots=True)
class VGSIFFTParams:
    """VGSI grid geometry and tail-decay policy.

    ``base_grid_size`` is the exact regular-grid length. For aligned grids it is
    the starting length and may grow when target alignment and padding cannot
    otherwise coexist. Fixed decay rates correspond positionally to the engine's
    configured surface maturities. ``state_batch_size`` optionally vectorizes
    that many state rows inside each ``lax.map`` step. ``quad_epsabs`` controls
    the absolute tolerance used by the quadrature fallback for unreliable FFT
    surface nodes.
    """

    grid_type: Literal["regular", "aligned"] = "regular"
    decay_policy: Literal["adaptive", "fixed"] = "adaptive"
    damping: float = 0.01
    base_grid_size: int = 32768
    alias_tol: float = 1.0e-8
    tail_rate_cap: float | None = None
    fixed_tail_rates: tuple[float, ...] | None = None
    state_batch_size: int | None = None
    quad_epsabs: float = 1.0e-13

    def __post_init__(self) -> None:
        if self.grid_type not in {"regular", "aligned"}:
            msg = "grid_type must be 'regular' or 'aligned'."
            raise ValueError(msg)
        if self.decay_policy not in {"adaptive", "fixed"}:
            msg = "decay_policy must be 'adaptive' or 'fixed'."
            raise ValueError(msg)
        _base_grid_size(self.base_grid_size, grid_type=self.grid_type)
        JaxFFTCallEngineParams(
            damping=self.damping,
            grid_size=_next_power_of_two(self.base_grid_size),
            alias_tol=self.alias_tol,
            tail_rate=self.tail_rate_cap,
        )
        if self.state_batch_size is not None and (
            isinstance(self.state_batch_size, bool)
            or not isinstance(self.state_batch_size, int)
            or self.state_batch_size < 1
        ):
            msg = "state_batch_size must be a positive integer or None."
            raise ValueError(msg)
        if isinstance(self.quad_epsabs, bool) or not isinstance(self.quad_epsabs, Real):
            msg = "quad_epsabs must be a positive finite numeric scalar."
            raise TypeError(msg)
        quad_epsabs = float(self.quad_epsabs)
        if not isfinite(quad_epsabs) or quad_epsabs <= 0.0:
            msg = "quad_epsabs must be a positive finite numeric scalar."
            raise ValueError(msg)
        object.__setattr__(self, "quad_epsabs", quad_epsabs)

        if self.decay_policy == "adaptive":
            if self.fixed_tail_rates is not None:
                msg = "fixed_tail_rates must be omitted when decay_policy='adaptive'."
                raise ValueError(msg)
            return

        if self.tail_rate_cap is not None:
            msg = "tail_rate_cap must be omitted when decay_policy='fixed'."
            raise ValueError(msg)
        object.__setattr__(self, "fixed_tail_rates", _fixed_tail_rate_tuple(self.fixed_tail_rates))


def vgsi_fft_from_settings(settings: dict) -> VGSIFFTParams:
    """Decode canonical or legacy YAML/archive FFT settings."""
    if not isinstance(settings, dict):
        msg = "FFT settings must be a mapping."
        raise TypeError(msg)
    options = settings.copy()
    grid_type = options.get("grid_type", "regular")

    size_keys = [key for key in ("base_grid_size", "grid_size", "min_grid_size") if key in options]
    if len(size_keys) > 1:
        msg = "Specify only one of base_grid_size, grid_size and min_grid_size in FFT settings."
        raise ValueError(msg)
    if size_keys:
        size_key = size_keys[0]
        size = options.pop(size_key)
        if size_key == "min_grid_size" and grid_type == "regular":
            size = _next_power_of_two(_base_grid_size(size, grid_type="aligned"))
        options["base_grid_size"] = size

    if "tail_rate" in options:
        if "tail_rate_cap" in options:
            msg = "Specify only one of tail_rate and tail_rate_cap in FFT settings."
            raise ValueError(msg)
        options["tail_rate_cap"] = options.pop("tail_rate")
    return VGSIFFTParams(**options)


def regular_fft_params(fft: VGSIFFTParams) -> JaxFFTCallEngineParams:
    """Convert unified VGSI settings into low-level regular-grid parameters."""
    return JaxFFTCallEngineParams(
        damping=fft.damping,
        grid_size=_next_power_of_two(fft.base_grid_size),
        alias_tol=fft.alias_tol,
        tail_rate=fft.tail_rate_cap,
    )


def fixed_tail_rate_for_maturity(fft: VGSIFFTParams, taus: tuple[float, ...], tau: float) -> float:
    """Return a configured fixed rate or reject an uncalibrated maturity."""
    rates = fft.fixed_tail_rates
    if fft.decay_policy != "fixed" or rates is None:
        msg = "fixed_tail_rate_for_maturity requires decay_policy='fixed'."
        raise ValueError(msg)
    matches = [
        position
        for position, configured_tau in enumerate(taus)
        if isclose(float(configured_tau), float(tau), rel_tol=1.0e-12, abs_tol=1.0e-14)
    ]
    if len(matches) != 1:
        msg = f"Fixed FFT tail rates are not calibrated for maturity {tau:.17g}."
        raise ValueError(msg)
    return rates[matches[0]]


# --------------------------------------------------------------------------------------
# Tail sizing and compiled pricers
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SurfacePricer:
    """Prepared asset pricing with its maturity-batching capability."""

    price: Callable[[FloatArray, FloatArray, float], FloatArray]
    batch_maturities: bool

    def __call__(self, index_laws: FloatArray, residual_laws: FloatArray, beta: float) -> FloatArray:
        return self.price(index_laws, residual_laws, beta)


def surface_tail_rates(laws: FloatArray, beta: tuple[float, ...], damping: float) -> FloatArray:
    """Return controlled rates for validated laws ``(rows, factors, tenors, 3)``.

    Both the loaded index and the residual contribute to every name's tail.
    Returns ``(rows, 1 + n_names, tenors)`` with the index first. Nonpositive
    rates identify inadmissible marginals; resolve only the marginals being
    priced with :func:`resolve_fft_tail_rate` after validating their moments.
    """
    sigma, nu, theta = np.moveaxis(laws, -1, 0)
    active = (nu > SMALL_NU) & ((sigma != 0.0) | (theta != 0.0))
    effective_nu = np.where(active, nu, 1.0)
    half_theta_nu = 0.5 * theta * effective_nu
    root = np.sqrt(half_theta_nu**2 + 0.5 * sigma**2 * effective_nu)
    g = np.full_like(root, np.inf)
    m = np.full_like(root, np.inf)
    # Same CGMY conversion and controlled rates as the scalar VGSI pricing API.
    np.divide(1.0, root - half_theta_nu, out=g, where=active & (root - half_theta_nu > 0.0))
    np.divide(1.0, root + half_theta_nu, out=m, where=active & (root + half_theta_nu > 0.0))
    index_rates = np.minimum(1.0 + g[:, 0] + damping, m[:, 0] - 1.0 - damping)
    loading = np.asarray(beta)[None, :, None]
    divisor = np.where(loading != 0.0, loading, 1.0)
    loaded_g = np.where(loading != 0.0, g[:, :1] / divisor, np.inf)
    loaded_m = np.where(loading != 0.0, m[:, :1] / divisor, np.inf)
    left = np.minimum(loaded_g, g[:, 1:])
    right = np.minimum(loaded_m, m[:, 1:])
    name_rates = np.minimum(1.0 + left + damping, right - 1.0 - damping)
    return np.concatenate((index_rates[:, None], name_rates), axis=1)


def resolve_fft_tail_rate(rates: FloatArray | float, damping: float, tail_rate: float | None = None) -> float:
    """Resolve a conservative full-batch rate, applying a cap before Gaussian fallback."""
    rate_array = np.asarray(rates, dtype=float)
    if rate_array.size == 0 or np.any(~(rate_array > 0.0)):
        msg = "Model FFT tail rates must be non-empty and positive."
        raise ValueError(msg)
    if not np.isfinite(damping) or damping <= 0.0:
        msg = "FFT damping must be finite and positive."
        raise ValueError(msg)
    rate = float(np.min(rate_array))
    if tail_rate is not None:
        if not np.isfinite(tail_rate) or tail_rate <= 0.0:
            msg = "tail_rate must be finite and positive."
            raise ValueError(msg)
        rate = min(rate, tail_rate)
    return rate if np.isfinite(rate) else damping


@partial(jax.jit, static_argnames=("state_batch_size",))
def _price_tenor(
    grid: JaxFFTCallGrid,
    tau: float,
    targets: jax.Array,
    index_laws: jax.Array,
    residual_laws: jax.Array,
    beta: float,
    state_batch_size: int | None = None,
) -> jax.Array:
    """Reuse compilation across grid values, maturities and factor loadings."""

    def one_state(laws: tuple[jax.Array, jax.Array]) -> jax.Array:
        params = VGSIParams(VGParams(*laws[0]), beta, VGParams(*laws[1]))
        cf = make_vgsi_cf(1.0, 0.0, 0.0, tau, params, xp=jnp)
        control = make_bs_control_jax(1.0, 0.0, 0.0, tau, _control_sigma(params, damping=grid.damping, xp=jnp))
        if grid.target_indices is not None:
            return fft_call_price_at_grid_targets(cf, 1.0, grid, control)
        return fft_call_price_on_grid(cf, targets, 1.0, grid, control)

    return jax.lax.map(one_state, (index_laws, residual_laws), batch_size=state_batch_size)


@partial(jax.jit, static_argnames=("state_batch_size",))
def _price_maturities(
    grids: JaxFFTCallGrid,
    taus: jax.Array,
    targets: jax.Array,
    index_laws: jax.Array,
    residual_laws: jax.Array,
    beta: float,
    state_batch_size: int | None = None,
) -> jax.Array:
    """Batch equal-length maturity grids inside the compiled date scan."""
    prices = jax.vmap(_price_tenor, in_axes=(0, 0, 0, 1, 1, None, None))(
        grids, taus, targets, index_laws, residual_laws, beta, state_batch_size
    )
    return jnp.swapaxes(prices, 0, 1)


def make_surface_pricers(
    taus: FloatArray,
    strikes: FloatArray,
    settings: VGSIFFTParams,
    tail_rates: FloatArray,
    *,
    label: str,
) -> tuple[partial[jax.Array], ...]:
    """Prepare one asset's grids using validated per-maturity tail rates.

    The caller supplies either an adaptive full-batch envelope or a configured
    fixed curve. Regular lengths are fixed; aligned lengths may grow to retain
    targets. Grid construction happens outside the compiled pricing loops.
    """
    pricers = []
    for maturity, tau in enumerate(taus):
        targets = strikes[maturity]
        rate = resolve_fft_tail_rate(tail_rates[maturity], settings.damping, settings.tail_rate_cap)
        if settings.grid_type == "aligned":
            grid = make_jax_fft_aligned_call_grid(
                targets,
                damping=settings.damping,
                min_grid_size=settings.base_grid_size,
                alias_tol=settings.alias_tol,
                tail_rate=rate,
            )
            grid_type = "Aligned"
        else:
            grid = make_jax_fft_call_grid(targets, replace(regular_fft_params(settings), tail_rate=rate))
            grid_type = "Regular"
        pricers.append(
            partial(
                _price_tenor,
                grid,
                float(tau),
                jnp.asarray(targets),
                state_batch_size=settings.state_batch_size,
            )
        )
        log.info(
            "%s FFT %s tau=%.6g: N=%d, log step=%.6g, frequency cutoff=%.6g, tail rate=%.6g",
            grid_type,
            label,
            tau,
            grid.grid_size,
            grid.log_strike_step,
            (grid.grid_size - 1) * grid.frequency_step,
            rate,
        )
    return tuple(pricers)


def make_surface_pricer(
    taus: FloatArray,
    strikes: FloatArray,
    settings: VGSIFFTParams,
    tail_rates: FloatArray,
    *,
    label: str,
) -> SurfacePricer:
    """Prepare batched maturity pricing when every resolved FFT length matches."""
    pricers = make_surface_pricers(taus, strikes, settings, tail_rates, label=label)
    grids = [pricer.args[0] for pricer in pricers]
    if any(grid.grid_size != grids[0].grid_size for grid in grids[1:]):
        return SurfacePricer(partial(price_surface_chunk, pricers), batch_maturities=False)
    stacked_grids = jax.tree_util.tree_map(lambda *leaves: jnp.stack(leaves), *grids)
    taus_jax = jnp.asarray(taus)
    targets = jnp.asarray(strikes)

    def price(index_laws: FloatArray, residual_laws: FloatArray, beta: float) -> FloatArray:
        return np.asarray(
            _price_maturities(
                stacked_grids,
                taus_jax,
                targets,
                jnp.asarray(index_laws),
                jnp.asarray(residual_laws),
                beta,
                settings.state_batch_size,
            )
        )

    return SurfacePricer(price, batch_maturities=True)


def price_surface_chunk(
    pricers: tuple[Callable[[jax.Array, jax.Array, float], jax.Array], ...],
    index_laws: FloatArray,
    residual_laws: FloatArray,
    beta: float,
) -> FloatArray:
    """Return ``(rows, tenors, strikes)`` prices while bounding transient FFT memory."""
    return np.stack(
        [
            np.asarray(pricer(jnp.asarray(index_laws[:, maturity]), jnp.asarray(residual_laws[:, maturity]), beta))
            for maturity, pricer in enumerate(pricers)
        ],
        axis=1,
    )
