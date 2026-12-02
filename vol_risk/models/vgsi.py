r"""Variance Gamma Stock Index (VGSI) pricing under Carr-Madan factor dynamics.

Implements the characteristic function and Carr-Madan modified-call Fourier
pricing for the two-factor variance-gamma stock model of:

    Carr, P., & Madan, D. B. (2012). Factor Models for Option Pricing.
    Asia-Pacific Financial Markets, 19(4), 319-329.
    https://doi.org/10.1007/s10690-011-9151-7

The risk-neutral log-stock dynamics combine a market-index VG factor scaled by
a loading $\beta$ with an independent idiosyncratic VG component, compensated
so the discounted stock is a martingale (Eq. 5-6 of the reference).

The model functions (:func:`vgsi_compensator`, :func:`vgsi_cf`,
:func:`make_vgsi_cf`) are written once against an array namespace ``xp`` on
top of the single-factor kernels in :mod:`vol_risk.models.vg_base`, and shared by
two public pricers:

- :func:`vgsi_price`: validates inputs and returns scalar/NumPy prices from
  SciPy adaptive quadrature or the JAX Carr-Madan FFT.
- :func:`vgsi_price_jax` (JAX): traceable under ``jax.jit`` / ``jax.jacfwd``
  on a precomputed FFT grid. No Python-level branch fires on traced values,
  so a jitted pricer does not retrace across maturities or smiles as long as
  array shapes are stable. Validation is left to the host; see
  :func:`vol_risk.models.vg_base.check_vg_moments` and
  :func:`warn_vgsi_fft_moment_condition`.

The default Black-Scholes-controlled pricing path uses damping
$\alpha = 0.03$, following the MATLAB reference implementation listed in the
appendix of the preprint DOI:10.1007/s10690-011-9151-7. An uncontrolled FFT
retains the generic engine default because small damping requires a much wider
integration grid without the control variate.
The FFT Black control volatility matches the model characteristic function at
the chosen contour's zero-frequency point (Joshi and Yang, 2011, section 3.3).
Quadrature retains the log-variance control for its finite integration range.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, TypeAlias

import jax
import jax.numpy as jnp
import numpy as np

from vol_risk.models.numerical.control_variates import make_bs_control_jax, make_bs_control_np
from vol_risk.models.numerical.fourier.fft import (
    JaxFFTCallEngineParams,
    check_strikes_in_grid,
    fft_call_price_on_grid,
    make_jax_fft_call_grid,
)
from vol_risk.models.numerical.fourier.quad import QuadCallEngine, QuadEngineParams
from vol_risk.models.vg_base import (
    SMALL_NU,
    Numeric,
    ParamValue,
    VGParams,
    check_vg_moments,
    is_traced,
    register_params_pytree,
    vg_cf,
    vg_control_variance,
    vg_laplace_exponent,
    vg_moment_denominator,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import ArrayLike

    from vol_risk.models.numerical.control_variates import JaxCallControlVariate
    from vol_risk.models.numerical.fourier.fft import JaxFFTCallGrid

VGSI_FFT_DEFAULT_DAMPING = 0.03

EngineName = Literal["auto", "quad", "fft"]
ControlName = Literal["none", "bs"]
EngineParams: TypeAlias = dict[str, Any]


@dataclass(frozen=True, slots=True)
class VGSIParams:
    r"""Carr-Madan VGSI model parameters: index VG law, stock loading $\beta$ and residual VG law.

    The log-stock is $\beta X^I_t + X^R_t$ plus drift, with $X^I$ and $X^R$ independent VG
    processes. Registered as a JAX pytree with ``(index, beta, residual)`` as children, so the
    whole model can be traced through ``jax.jit`` / ``jax.jacfwd``. A concrete ``beta`` is
    validated on construction; the factor laws validate themselves (see :class:`VGParams`).

    Attributes:
        index: Market-index VG law $(\sigma_I, \nu_I, \theta_I)$.
        beta: Stock loading on the index factor. Finite; ``1.0`` prices the index itself.
        residual: Idiosyncratic VG law $(\sigma_R, \nu_R, \theta_R)$.
    """

    index: VGParams
    beta: ParamValue
    residual: VGParams

    def __post_init__(self) -> None:
        if is_traced(self.beta):
            return
        if not np.all(np.isfinite(np.asarray(self.beta, dtype=float))):
            msg = "VGSIParams.beta must be finite."
            raise ValueError(msg)


register_params_pytree(VGSIParams, ("index", "beta", "residual"))


@dataclass(frozen=True, slots=True)
class CGMYParams:
    r"""Variance-Gamma parameters in CGMY coordinates $(C, G, M)$.

    The VG process is CGMY with $Y = 0$. The unit-moment martingale condition
    $1 - \theta\nu - \tfrac12\sigma^2\nu > 0$ is equivalent to $M > 1$.

    Attributes:
        c: Activity rate $C = 1/\nu$. Positive.
        g: Negative-jump decay rate $G$. Positive.
        m: Positive-jump decay rate $M$. Positive.
    """

    c: float
    g: float
    m: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.c) or self.c <= 0.0:
            msg = "CGMYParams.c must be finite and positive."
            raise ValueError(msg)
        if not np.isfinite(self.g) or self.g <= 0.0:
            msg = "CGMYParams.g must be finite and positive."
            raise ValueError(msg)
        if not np.isfinite(self.m) or self.m <= 0.0:
            msg = "CGMYParams.m must be finite and positive."
            raise ValueError(msg)


def vg_to_cgmy(params: VGParams) -> CGMYParams:
    r"""Convert VG $(\sigma, \nu, \theta)$ to CGMY $(C, G, M)$.

    Uses $C = 1/\nu$, $G = (\,r - \theta\nu/2)^{-1}$, $M = (\,r + \theta\nu/2)^{-1}$
    with $r = \sqrt{\theta^2\nu^2/4 + \sigma^2\nu/2}$. Requires $\nu > 0$.
    """
    sigma, nu, theta = (float(np.asarray(value)) for value in (params.sigma, params.nu, params.theta))
    if nu <= SMALL_NU:
        msg = "vg_to_cgmy requires nu > 0; the Brownian limit has no CGMY image."
        raise ValueError(msg)
    half_theta_nu = 0.5 * theta * nu
    root = np.sqrt(half_theta_nu * half_theta_nu + 0.5 * sigma * sigma * nu)
    return CGMYParams(
        c=1.0 / nu,
        g=1.0 / (root - half_theta_nu),
        m=1.0 / (root + half_theta_nu),
    )


def cgmy_to_vg(params: CGMYParams) -> VGParams:
    r"""Convert CGMY $(C, G, M)$ to VG $(\sigma, \nu, \theta)$.

    Inverse of :func:`vg_to_cgmy`: $\nu = 1/C$, $\theta = C(1/M - 1/G)$,
    $\sigma = \sqrt{2C/(GM)}$.
    """
    return VGParams(
        sigma=float(np.sqrt(2.0 * params.c / (params.g * params.m))),
        nu=1.0 / params.c,
        theta=params.c * (1.0 / params.m - 1.0 / params.g),
    )


def esscher_tilt(params: CGMYParams, h: float) -> CGMYParams:
    r"""Apply an Esscher tilt of size $h$: $(C, G, M) \mapsto (C, G+h, M-h)$.

    $C$ (hence $\nu$) is preserved; vol and skew shift via $G, M$. The result
    satisfies the unit-moment martingale condition iff $M - h > 1$.
    """
    return CGMYParams(c=params.c, g=params.g + h, m=params.m - h)


@dataclass(frozen=True, slots=True)
class FactorMomentFit:
    r"""OLS factor fit with residual symmetric-VG moment estimates.

    Attributes:
        intercept: Estimated regression intercept (per-period drift).
        factor_loading: Estimated factor loading $\beta$ on index returns.
        residual_sigma: Annualised residual volatility.
        residual_nu: Annualised residual VG variance rate, derived from the
            excess kurtosis of the regression residuals.
        residual_theta: Residual VG skew; zero under the symmetric residual
            assumption of Carr-Madan (2012).
    """

    intercept: float
    factor_loading: float
    residual_sigma: float
    residual_nu: float
    residual_theta: float = 0.0

    @property
    def residual_params(self) -> VGParams:
        """Return the residual VG parameters implied by the fit."""
        return VGParams(
            sigma=self.residual_sigma,
            nu=self.residual_nu,
            theta=self.residual_theta,
        )


# --------------------------------------------------------------------------------------
# Model functions shared by the NumPy and JAX pricers (no validation)
# --------------------------------------------------------------------------------------


def vgsi_compensator(params: VGSIParams, *, xp: Any = np) -> Numeric:  # noqa: ANN401
    r"""Return the Carr-Madan VGSI compensator $\delta = -\psi_I(\beta) - \psi_R(1)$ (Eq. 6, p. 323).

    The caller must ensure the exponential moments of order $\beta$ (index) and $1$
    (residual) exist, e.g. via :func:`vol_risk.models.vg_base.check_vg_moments`.
    """
    index, residual = params.index, params.residual
    return -(
        vg_laplace_exponent(params.beta, index.sigma, index.nu, index.theta, xp=xp)
        + vg_laplace_exponent(1.0, residual.sigma, residual.nu, residual.theta, xp=xp)
    )


def vgsi_cf(
    u: Numeric,
    spot: Numeric,
    r: Numeric,
    q: Numeric,
    tau: Numeric,
    params: VGSIParams,
    *,
    xp: Any = np,  # noqa: ANN401
) -> Numeric:
    r"""Return the log-stock characteristic function $\phi(u)$ from already-validated inputs."""
    index, residual = params.index, params.residual
    drift = xp.log(spot) + (r - q + vgsi_compensator(params, xp=xp)) * tau
    index_cf = vg_cf(params.beta * u, tau, index.sigma, index.nu, index.theta, xp=xp)
    residual_cf = vg_cf(u, tau, residual.sigma, residual.nu, residual.theta, xp=xp)
    return xp.exp(1j * u * drift) * index_cf * residual_cf


def make_vgsi_cf(
    spot: Numeric,
    r: Numeric,
    q: Numeric,
    tau: Numeric,
    params: VGSIParams,
    *,
    xp: Any = np,  # noqa: ANN401
) -> Callable[[Numeric], Numeric]:
    """Return a closure ``cf(u)`` evaluating the VGSI log-stock CF on namespace ``xp``."""
    return partial(vgsi_cf, spot=spot, r=r, q=q, tau=tau, params=params, xp=xp)


def _control_sigma(params: VGSIParams, *, damping: float, xp: Any = np) -> Numeric:  # noqa: ANN401
    """Match the Black control to the compensated VGSI moment at ``1 + damping``."""
    index, residual = params.index, params.residual
    index_variance = vg_control_variance(
        params.beta * index.sigma,
        index.nu,
        params.beta * index.theta,
        damping,
        xp=xp,
    )
    residual_variance = vg_control_variance(
        residual.sigma,
        residual.nu,
        residual.theta,
        damping,
        xp=xp,
    )
    return xp.sqrt(index_variance + residual_variance)


# --------------------------------------------------------------------------------------
# Validated public pricer (SciPy quadrature or JAX FFT)
# --------------------------------------------------------------------------------------


def _validate_market_inputs(spot: float, strike: ArrayLike | jax.Array, r: float, q: float, tau: float) -> np.ndarray:
    """Validate scalar market inputs and normalise strikes to an ndarray."""
    if not np.isfinite(spot) or spot <= 0.0:
        msg = "spot must be finite and positive."
        raise ValueError(msg)

    strike_arr = np.asarray(strike, dtype=float)
    if np.any(~np.isfinite(strike_arr)) or np.any(strike_arr <= 0.0):
        msg = "strike values must be finite and positive."
        raise ValueError(msg)

    if not np.isfinite(r):
        msg = "r must be finite."
        raise ValueError(msg)
    if not np.isfinite(q):
        msg = "q must be finite."
        raise ValueError(msg)
    if not np.isfinite(tau) or tau < 0.0:
        msg = "tau must be finite and non-negative."
        raise ValueError(msg)

    return strike_arr


def _check_vgsi_moments(params: VGSIParams, order: float) -> None:
    """Raise unless the compensator and the Fourier contour of order ``order`` are admissible."""
    index, residual = params.index, params.residual
    beta = float(params.beta)
    check_vg_moments(index.sigma, index.nu, index.theta, orders=(beta, beta * order), label="index")
    check_vg_moments(residual.sigma, residual.nu, residual.theta, orders=(1.0, order), label="residual")


def _vgsi_log_variance(params: VGSIParams) -> float:
    r"""Per-unit-time variance of $\log S_T$ used for the quadrature BS control sigma."""
    index, residual = params.index, params.residual
    beta = float(params.beta)
    idx_var = index.sigma**2 + index.theta**2 * index.nu
    res_var = residual.sigma**2 + residual.theta**2 * residual.nu
    return float(beta * beta * idx_var + res_var)


def _vg_tail_rates(law: VGParams, loading: float) -> tuple[float, float]:
    """Return the (left, right) exponential tail rates of ``loading * X`` for a VG law ``X``.

    Degenerate laws (zero loading, null law, Brownian limit) have Gaussian tails and return ``inf``.
    """
    sigma, nu, theta = (float(np.asarray(value)) for value in (law.sigma, law.nu, law.theta))
    if loading == 0.0 or (sigma == 0.0 and theta == 0.0) or nu <= SMALL_NU:
        return np.inf, np.inf
    half_theta_nu = 0.5 * theta * nu
    root = float(np.hypot(half_theta_nu, sigma * np.sqrt(0.5 * nu)))
    left, right = root - half_theta_nu, root + half_theta_nu
    g, m = (1.0 / left if left > 0.0 else np.inf, 1.0 / right if right > 0.0 else np.inf)
    if loading < 0.0:
        g, m = m, g
    return g / abs(loading), m / abs(loading)


def vgsi_fft_tail_rate(params: VGSIParams, *, damping: float, controlled: bool) -> float:
    r"""Slowest log-strike decay rate of the damped VGSI call transform, for FFT grid sizing.

    The log-stock $\beta X^I + X^R$ inherits the slowest Lévy tail rates $G$ (left) and $M$
    (right) of its components. The damped call $e^{\alpha k} C(k)$ decays as
    $e^{-(M - 1 - \alpha) k}$ for $k \to \infty$ and, once a Black control with the same
    forward is subtracted, as $e^{(1 + G + \alpha) k}$ for $k \to -\infty$; without control
    the left rate is $\alpha$ because $C(k) \to S$. Feeds ``JaxFFTCallEngineParams.tail_rate``.
    """
    g_index, m_index = _vg_tail_rates(params.index, float(params.beta))
    g_residual, m_residual = _vg_tail_rates(params.residual, 1.0)
    g, m = min(g_index, g_residual), min(m_index, m_residual)
    right = m - 1.0 - damping
    left = 1.0 + g + damping if controlled else damping
    rate = min(left, right)
    if not rate > 0.0:
        msg = f"VGSI right tail rate M={m:.4g} must exceed 1 + damping={1.0 + damping:.4g} for the Fourier contour."
        raise ValueError(msg)
    return float(rate)


def _vgsi_call_price(
    spot: float,
    strike: ArrayLike | jax.Array,
    tau: float,
    params: VGSIParams,
    *,
    r: float = 0.0,
    q: float = 0.0,
    engine: EngineName = "auto",
    engine_opt: EngineParams | None = None,
    control: ControlName = "bs",
) -> np.ndarray | float:
    """Price European calls under VGSI via SciPy quadrature or JAX FFT.

    Internal call-only entry point used by :func:`vgsi_price`.
    """
    strike_arr = _validate_market_inputs(spot=spot, strike=strike, r=r, q=q, tau=tau)
    scalar_input = strike_arr.ndim == 0
    strike_1d = np.atleast_1d(strike_arr).astype(float, copy=False)

    if tau == 0.0:
        intrinsic = np.maximum(spot - strike_1d, 0.0)
        out = intrinsic if scalar_input else intrinsic.reshape(strike_arr.shape)
        return float(out[0]) if scalar_input else out

    if control not in {"bs", "none"}:
        msg = f"Unsupported control variate strategy: {control!r}"
        raise ValueError(msg)

    if engine == "auto":
        engine = "quad" if strike_1d.size <= 1 else "fft"

    disc = np.exp(-r * tau)

    engine_options = dict(engine_opt or {})

    if engine not in {"quad", "fft"}:
        msg = f"Unsupported engine: {engine!r}"
        raise ValueError(msg)
    if engine == "fft" and control == "bs":
        engine_options.setdefault("damping", VGSI_FFT_DEFAULT_DAMPING)
    # The compensator needs the unit moment; the Fourier contour needs order 1 + damping.
    _check_vgsi_moments(params, order=1.0)
    if (
        engine == "quad"
        and np.isposinf(engine_options.get("upper_bound", 512.0))
        and engine_options.get("oscillation_shift") is None
    ):
        drift = np.log(spot) + (r - q + vgsi_compensator(params)) * tau
        engine_options["oscillation_shift"] = float(drift)
    par = QuadEngineParams(**engine_options) if engine == "quad" else JaxFFTCallEngineParams(**engine_options)

    damping = par.damping
    _check_vgsi_moments(params, order=damping + 1.0)
    if isinstance(par, JaxFFTCallEngineParams):
        tail_rate = vgsi_fft_tail_rate(params, damping=damping, controlled=control == "bs")
        if par.tail_rate is not None:
            tail_rate = min(tail_rate, par.tail_rate)
        par = replace(par, tail_rate=tail_rate if np.isfinite(tail_rate) else damping)

    if isinstance(par, QuadEngineParams):
        cf = make_vgsi_cf(spot=spot, r=r, q=q, tau=tau, params=params)
        cv = (
            make_bs_control_np(spot, r, q, tau, float(np.sqrt(_vgsi_log_variance(params)))) if control == "bs" else None
        )
        prices = np.asarray(QuadCallEngine(cf=cf, control=cv, params=par, disc=disc, tau=tau)(strike_1d), dtype=float)
    else:
        grid = make_jax_fft_call_grid(strike=strike_1d, params=par)
        prices = np.asarray(
            vgsi_price_jax(spot=spot, strike=strike_1d, tau=tau, params=params, r=r, q=q, control=control, grid=grid),
            dtype=float,
        )
    return float(prices[0]) if scalar_input else prices.reshape(strike_arr.shape)


def vgsi_price_np(
    spot: float,
    strike: ArrayLike | jax.Array,
    tau: float,
    params: VGSIParams,
    *,
    r: float = 0.0,
    q: float = 0.0,
    is_call: bool | ArrayLike | jax.Array = True,
    engine: EngineName = "auto",
    engine_opt: EngineParams | None = None,
    control: ControlName = "bs",
) -> np.ndarray | float:
    r"""Price European options under VGSI, returning scalar/NumPy prices.

    Args:
        spot: Spot price $S_0$.
        strike: Strike or array of strikes (positive, finite).
        tau: Time to maturity in years.
        params: VGSI model parameters (index law, loading $\beta$, residual law).
        r: Risk-free rate.
        q: Dividend yield.
        is_call: Boolean (or boolean array broadcastable with ``strike``)
            selecting call (``True``) versus put (``False``).
        engine: Numerical engine; ``"auto"`` picks ``"quad"`` for a single
            strike and ``"fft"`` otherwise.
        engine_opt: Optional engine configuration overriding the VGSI
            defaults. Must match the selected engine's dataclass. For quadrature,
            ``upper_bound=np.inf`` integrates the full oscillatory Fourier tail.
        control: Control-variate strategy. ``"bs"`` (default) uses a
            contour-matched Black-Scholes leg for FFT (Joshi-Yang, 2011)
            and a log-variance-matched leg for quadrature. ``"none"``
            integrates the model CF directly.

    Returns:
        Scalar or array of discounted option prices.
    """
    strike_arr = _validate_market_inputs(
        spot=spot,
        strike=strike,
        r=r,
        q=q,
        tau=tau,
    )
    scalar_input = strike_arr.ndim == 0
    call_price = _vgsi_call_price(
        spot=spot,
        strike=strike_arr,
        r=r,
        q=q,
        tau=tau,
        params=params,
        engine=engine,
        engine_opt=engine_opt,
        control=control,
    )
    call_arr = np.asarray(call_price, dtype=float)
    call_mask = np.broadcast_to(np.asarray(is_call, dtype=bool), strike_arr.shape)
    put_arr = call_arr - spot * np.exp(-q * tau) + strike_arr * np.exp(-r * tau)
    price = np.where(call_mask, call_arr, put_arr)
    return float(price) if scalar_input else price


# --------------------------------------------------------------------------------------
# JAX pricer
# --------------------------------------------------------------------------------------


def warn_vgsi_fft_moment_condition(params: VGSIParams, *, damping: float, context: str = "VGSI FFT") -> None:
    """Warn once when concrete VGSI parameter arrays do not support the FFT contour.

    ``params`` may hold array-valued fields describing many parameter sets at
    once; ``index``, ``beta`` and ``residual`` broadcast against each other.
    This host-only preflight is intended to run before a JIT-compiled pricing
    function is called. It performs no JAX operations and therefore adds
    nothing to the compiled pricing loop.
    """
    if not np.isfinite(damping) or damping <= 0.0:
        msg = "damping must be finite and positive."
        raise ValueError(msg)

    order = damping + 1.0
    index, residual = params.index, params.residual
    beta = np.asarray(params.beta, dtype=float)
    index_base, residual_base = np.broadcast_arrays(
        vg_moment_denominator(index.sigma, index.nu, index.theta, beta * order),
        vg_moment_denominator(residual.sigma, residual.nu, residual.theta, order),
    )
    invalid_index = ~np.isfinite(index_base) | (index_base <= 0.0)
    invalid_residual = ~np.isfinite(residual_base) | (residual_base <= 0.0)
    invalid = invalid_index | invalid_residual
    invalid_count = int(np.count_nonzero(invalid))
    if invalid_count == 0:
        return

    warnings.warn(
        f"{context}: damping {damping:g} requires finite exponential moments of order {order:g}; "
        f"{invalid_count} of {invalid.size} parameter sets violate the condition "
        f"(index={np.count_nonzero(invalid_index)}, residual={np.count_nonzero(invalid_residual)}). "
        "FFT prices may violate no-arbitrage bounds; use a smaller damping or constrain the parameters.",
        RuntimeWarning,
        stacklevel=2,
    )


def vgsi_price_jax(
    spot: ArrayLike | jax.Array,
    strike: ArrayLike | jax.Array,
    tau: ArrayLike | jax.Array,
    params: VGSIParams,
    *,
    r: ArrayLike | jax.Array = 0.0,
    q: ArrayLike | jax.Array = 0.0,
    is_call: bool | ArrayLike | jax.Array = True,
    control: ControlName = "bs",
    grid: JaxFFTCallGrid,
) -> jax.Array:
    r"""JAX VGSI European-option pricer on a precomputed Carr-Madan FFT grid.

    All numeric arguments (``spot``, ``strike``, ``tau``, ``r``, ``q``) and
    every leaf of ``params`` are traced. Inside ``jax.jit`` the caller may vary
    maturity, strike grid, and parameters without recompilation as long as
    array shapes are stable. The FFT grid must be precomputed outside
    ``jit`` with :func:`vol_risk.models.numerical.fourier.fft.make_jax_fft_call_grid`
    covering the strike range. No moment checks are performed; run
    :func:`warn_vgsi_fft_moment_condition` on the host beforehand.
    """
    spot_a = jnp.asarray(spot)
    tau_a = jnp.asarray(tau)
    r_a = jnp.asarray(r)
    q_a = jnp.asarray(q)
    strike_a = jnp.asarray(strike)
    check_strikes_in_grid(strike_a, grid)
    params_a = jax.tree_util.tree_map(jnp.asarray, params)

    cf = make_vgsi_cf(spot=spot_a, r=r_a, q=q_a, tau=tau_a, params=params_a, xp=jnp)

    cv: JaxCallControlVariate | None = None
    if control == "bs":
        sigma_ctrl = _control_sigma(params_a, damping=grid.damping, xp=jnp)
        cv = make_bs_control_jax(spot_a, r_a, q_a, tau_a, sigma_ctrl)
    elif control != "none":
        msg = f"Unsupported control variate strategy: {control!r}"
        raise ValueError(msg)

    disc = jnp.exp(-r_a * tau_a)
    call_price = fft_call_price_on_grid(
        cf=cf,
        strike=strike_a,
        disc=disc,
        grid=grid,
        control=cv,
    )
    call_mask = jnp.asarray(is_call, dtype=bool)
    put_price = call_price - spot_a * jnp.exp(-q_a * tau_a) + strike_a * jnp.exp(-r_a * tau_a)
    return jnp.where(call_mask, call_price, put_price)
