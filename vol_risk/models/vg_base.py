r"""Variance Gamma factor law: parameters, Laplace exponent, moment domain, Esscher tilt and sampling.

Notation follows Carr--Madan (2012) for the VG parameters $(\sigma, \nu, \theta)$ and the
generator appendix for the moment denominator $\mathcal{D}$, cumulant rate $\kappa$ and tilt $\xi$.

The analytic kernels (:func:`vg_laplace_exponent`, :func:`vg_cf`, :func:`vg_control_variance`)
take an array namespace ``xp`` so the same formula serves NumPy engines and JAX-traced pricers.
They perform no validation and handle the Brownian limit $\nu \le$ ``SMALL_NU`` without Python
branches. The remaining functions are NumPy-only host utilities that validate their inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeAlias

import jax
import numpy as np
from scipy.special import gammainc, gammaincinv

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import ArrayLike, NDArray

    FloatArray: TypeAlias = NDArray[np.float64]

SMALL_NU = 1.0e-12
"""Gamma variance rates at or below this value are treated as the Brownian limit."""

Numeric = Any
"""Python scalar, NumPy array or JAX array/tracer; the concrete type follows the ``xp`` namespace."""

ParamValue: TypeAlias = "float | NDArray[np.float64] | jax.Array"
"""A parameter field: scalar for one law, array for a batch of laws, or a tracer inside ``jit``."""


def is_traced(*values: object) -> bool:
    """Return ``True`` when any value is a JAX tracer (i.e. we are inside ``jit``/``grad``)."""
    return any(isinstance(value, jax.core.Tracer) for value in values)


def register_params_pytree(cls: type, fields: tuple[str, ...]) -> None:
    """Register a frozen parameter dataclass as a JAX pytree with ``fields`` as children.

    Unflattening bypasses ``__post_init__`` because tree utilities may rebuild
    instances with placeholder leaves (``None``, sentinels) that are not valid parameters.
    """

    def flatten(params: object) -> tuple[tuple[Any, ...], None]:
        return tuple(getattr(params, name) for name in fields), None

    def unflatten(_aux: None, children: tuple[Any, ...]) -> object:
        params: object = object.__new__(cls)
        for name, value in zip(fields, children, strict=True):
            object.__setattr__(params, name, value)
        return params

    jax.tree_util.register_pytree_node(cls, flatten, unflatten)


@dataclass(frozen=True, slots=True)
class VGParams:
    r"""Variance Gamma parameters $(\sigma, \nu, \theta)$ of one factor at one maturity.

    Registered as a JAX pytree with ``(sigma, nu, theta)`` as children, so instances may
    carry scalars, NumPy arrays or JAX tracers and be passed through ``jax.jit`` /
    ``jax.jacfwd``. Concrete values are validated on construction; traced values are not
    (validation is then the caller's responsibility, e.g. via :func:`check_vg_moments`).

    Attributes:
        sigma: Brownian volatility. Non-negative.
        nu: Variance rate of the Gamma clock. Non-negative; values at or below
            ``SMALL_NU`` are treated as the Brownian limit.
        theta: Brownian drift under the Gamma clock.
    """

    sigma: ParamValue
    nu: ParamValue
    theta: ParamValue

    def __post_init__(self) -> None:
        values = (self.sigma, self.nu, self.theta)
        if is_traced(*values):
            return
        sigma, nu, theta = (np.asarray(value, dtype=float) for value in values)
        if not np.all(np.isfinite(sigma)) or np.any(sigma < 0.0):
            msg = "VGParams.sigma must be finite and non-negative."
            raise ValueError(msg)
        if not np.all(np.isfinite(nu)) or np.any(nu < 0.0):
            msg = "VGParams.nu must be finite and non-negative."
            raise ValueError(msg)
        if not np.all(np.isfinite(theta)):
            msg = "VGParams.theta must be finite."
            raise ValueError(msg)


register_params_pytree(VGParams, ("sigma", "nu", "theta"))


def _as_arrays(*values: ArrayLike) -> tuple[FloatArray, ...]:
    return tuple(np.broadcast_arrays(*[np.asarray(value, dtype=float) for value in values]))


# --------------------------------------------------------------------------------------
# Backend-generic kernels (NumPy or JAX via ``xp``; no validation, branch-free)
# --------------------------------------------------------------------------------------


def vg_laplace_exponent(z: Numeric, sigma: Numeric, nu: Numeric, theta: Numeric, *, xp: Any = np) -> Numeric:  # noqa: ANN401
    r"""Return the per-year Laplace exponent $\psi(z) = \log E[e^{zX_1}] = -\log\mathcal{D}(z)/\nu$.

    Valid for real or complex ``z`` wherever $\mathcal{D}(z) = 1 - \nu\theta z - \tfrac12\nu\sigma^2 z^2$
    has a well-defined principal logarithm; the cumulant rate is $\kappa(a) = \psi(a)$, the
    characteristic exponent is $\psi(iu)$ and the martingale compensator is $-\psi(1)$. The Brownian
    limit returns $\theta z + \tfrac12\sigma^2 z^2$. Loading a factor by $\beta$ is $z \mapsto \beta z$.

    No validation is performed; the caller must ensure the required moments exist.
    """
    quadratic = theta * z + 0.5 * sigma * sigma * z * z
    active = nu > SMALL_NU
    safe_nu = xp.where(active, nu, 1.0)
    gamma = -xp.log1p(xp.where(active, -safe_nu * quadratic, 0.0)) / safe_nu
    return xp.where(active, gamma, quadratic)


def vg_cf(u: Numeric, tau: Numeric, sigma: Numeric, nu: Numeric, theta: Numeric, *, xp: Any = np) -> Numeric:  # noqa: ANN401
    r"""Return the VG characteristic function $E[e^{iuX_\tau}] = e^{\tau\psi(iu)}$.

    The VG CF has no rotating branch cut on the strip of admissibility (Lord & Kahl, 2010),
    so the principal logarithm inside :func:`vg_laplace_exponent` is continuous in ``u``.
    """
    return xp.exp(tau * vg_laplace_exponent(1j * u, sigma, nu, theta, xp=xp))


def _log1p_remainder_over_x(x: Numeric, xp: Any) -> Numeric:  # noqa: ANN401
    """Evaluate ``(log1p(x) - x) / x`` with its smooth limit at zero."""
    small = xp.abs(x) < 0.01
    z = xp.where(small, x, 0.0)
    series = z * (
        -0.5 + z * (1.0 / 3.0 + z * (-0.25 + z * (0.2 + z * (-1.0 / 6.0 + z * (1.0 / 7.0 + z * (-0.125 + z / 9.0))))))
    )
    direct = (xp.log1p(x) - x) / xp.where(small, 1.0, x)
    return xp.where(small, series, direct)


def vg_control_variance(
    sigma: Numeric,
    nu: Numeric,
    theta: Numeric,
    damping: Numeric,
    *,
    xp: Any = np,  # noqa: ANN401
) -> Numeric:
    r"""Return one VG factor's Joshi-Yang Black control variance rate.

    For compensated log-forward cumulant ``H`` and ``p = 1 + damping``,
    match ``sigma_cv**2 = 2 H(p) / (tau p (p - 1))``. At zero damping,
    use the derivative limit ``2 H'(1) / tau``. See Joshi-Yang (2011),
    Section 3.3, equations (3.4)-(3.5).

    Args:
        sigma: Already-scaled VG diffusion coefficient.
        nu: VG gamma variance rate; values at or below ``SMALL_NU`` use the Gaussian limit.
        theta: Already-scaled VG drift coefficient.
        damping: Non-negative Carr-Madan damping parameter.
        xp: NumPy-compatible array namespace, including ``jax.numpy``.

    Returns:
        Broadcast array of variance rates, including a 0-d array for scalars.
        The caller must validate finite parameters, non-negative ``nu`` and
        damping, and existence of the unit and ``p`` exponential moments.
    """
    sigma_arr = xp.asarray(sigma)
    nu_arr = xp.asarray(nu)
    theta_arr = xp.asarray(theta)
    alpha = xp.asarray(damping)
    sigma2 = sigma_arr * sigma_arr
    active = nu_arr > SMALL_NU
    effective_nu = xp.where(active, nu_arr, 0.0)
    denominator_nu = xp.where(active, nu_arr, 1.0)
    p = 1.0 + alpha
    d = effective_nu * (theta_arr + 0.5 * sigma2)
    a1 = 1.0 - d

    # This form preserves the second-order remainder when nu is small.
    small_d = xp.abs(d) < 0.01
    series_d = xp.where(small_d, d, 0.0)
    numerator = xp.where(
        small_d,
        -d * _log1p_remainder_over_x(-d, xp) + series_d * series_d / a1,
        xp.log1p(-d) + d / a1,
    )
    derivative = numerator / denominator_nu + 0.5 * sigma2 / a1
    c = theta_arr + 0.5 * sigma2 * (p + 1.0)
    q = -effective_nu * alpha * c / a1
    variance = 2.0 / p * (derivative + 0.5 * alpha * sigma2 / a1 + c / a1 * _log1p_remainder_over_x(q, xp))
    return xp.asarray(xp.where(active, variance, sigma2))


# --------------------------------------------------------------------------------------
# NumPy host utilities (validate inputs, raise on invalid regimes)
# --------------------------------------------------------------------------------------


def vg_moment_denominator(sigma: ArrayLike, nu: ArrayLike, theta: ArrayLike, a: ArrayLike) -> FloatArray:
    r"""Return $\mathcal{D}(a) = 1 - \nu\theta a - \tfrac12 \nu\sigma^2 a^2$ (appendix eq. 5)."""
    sigma_arr, nu_arr, theta_arr, a_arr = _as_arrays(sigma, nu, theta, a)
    return 1.0 - nu_arr * theta_arr * a_arr - 0.5 * nu_arr * sigma_arr * sigma_arr * a_arr * a_arr


def check_vg_moments(
    sigma: ArrayLike,
    nu: ArrayLike,
    theta: ArrayLike,
    orders: Sequence[float],
    label: str = "VG factor",
) -> None:
    r"""Raise ``ValueError`` unless $E[e^{aX}]$ is finite for every order ``a``.

    The exponential moment of order ``a`` exists iff $\mathcal{D}(a) > 0$;
    in the Brownian limit every order is admissible.
    """
    sigma_arr, nu_arr, theta_arr = _as_arrays(sigma, nu, theta)
    if any(np.any(~np.isfinite(value)) for value in (sigma_arr, nu_arr, theta_arr)):
        msg = f"{label}: VG parameters must be finite."
        raise ValueError(msg)
    if np.any(sigma_arr < 0.0) or np.any(nu_arr < 0.0):
        msg = f"{label}: sigma and nu must be non-negative."
        raise ValueError(msg)
    gamma = nu_arr > SMALL_NU
    for a in orders:
        denominator = vg_moment_denominator(sigma_arr, nu_arr, theta_arr, a)
        invalid = gamma & (~np.isfinite(denominator) | (denominator <= 0.0))
        if np.any(invalid):
            where = tuple(int(i) for i in np.argwhere(invalid)[0])
            msg = (
                f"{label}: no finite exponential moment of order {a:g} "
                f"(first failure at index {where}, denominator {denominator[where]:g})."
            )
            raise ValueError(msg)


def vg_cumulant(sigma: ArrayLike, nu: ArrayLike, theta: ArrayLike, a: ArrayLike) -> FloatArray:
    r"""Return the per-year cumulant rate $\kappa(a) = -\log\mathcal{D}(a)/\nu$ (appendix eq. 5).

    $E[e^{aX_\tau}] = e^{\tau\kappa(a)}$ when $\mathcal{D}(a) > 0$. The Brownian limit
    returns $\theta a + \tfrac12\sigma^2 a^2$. The martingale compensator is $-\kappa(1)$.
    Raises ``ValueError`` when the required exponential moment does not exist.
    """
    sigma_arr, nu_arr, theta_arr, a_arr = _as_arrays(sigma, nu, theta, a)
    denominator = vg_moment_denominator(sigma_arr, nu_arr, theta_arr, a_arr)
    gamma = nu_arr > SMALL_NU
    if np.any(~np.isfinite(denominator)) or np.any(gamma & (denominator <= 0.0)):
        msg = "The VG factor has no finite exponential moment at the requested order."
        raise ValueError(msg)
    return np.asarray(vg_laplace_exponent(a_arr, sigma_arr, nu_arr, theta_arr), dtype=float)


def solve_esscher_tilt(sigma: ArrayLike, nu: ArrayLike, theta: ArrayLike, premium: ArrayLike) -> FloatArray:
    r"""Solve $\kappa(1+\xi) - \kappa(\xi) - \kappa(1) = \pi$ for the tilt $\xi$ (appendix eq. 13).

    The equation is a quadratic in $\xi$; it is normalised by $1 + e^{\nu\pi}/\mathcal{D}(1)$
    so that all coefficients stay bounded, and the root is selected to be continuous at
    $\pi = 0$. The Brownian limit returns $\pi/\sigma^2$.

    Args:
        sigma: Q Brownian volatility, broadcast with the other inputs.
        nu: Q Gamma variance rate.
        theta: Q Brownian drift.
        premium: Annual excess log expected growth of the unit-loaded factor.

    Returns:
        Broadcast tilt array (0-d for scalar inputs).
    """
    sigma_arr, nu_arr, theta_arr, pi = _as_arrays(sigma, nu, theta, premium)
    check_vg_moments(sigma_arr, nu_arr, theta_arr, (1.0,), label="Esscher tilt")
    gamma = nu_arr > SMALL_NU
    deterministic = (sigma_arr == 0.0) & (~gamma | (theta_arr == 0.0))
    if np.any(deterministic & (pi != 0.0)):
        msg = "A deterministic VG factor cannot carry a nonzero growth premium."
        raise ValueError(msg)
    xi = np.zeros_like(sigma_arr)
    brownian = ~gamma & ~deterministic
    np.divide(pi, sigma_arr * sigma_arr, out=xi, where=brownian)
    active = gamma & ~deterministic & (pi != 0.0)
    if not np.any(active):
        return xi

    # D(a) = 1 - A a - B a^2 with A = nu theta, B = nu sigma^2 / 2.
    a = theta_arr[active] * nu_arr[active]
    b = 0.5 * sigma_arr[active] ** 2 * nu_arr[active]
    log_d1 = np.log1p(-a - b)
    t = nu_arr[active] * pi[active]
    # s = (c - 1) / (c + 1) with c = exp(nu pi) / D(1); s is bounded in (-1, 1).
    s = np.tanh(0.5 * (t - log_d1))
    d1 = np.exp(log_d1)
    # Constant term (1 - exp(nu pi)) / (c + 1), evaluated with non-positive exponentials only.
    positive = t >= 0.0
    c = np.empty_like(t)
    c[positive] = d1[positive] * np.expm1(-t[positive]) / (1.0 + d1[positive] * np.exp(-t[positive]))
    c[~positive] = -d1[~positive] * np.expm1(t[~positive]) / (np.exp(t[~positive]) + d1[~positive])
    aa = b * s
    bb = b + (a + b) * s
    discriminant = np.hypot(np.hypot(a, 2.0 * np.sqrt(b)) * s, b * np.sqrt(np.maximum(0.0, 1.0 - s * s)))
    linear = aa == 0.0
    if np.any(linear & (bb == 0.0)):
        msg = "The requested growth premium is outside the factor's attainable range."
        raise ValueError(msg)
    solution = np.empty_like(t)
    np.divide(-c, bb, out=solution, where=linear)
    rational = ~linear & (bb >= 0.0)
    np.divide(-2.0 * c, bb + discriminant, out=solution, where=rational)
    np.divide(discriminant - bb, 2.0 * aa, out=solution, where=~linear & ~rational)
    xi[active] = solution

    d_xi = vg_moment_denominator(sigma_arr, nu_arr, theta_arr, xi)
    d_shift = vg_moment_denominator(sigma_arr, nu_arr, theta_arr, 1.0 + xi)
    admissible = np.isfinite(xi) & (~gamma | ((d_xi > 0.0) & (d_shift > 0.0)))
    if not np.all(admissible):
        msg = "The requested growth premium is outside the factor's attainable range."
        raise ValueError(msg)
    achieved = (
        vg_cumulant(sigma_arr, nu_arr, theta_arr, 1.0 + xi)
        - vg_cumulant(sigma_arr, nu_arr, theta_arr, xi)
        - vg_cumulant(sigma_arr, nu_arr, theta_arr, 1.0)
    )
    if not np.allclose(achieved, pi, rtol=2.0e-9, atol=2.0e-11):
        msg = "The growth premium equation was not solved to the required accuracy."
        raise ValueError(msg)
    return xi


def apply_esscher_tilt(
    sigma: ArrayLike, nu: ArrayLike, theta: ArrayLike, xi: ArrayLike
) -> tuple[FloatArray, FloatArray, FloatArray]:
    r"""Return the tilted VG parameters $(\sigma_P, \nu, \theta_P)$ (appendix eq. 14).

    $\sigma_P = \sigma/\sqrt{\mathcal{D}(\xi)}$ and
    $\theta_P = (\theta + \sigma^2\xi)/\mathcal{D}(\xi)$; $\nu$ is preserved.
    """
    sigma_arr, nu_arr, theta_arr, xi_arr = _as_arrays(sigma, nu, theta, xi)
    denominator = vg_moment_denominator(sigma_arr, nu_arr, theta_arr, xi_arr)
    denominator = np.where(nu_arr > SMALL_NU, denominator, 1.0)
    if np.any(~np.isfinite(denominator)) or np.any(denominator <= 0.0):
        msg = "The Esscher tilt lies outside the VG exponential moment domain."
        raise ValueError(msg)
    sigma_p = sigma_arr / np.sqrt(denominator)
    theta_p = (theta_arr + sigma_arr * sigma_arr * xi_arr) / denominator
    return sigma_p, nu_arr.copy(), theta_p


def vg_increment(sigma: ArrayLike, theta: ArrayLike, clock: ArrayLike, z: ArrayLike) -> FloatArray:
    r"""Return $\theta H + \sigma\sqrt{H} Z$ for given clocks $H$ and standard normal drivers $Z$."""
    sigma_arr, theta_arr, clock_arr, z_arr = _as_arrays(sigma, theta, clock, z)
    return theta_arr * clock_arr + sigma_arr * np.sqrt(clock_arr) * z_arr


def sample_vg_increment_with_clock(
    sigma: ArrayLike,
    nu: ArrayLike,
    theta: ArrayLike,
    dt: float,
    z: ArrayLike,
    rng: np.random.Generator,
) -> tuple[FloatArray, FloatArray]:
    r"""Sample a VG increment and return its Gamma clock.

    ``z`` supplies the standard normal driver, so correlations with other shocks are
    controlled by the caller. The Brownian limit uses the deterministic clock $H = \Delta$.
    """
    sigma_arr, nu_arr, theta_arr, z_arr = _as_arrays(sigma, nu, theta, z)
    clock = np.full(nu_arr.shape, float(dt))
    gamma = nu_arr > SMALL_NU
    clock[gamma] = rng.gamma(shape=dt / nu_arr[gamma], scale=nu_arr[gamma])
    return vg_increment(sigma_arr, theta_arr, clock, z_arr), clock


def sample_vg_increment(
    sigma: ArrayLike,
    nu: ArrayLike,
    theta: ArrayLike,
    dt: float,
    z: ArrayLike,
    rng: np.random.Generator,
) -> FloatArray:
    r"""Sample $\theta H + \sigma\sqrt{H} Z$ with $H \sim \Gamma(\Delta/\nu, \nu)$ (appendix eq. 15)."""
    increment, _ = sample_vg_increment_with_clock(sigma, nu, theta, dt, z, rng)
    return increment


def vg_clock_pit(nu: ArrayLike, dt: float, clock: ArrayLike) -> FloatArray:
    r"""Map VG Gamma clocks through $F_{\Gamma(\Delta/\nu,\nu)}$.

    For the Brownian-limit branch, the clock is deterministic at ``dt`` and its
    degenerate CDF value is stored as one. Non-degenerate clocks have uniform PITs.
    """
    nu_arr, clock_arr = _as_arrays(nu, clock)
    uniform = np.ones(nu_arr.shape, dtype=float)
    gamma = nu_arr > SMALL_NU
    uniform[gamma] = gammainc(dt / nu_arr[gamma], clock_arr[gamma] / nu_arr[gamma])
    return uniform


def vg_clock_from_pit(nu: ArrayLike, dt: float, uniform: ArrayLike) -> FloatArray:
    r"""Invert :func:`vg_clock_pit`: $H = F^{-1}_{\Gamma(\Delta/\nu,\nu)}(u)$.

    Brownian-limit coordinates return ``dt`` regardless of ``u``. Non-degenerate
    coordinates require ``u`` strictly inside ``(0, 1)`` so the clock is finite and positive.
    """
    nu_arr, u_arr = _as_arrays(nu, uniform)
    if not np.all(np.isfinite(u_arr)) or np.any(u_arr < 0.0) or np.any(u_arr > 1.0):
        msg = "uniform must contain finite values in [0, 1]."
        raise ValueError(msg)
    clock = np.full(nu_arr.shape, float(dt))
    gamma = nu_arr > SMALL_NU
    if np.any(u_arr[gamma] <= 0.0) or np.any(u_arr[gamma] >= 1.0):
        msg = "uniform must lie strictly inside (0, 1) wherever nu exceeds the Brownian limit."
        raise ValueError(msg)
    clock[gamma] = nu_arr[gamma] * gammaincinv(dt / nu_arr[gamma], u_arr[gamma])
    if not np.all(np.isfinite(clock)) or np.any(clock <= 0.0):
        msg = "Inverted Gamma clocks must be finite and positive; check nu and the PIT values."
        raise ValueError(msg)
    return clock
