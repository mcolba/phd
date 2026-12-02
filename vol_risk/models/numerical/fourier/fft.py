"""JAX Carr-Madan FFT call engine from a log-stock characteristic function."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import KW_ONLY, dataclass, field
from functools import lru_cache
from math import ceil, floor, isfinite, log, nextafter, pi
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from vol_risk.models.numerical.control_variates import JaxCallControlVariate

JaxCharacteristicFunction = Callable[[jax.Array], jax.Array]
JaxCallPriceFunction = Callable[[jax.Array], jax.Array]
MAX_AUTO_GRID_SIZE = 1 << 22
logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _log_x64_disabled_warning() -> None:
    """Log the reduced-precision warning at most once per process."""
    msg = "JAX x64 is disabled; the JAX FFT engine will use reduced precision."
    logger.warning(msg)


@dataclass(frozen=True, slots=True)
class JaxFFTCallEngineParams:
    r"""Parameters for a JAX Carr-Madan FFT call engine.

    The fixed ``grid_size`` samples cover the requested strikes with at least
    ``margin = -ln(alias_tol) / tail_rate`` padding. Log-strike spacing is derived
    from this window, so increasing ``grid_size`` extends the frequency cutoff.
    The FFT returns the ``2b``-periodic summation of the damped call $e^{\alpha k} C(k)$
    (Poisson summation; Lee, 2004, J. Comput. Finance 7(3), gives the sampling-error term of
    the Carr-Madan method), so the alias contribution at a strike is bounded by the damped
    call evaluated ``2b - |k|`` away. Without a control variate the damped call decays only as
    $e^{\alpha k}$ for $k \to -\infty$ (Carr & Madan, 1999), which is the default rate. With a
    Black control sharing the forward, the residual decays as $e^{(1 + G + \alpha) k}$ on the
    left and $e^{-(M - 1 - \alpha) k}$ on the right for a model with exponential log-price
    tail rates $G$, $M$; callers with that knowledge pass ``min`` of the two as ``tail_rate``.

    Attributes:
        damping: Carr-Madan damping $\alpha > 0$.
        grid_size: Fixed power-of-two number of FFT samples.
        alias_tol: Target bound on the relative aliasing error used to size the grid.
        tail_rate: Slowest exponential decay rate of the damped call in log-strike;
            ``None`` uses ``damping`` (the uncontrolled worst case).
    """

    damping: float = 0.03
    grid_size: int = 32768
    alias_tol: float = 1.0e-8
    tail_rate: float | None = None

    def __post_init__(self) -> None:
        _validate_positive_finite("damping", self.damping)
        _validate_grid_size(self.grid_size)
        if not isfinite(self.alias_tol) or not 0.0 < self.alias_tol < 1.0:
            msg = "alias_tol must lie in (0, 1)."
            raise ValueError(msg)
        if self.tail_rate is not None:
            _validate_positive_finite("tail_rate", self.tail_rate)

    @property
    def log_strike_margin(self) -> float:
        """Log-strike distance from the window edge required for the aliasing tolerance."""
        rate = self.damping if self.tail_rate is None else self.tail_rate
        margin = -log(self.alias_tol) / rate
        if not isfinite(margin) or margin <= 0.0:
            msg = "The aliasing margin must be finite and positive; adjust alias_tol or tail_rate."
            raise ValueError(msg)
        return margin


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True)
class JaxFFTCallGrid:
    """Precomputed FFT grid with optional construction strikes and their node indices.

    Aligned grids store ``target_strike`` and ``target_indices`` as one-dimensional
    arrays. ``log_strike_step`` is derived during construction; aligned grids
    may have more samples than the supplied minimum size. Grid values are dynamic
    JAX inputs; only ``grid_size`` is static when passed to a compiled function.
    """

    damping: float
    log_strike_step: float
    grid_size: int = field(metadata={"static": True})
    log_strike_half_width: float
    frequency_step: float
    frequency: jax.Array
    shifted_frequency: jax.Array
    log_strike: jax.Array
    strike: jax.Array
    weights: jax.Array
    phase: jax.Array
    denominator: jax.Array
    target_strike: jax.Array | None = None
    target_indices: jax.Array | None = None


def _validate_positive_finite(name: str, value: float) -> None:
    if not isfinite(value) or value <= 0.0:
        msg = f"{name} must be finite and positive."
        raise ValueError(msg)


def _validate_grid_size(grid_size: int) -> None:
    if not isinstance(grid_size, int) or grid_size < 2:
        msg = "grid_size must be an integer greater than one."
        raise ValueError(msg)
    if grid_size & (grid_size - 1):
        msg = "grid_size must be a power of two."
        raise ValueError(msg)


def _as_positive_strikes(strike: ArrayLike | jax.Array) -> jax.Array:
    strike_arr = jnp.asarray(strike, dtype=float)
    if strike_arr.size == 0:
        msg = "strike values must be non-empty."
        raise ValueError(msg)
    if bool(jnp.any(~jnp.isfinite(strike_arr))) or bool(jnp.any(strike_arr <= 0.0)):
        msg = "strike values must be finite and positive."
        raise ValueError(msg)
    return jnp.atleast_1d(strike_arr)


def _padded_log_strike_step(radius: float, margin: float, grid_size: int) -> float:
    """Reserve a right endpoint cell so sampled edges retain the requested padding."""
    step = (radius + margin) / (grid_size // 2 - 1)
    _validate_positive_finite("Resolved log_strike_step", step)
    return nextafter(step, float("inf"))


def _next_power_of_two(n: int) -> int:
    return 1 << (n - 1).bit_length()


def _check_aligned_grid_size(size: float) -> None:
    """Reject excessive aligned grids before allocating or rounding sizing ratios."""
    if size > MAX_AUTO_GRID_SIZE or not isfinite(size):
        msg = (
            f"Automatic aligned FFT grid size exceeds {MAX_AUTO_GRID_SIZE}; "
            "increase alias_tol or tail_rate, or reduce min_grid_size."
        )
        raise ValueError(msg)


def make_jax_fft_call_grid(strike: ArrayLike | jax.Array, params: JaxFFTCallEngineParams) -> JaxFFTCallGrid:
    """Return a fixed-size grid with spacing derived from strikes and aliasing padding.

    For at least four samples, the log-strike lattice stays centered at zero.
    A two-point grid places its samples at the padded strike extremes instead.
    Construction requires concrete strikes; reuse the result inside JAX tracing.
    """
    if not jax.config.read("jax_enable_x64"):
        _log_x64_disabled_warning()

    strike_1d = _as_positive_strikes(strike)
    log_strikes = np.log(np.asarray(strike_1d))
    margin = params.log_strike_margin
    center = 0.0
    if params.grid_size == 2:
        center = float(np.max(log_strikes)) + margin
        step = float(np.ptp(log_strikes)) + 2.0 * margin
        _validate_positive_finite("Resolved log_strike_step", step)
    else:
        step = _padded_log_strike_step(float(np.max(np.abs(log_strikes))), margin, params.grid_size)
    return _make_jax_fft_call_grid(params.damping, step, params.grid_size, log_strike_center=center)


def _make_jax_fft_call_grid(
    damping: float,
    log_strike_step: float,
    grid_size: int,
    log_strike_center: float = 0.0,
    target_strike: jax.Array | None = None,
    target_indices: jax.Array | None = None,
) -> JaxFFTCallGrid:
    """Build FFT arrays from resolved sizes and a possibly shifted log-strike window."""
    width = log_strike_step * grid_size
    _validate_positive_finite("Resolved log-strike window width", width)
    log_strike_half_width = width / 2.0
    frequency_step = 2.0 * pi / width
    max_frequency = frequency_step * (grid_size - 1)
    if not isfinite(frequency_step) or frequency_step <= 0.0 or not isfinite(max_frequency * max_frequency):
        msg = "The resolved FFT frequency range is not representable; adjust alias_tol or tail_rate."
        raise ValueError(msg)
    log_strike_start = log_strike_center - log_strike_half_width
    j_idx = jnp.arange(grid_size, dtype=float)
    frequency = frequency_step * j_idx
    log_strike = log_strike_center + log_strike_step * (j_idx - grid_size // 2)

    # Trapezoid weights: for integrands analytic near the real axis the trapezoid rule is
    # spectrally accurate, whereas Simpson = (4 T_eta - T_2eta) / 3 inherits the T_2eta error.
    weights = jnp.full(grid_size, frequency_step, dtype=float)
    weights = weights.at[0].set(frequency_step / 2.0)

    denominator = damping * damping + damping - frequency * frequency + 1j * (2.0 * damping + 1.0) * frequency

    return JaxFFTCallGrid(
        damping=float(damping),
        log_strike_step=float(log_strike_step),
        grid_size=grid_size,
        log_strike_half_width=float(log_strike_half_width),
        frequency_step=float(frequency_step),
        frequency=frequency,
        shifted_frequency=frequency - 1j * (damping + 1.0),
        log_strike=log_strike,
        strike=jnp.exp(log_strike),
        weights=weights,
        phase=jnp.exp(-1j * log_strike_start * frequency),
        denominator=denominator,
        target_strike=target_strike,
        target_indices=target_indices,
    )


def make_jax_fft_aligned_call_grid(
    strike: ArrayLike | jax.Array,
    *,
    damping: float = 1.25,
    min_grid_size: int = 32768,
    alias_tol: float = 1.0e-8,
    tail_rate: float | None = None,
) -> JaxFFTCallGrid:
    """Construct one maturity's FFT grid containing the supplied log-uniform strikes.

    A central target anchors the window, including for nonzero offsets and even
    target counts. Spacing follows the aliasing margin and minimum size, then
    subdivides target spacing by an integer. The power-of-two size grows when
    the native target spacing needs more samples to retain the margin.

    Args:
        strike: Positive, finite scalar or strictly increasing one-dimensional
            strikes equally spaced in log strike, within floating-point precision.
        damping: Positive Carr-Madan damping.
        min_grid_size: Integer lower bound on FFT length, at least two. The resolved
            power of two is available as ``grid.grid_size``.
        alias_tol: Aliasing target used for window sizing, not a total price tolerance.
        tail_rate: Damped-call tail decay rate; defaults to ``damping``.

    Returns:
        A grid storing ``target_strike`` and integer ``target_indices`` for native
        extraction. Construct outside JAX tracing, once per maturity.

    Raises:
        ValueError: For invalid or irregular strikes, invalid settings, or a grid
            exceeding ``MAX_AUTO_GRID_SIZE``.
    """
    params = JaxFFTCallEngineParams(
        damping=damping,
        alias_tol=alias_tol,
        tail_rate=tail_rate,
    )
    if not isinstance(min_grid_size, int) or min_grid_size < 2:
        msg = "min_grid_size must be an integer greater than one."
        raise ValueError(msg)
    _check_aligned_grid_size(min_grid_size)
    if np.iscomplexobj(strike):
        msg = "Aligned strike values must be real."
        raise TypeError(msg)
    strikes = np.asarray(strike, dtype=float)
    if strikes.ndim > 1 or strikes.size == 0:
        msg = "Aligned strikes must be a non-empty scalar or one-dimensional array for one maturity."
        raise ValueError(msg)
    strikes = np.atleast_1d(strikes)
    if np.any(~np.isfinite(strikes)) or np.any(strikes <= 0.0):
        msg = "strike values must be finite and positive."
        raise ValueError(msg)
    log_strikes = np.log(strikes)
    size = max(4, _next_power_of_two(min_grid_size))
    _check_aligned_grid_size(size)
    middle = strikes.size // 2
    max_offset = max(middle, strikes.size - 1 - middle)
    radius = float(np.max(np.abs(log_strikes - log_strikes[middle])))
    margin = params.log_strike_margin
    step = _padded_log_strike_step(radius, margin, size)
    stride = 1
    if strikes.size > 1:
        spacing = float((log_strikes[-1] - log_strikes[0]) / (strikes.size - 1))
        tolerance = 32.0 * np.finfo(float).eps * max(1.0, float(np.max(np.abs(log_strikes))))
        if np.any(np.diff(log_strikes) <= 0.0) or not np.allclose(
            log_strikes,
            log_strikes[0] + spacing * np.arange(strikes.size),
            rtol=0.0,
            atol=tolerance,
        ):
            msg = "Aligned strikes must be strictly increasing and equally spaced in log strike."
            raise ValueError(msg)
        stride = max(1, floor(spacing / step))
        step = spacing / stride
        _validate_positive_finite("Resolved log_strike_step", step)
        padding_steps = margin / step
        _check_aligned_grid_size(2 * (max_offset * stride + padding_steps) + 2)
        padding = max(1, ceil(padding_steps))
        size = max(size, _next_power_of_two(2 * (max_offset * stride + padding) + 2))
        _check_aligned_grid_size(size)
    if not jax.config.read("jax_enable_x64"):
        _log_x64_disabled_warning()
    indices = size // 2 + (np.arange(strikes.size) - middle) * stride
    return _make_jax_fft_call_grid(
        damping,
        step,
        size,
        log_strike_center=float(log_strikes[middle]),
        target_strike=jnp.array(strikes, copy=True),
        target_indices=jnp.asarray(indices),
    )


def _check_grid_matches_params(params: JaxFFTCallEngineParams, grid: JaxFFTCallGrid) -> None:
    if params.damping != grid.damping:
        msg = "grid damping does not match params.damping."
        raise ValueError(msg)
    if params.grid_size != grid.grid_size:
        msg = "grid grid_size does not match params.grid_size."
        raise ValueError(msg)


def check_strikes_in_grid(strike: ArrayLike | jax.Array, grid: JaxFFTCallGrid) -> None:
    """Raise if concrete strikes fall outside the grid; ``jnp.interp`` would clamp them silently.

    Skipped when the strikes or the grid are traced so it can sit on ``jit``-compatible paths.
    The comparison runs on the host because ``jnp`` ops are staged inside a trace even for
    concrete values.
    """
    if isinstance(strike, jax.core.Tracer) or isinstance(grid.strike, jax.core.Tracer):
        return
    strike_arr = np.asarray(strike, dtype=float)
    if strike_arr.size == 0:
        return
    grid_strike = np.asarray(grid.strike)
    lower, upper = float(grid_strike[0]), float(grid_strike[-1])
    if np.any(strike_arr < lower) or np.any(strike_arr > upper):
        msg = (
            f"strike values must lie within the FFT grid [{lower:.6g}, {upper:.6g}]; "
            f"got [{float(strike_arr.min()):.6g}, {float(strike_arr.max()):.6g}]."
        )
        raise ValueError(msg)


def _fft_call_price_from_cf(
    cf: JaxCharacteristicFunction,
    strike: ArrayLike | jax.Array,
    disc: ArrayLike | jax.Array,
    params: JaxFFTCallEngineParams | None,
    grid: JaxFFTCallGrid,
    control: JaxCallControlVariate | None = None,
) -> jax.Array:
    """Return discounted European call prices by JAX Carr-Madan FFT."""
    if params is not None:
        _check_grid_matches_params(params=params, grid=grid)
    check_strikes_in_grid(strike, grid)
    return fft_call_price_on_grid(cf=cf, strike=strike, disc=disc, grid=grid, control=control)


def fft_call_price_on_grid(
    cf: JaxCharacteristicFunction,
    strike: ArrayLike | jax.Array,
    disc: ArrayLike | jax.Array,
    grid: JaxFFTCallGrid,
    control: JaxCallControlVariate | None = None,
) -> jax.Array:
    """Traceable Carr-Madan call pricing, with native lookup for construction targets.

    Strikes must lie within ``[grid.strike[0], grid.strike[-1]]``; callers with concrete
    strikes should validate with :func:`check_strikes_in_grid` first. Exact matches
    to an aligned grid's ``target_strike`` use its stored indices, including scalar,
    reordered and mixed requests. Other strikes retain linear strike interpolation.
    Use :func:`fft_call_price_at_grid_targets` to avoid runtime matching in ``vmap``.
    Native lookup treats construction strikes as fixed keys: model-parameter
    derivatives are supported, but query-strike derivatives at those keys are not.
    Use a standard grid when differentiating with respect to requested strikes.
    """
    strike_arr = jnp.asarray(strike)
    fft_result = _fft_call_transform(cf, disc, grid, control)
    if grid.target_strike is None or grid.target_indices is None:
        return _interpolate_fft_call_price(fft_result, strike_arr, grid, control)

    if not isinstance(strike_arr, jax.core.Tracer) and not isinstance(grid.target_strike, jax.core.Tracer):
        host_positions = np.clip(
            np.searchsorted(np.asarray(grid.target_strike), np.asarray(strike_arr)), 0, grid.target_strike.size - 1
        )
        host_matches = np.asarray(strike_arr) == np.asarray(grid.target_strike)[host_positions]
        host_indices = grid.target_indices[jnp.asarray(host_positions)]
        if np.all(host_matches):
            return _indexed_fft_call_price(fft_result, strike_arr, host_indices, grid, control)
        interpolated = _interpolate_fft_call_price(fft_result, strike_arr, grid, control)
        return jnp.where(
            host_matches, _indexed_fft_call_price(fft_result, strike_arr, host_indices, grid, control), interpolated
        )

    positions = jnp.clip(jnp.searchsorted(grid.target_strike, strike_arr), 0, grid.target_strike.size - 1)
    matches = strike_arr == grid.target_strike[positions]
    indices = grid.target_indices[positions]

    def interpolate() -> jax.Array:
        interpolated = _interpolate_fft_call_price(fft_result, strike_arr, grid, control)
        return jnp.where(matches, _indexed_fft_call_price(fft_result, strike_arr, indices, grid, control), interpolated)

    return jax.lax.cond(
        jnp.all(matches),
        lambda: _indexed_fft_call_price(fft_result, strike_arr, indices, grid, control),
        interpolate,
    )


def _fft_call_transform(
    cf: JaxCharacteristicFunction,
    disc: ArrayLike | jax.Array,
    grid: JaxFFTCallGrid,
    control: JaxCallControlVariate | None,
) -> jax.Array:
    """Evaluate the shared controlled transform once before extracting prices."""
    disc_arr = jnp.asarray(disc)
    phi = cf(grid.shifted_frequency)
    if control is not None:
        phi = phi - control.cf(grid.shifted_frequency)

    fft_input = grid.phase * grid.weights * disc_arr * phi / grid.denominator
    return jnp.fft.fft(fft_input)


def _indexed_fft_call_price(
    fft_result: jax.Array,
    strike: jax.Array,
    indices: jax.Array,
    grid: JaxFFTCallGrid,
    control: JaxCallControlVariate | None,
) -> jax.Array:
    """Recover damped residuals and the exact control at selected grid nodes."""
    price = jnp.exp(-grid.damping * grid.log_strike[indices]) * jnp.real(fft_result[indices]) / jnp.pi
    return price if control is None else price + control.call_price(strike)


def fft_call_price_at_grid_targets(
    cf: JaxCharacteristicFunction,
    disc: ArrayLike | jax.Array,
    grid: JaxFFTCallGrid,
    control: JaxCallControlVariate | None = None,
) -> jax.Array:
    """Price an aligned grid's construction strikes by cached indices, without matching.

    Safe to close over a precomputed grid inside ``jax.jit`` and ``jax.vmap``.
    The construction strikes and indices remain fixed; model parameters may vary
    and be differentiated. Returns a one-dimensional array in construction order.
    """
    if grid.target_strike is None or grid.target_indices is None:
        msg = "Native target pricing requires a grid from make_jax_fft_aligned_call_grid."
        raise ValueError(msg)
    fft_result = _fft_call_transform(cf, disc, grid, control)
    return _indexed_fft_call_price(fft_result, grid.target_strike, grid.target_indices, grid, control)


def _interpolate_fft_call_price(
    fft_result: jax.Array,
    strike_arr: jax.Array,
    grid: JaxFFTCallGrid,
    control: JaxCallControlVariate | None,
) -> jax.Array:
    """Interpolate residual and control at common nodes for off-target requests."""
    call_grid = jnp.exp(-grid.damping * grid.log_strike) * jnp.real(fft_result) / jnp.pi
    call_price = jnp.interp(strike_arr, grid.strike, call_grid)

    if control is not None:
        upper = jnp.clip(jnp.searchsorted(grid.strike, strike_arr, side="right"), 1, grid.grid_size - 1)
        lower_strike, upper_strike = grid.strike[upper - 1], grid.strike[upper]
        weight = jnp.clip((strike_arr - lower_strike) / (upper_strike - lower_strike), 0.0, 1.0)
        lower_control = control.call_price(lower_strike)
        upper_control = control.call_price(upper_strike)
        # Interpolating the control at the same nodes reconstructs interp(residual + control),
        # so the interpolation error scales with the model's own convexity rather than the
        # control's. Adding the exact control price instead leaves an error proportional to the
        # Black density, which exceeds deep-OTM model prices and turns them negative.
        call_price = call_price + (lower_control + weight * (upper_control - lower_control))

    return call_price


@dataclass(frozen=True, slots=True)
class JaxFFTCallEngine:
    """JAX Carr-Madan FFT call engine compatible with ``jax.jit`` and ``jax.vmap``.

    With ``grid`` supplied, construction is skipped and ``__call__`` is traceable.
    Omitted ``params`` use the supplied grid's resolved settings; explicitly supplied
    parameters are checked for consistency. Without a grid, omitted parameters use
    :class:`JaxFFTCallEngineParams` defaults and construction requires concrete strikes.
    """

    cf: JaxCharacteristicFunction
    disc: ArrayLike | jax.Array
    _: KW_ONLY
    control: JaxCallControlVariate | None = None
    params: JaxFFTCallEngineParams | None = None
    grid: JaxFFTCallGrid | None = None

    def __call__(self, strike: ArrayLike | jax.Array) -> jax.Array:
        grid = self.grid
        if grid is None:
            grid = make_jax_fft_call_grid(strike=strike, params=self.params or JaxFFTCallEngineParams())
        return _fft_call_price_from_cf(
            cf=self.cf,
            strike=strike,
            disc=self.disc,
            params=self.params,
            grid=grid,
            control=self.control,
        )
