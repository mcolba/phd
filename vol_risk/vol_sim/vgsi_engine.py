r"""VGSI index/single-name option generator with additive VG codebooks and Esscher-tilted P returns.

Implements the synthetic data generator of the appendix: the Carr--Madan (2012) factor codebook priced
with Azzone--Baviera (2022) additive VG term structures, a diagonal VAR(1) for transformed parameter
states and inverse Esscher tilts of the one-step factor laws from Q to P for the spot returns.

Notation: index spot $I$, name spots $S_j$, loadings $\beta_j$, premia $\pi$, tilts $\xi$, Q compensators
$\omega$ and $\lambda_j$, state $x = (\log(v_0-v_{\min}), \log\bar k, \log\bar\eta,
\log(v_\infty-v_{\min}))$ per factor, with $v_{\min}=\texttt{vol\_floor}^2$.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, TypeAlias

import numpy as np

from vol_risk.models.black76 import implied_black_vol_otm
from vol_risk.models.linear import make_simple_linear_market
from vol_risk.models.vg_base import (
    VGParams,
    apply_esscher_tilt,
    check_vg_moments,
    sample_vg_increment_with_clock,
    solve_esscher_tilt,
    vg_clock_from_pit,
    vg_clock_pit,
    vg_cumulant,
    vg_increment,
)
from vol_risk.models.vg_term import AdditiveVGScaling, params_from_reference, vg_params_at_tau
from vol_risk.models.vgsi import (
    VGSI_FFT_DEFAULT_DAMPING,
    VGSIParams,
    warn_vgsi_fft_moment_condition,
)
from vol_risk.utils.validation import finite_array, non_negative_int, positive_int
from vol_risk.vol_sim.var import VAR, VARParams, compose
from vol_risk.vol_sim.vgsi_fft import VGSIFFTParams, make_surface_pricer, surface_tail_rates
from vol_risk.vol_sim.vgsi_shocks import (
    MarketShockDraw,
    ResidualDependenceConfig,
    draw_market_shocks_with_innovations,
    market_shocks_from_innovations,
)
from vol_risk.vol_surface.moneyness import MoneynessGrid

if TYPE_CHECKING:
    from collections.abc import Mapping

    from numpy.typing import ArrayLike, NDArray

    FloatArray: TypeAlias = NDArray[np.float64]

log = logging.getLogger(__name__)

_N_FACTOR_STATE = 4
_DEFAULT_VOL_FLOOR = 0.05

# Defaults follow the best-tested realism configuration ``balanced_fine_001`` in
# ``results/vgsi_realism_relaxed/report.html`` (rounded). The previous appendix baseline is
# kept in the trailing comments. Shock order per block: (u_v0, u_k_bar, u_eta_bar, u_v_inf, Z).
_INDEX_CORR = (
    (1.0, 0.0, 0.0, 0.6, -0.9),  # was (1.0, 0.0, 0.0, 0.7, 0.6)
    (0.0, 1.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 0.0, 0.0),
    (0.6, 0.0, 0.0, 1.0, -0.6),  # was (0.7, 0.0, 0.0, 1.0, 0.2)
    (-0.9, 0.0, 0.0, -0.6, 1.0),  # was (0.6, 0.0, 0.0, 0.2, 1.0)
)
_RESIDUAL_CORR = (
    (1.0, 0.0, 0.0, 0.0, -0.7),  # was (1.0, 0.0, 0.0, 0.9, 0.6)
    (0.0, 1.0, 0.0, 0.0, 0.0),  # was (0.0, 1.0, 0.0, 0.0, 0.0)
    (0.0, 0.0, 1.0, 0.0, 0.0),  # was (0.0, 0.0, 1.0, 0.0, 0.0)
    (0.0, 0.0, 0.0, 1.0, -0.4),  # was (0.9, 0.0, 0.0, 1.0, 0.2)
    (-0.7, 0.0, 0.0, -0.4, 1.0),  # was (0.6, 0.0, 0.0, 0.2, 1.0)
)


# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------


def _var_params_from_factor(settings: Mapping[str, ArrayLike]) -> VARParams:
    """Restore explicit scales and correlation from an older combined shock factor."""
    if not {"intercept", "coefficients"} <= set(settings) <= {"intercept", "coefficients", "shock_factor"}:
        msg = "Factor-based dynamics must contain intercept, coefficients and optionally shock_factor."
        raise ValueError(msg)
    params = VARParams(intercept=settings["intercept"], a=settings["coefficients"])
    factor = np.asarray(settings.get("shock_factor", np.eye(params.n_series)))
    if np.iscomplexobj(factor):
        msg = "Archived shock_factor must contain real values."
        raise TypeError(msg)
    factor = np.asarray(factor, dtype=float)
    if (
        factor.ndim != 2
        or factor.shape[0] != factor.shape[1]
        or factor.shape[0] < params.n_series
        or not np.all(np.isfinite(factor))
    ):
        msg = "Archived shock_factor must be finite and square with dimension >= n_series."
        raise ValueError(msg)
    scales = np.linalg.norm(factor, axis=1)
    if not np.all(np.isfinite(scales)) or not np.allclose(scales[params.n_series :], 1.0, rtol=0.0, atol=1.0e-12):
        msg = "Archived shock_factor must have finite row scales and unit-variance extra shocks."
        raise ValueError(msg)
    positive = scales > 0.0
    normalized = np.zeros_like(factor)
    np.divide(factor, scales[:, np.newaxis], out=normalized, where=positive[:, np.newaxis])
    corr = normalized @ normalized.T
    np.fill_diagonal(corr, 1.0)
    try:
        np.linalg.cholesky(corr)
    except np.linalg.LinAlgError as exc:
        msg = "Archived shock_factor has dependent nonzero rows; it cannot produce a positive-definite corr."
        raise ValueError(msg) from exc
    return VARParams(intercept=params.intercept, a=params.a, d=scales[: params.n_series], corr=corr)


def var_params_from_settings(settings: Mapping[str, ArrayLike]) -> VARParams:
    """Read explicit VAR parameters or convert older diagonal/factor representations."""
    if "coefficients" in settings:
        return _var_params_from_factor(settings)
    if "intercept" in settings:
        return VARParams(**settings)
    if set(settings) != {"a", "d", "corr"}:
        msg = "Legacy dynamics must contain exactly a, d and corr."
        raise ValueError(msg)
    a = np.asarray(settings["a"], dtype=float)
    if a.ndim != 1 or a.size == 0:
        msg = "Legacy a must be a non-empty one-dimensional sequence."
        raise ValueError(msg)
    if not np.all(np.isfinite(a)) or np.any(a < 0.0) or np.any(a > 1.0):
        msg = "a must contain finite values in [0, 1]."
        raise ValueError(msg)
    return VARParams(intercept=np.zeros(a.size), a=np.diag(a)[np.newaxis, :, :], d=settings["d"], corr=settings["corr"])


@dataclass(frozen=True, slots=True)
class FactorConfig:
    r"""One VG factor: reference Q slice, long-run variance, growth premium and P state dynamics.

    Attributes:
        reference: VG parameters at the engine's reference maturity ``tau_ref``.
        v_inf: Long-run forward variance $v_\infty$.
        premium: Annual growth premium $\pi$ of the unit-loaded factor (appendix eq. 13).
        dynamics: VAR(1) parameters for deviations from the reference state
            $(\log(v_0-v_{\min}), \log\bar k, \log\bar\eta, \log(v_\infty-v_{\min}))$,
            with one extra correlated standard-normal return shock $Z$.
    """

    reference: VGParams
    v_inf: float
    premium: float
    dynamics: VARParams

    def __post_init__(self) -> None:
        if not isinstance(self.dynamics, VARParams):
            msg = "dynamics must be VARParams."
            raise TypeError(msg)
        if self.dynamics.order != 1 or self.dynamics.n_series != _N_FACTOR_STATE:
            msg = "dynamics must be order one with four state coordinates."
            raise ValueError(msg)
        if self.dynamics.n_shocks != _N_FACTOR_STATE + 1:
            msg = "dynamics must have one extra return shock after the four state innovations."
            raise ValueError(msg)
        if not np.isfinite(self.v_inf) or self.v_inf <= 0.0:
            msg = "v_inf must be finite and positive."
            raise ValueError(msg)
        if not np.isfinite(self.premium):
            msg = "premium must be finite."
            raise ValueError(msg)


def default_index_factor() -> FactorConfig:
    """Return the best-tested index factor (``balanced_fine_001``)."""
    return FactorConfig(
        reference=VGParams(sigma=0.18, nu=0.05, theta=-0.4),  # was VGParams(sigma=0.20, nu=0.05, theta=-0.30)
        v_inf=0.20**2,  # was 0.04
        premium=0.05,
        dynamics=var_params_from_settings(
            {"a": (0.995, 0.995, 0.995, 0.986), "d": (0.13, 0.07, 0.07, 0.06), "corr": _INDEX_CORR}
        ),
    )


def default_residual_factor() -> FactorConfig:
    """Return the best-tested idiosyncratic factor (``balanced_fine_001``)."""
    return FactorConfig(
        reference=VGParams(sigma=0.25, nu=0.30, theta=-0.05),  # was VGParams(sigma=0.25, nu=0.4, theta=-0.05)
        v_inf=0.28**2,  # was 0.09
        premium=0.02,
        dynamics=var_params_from_settings(
            {"a": (0.993, 0.992, 0.990, 0.983), "d": (0.16, 0.08, 0.22, 0.08), "corr": _RESIDUAL_CORR}
        ),
    )


def _default_grid() -> MoneynessGrid:
    return MoneynessGrid(
        moneyness=tuple(float(value) for value in np.linspace(-0.5, 0.5, 15)),
        taus=tuple(m / 12.0 for m in (1, 2, 3, 6, 9, 12, 18)),
        moneyness_type="lkft",
    )


def _check_fft_settings(fft: object, n_taus: int) -> None:
    """Validate the unified FFT policy against the surface maturity grid."""
    if not isinstance(fft, VGSIFFTParams):
        msg = "fft must be a VGSIFFTParams instance."
        raise TypeError(msg)
    if fft.decay_policy == "fixed" and len(fft.fixed_tail_rates or ()) != n_taus:
        msg = "fft.fixed_tail_rates must contain one rate per configured grid maturity."
        raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class VGSIEngineConfig:
    r"""Configuration of the VGSI generator.

    Defaults follow the best-tested realism configuration ``balanced_fine_001`` of
    ``results/vgsi_realism_relaxed/report.html`` (rounded; previous appendix baseline in comments).

    Attributes:
        index: Index factor $X$.
        residuals: One idiosyncratic factor $Y_j$ per single name.
        residual_dependence: Optional shared scale for the residual $v_0$ innovations.
        beta: Loadings $\beta_j \ge 0$, one per name, shared between P and Q.
        scaling: Additive VG exponents and timescale common to all factors.
        tau_ref: Maturity at which ``reference`` VG slices are specified.
        spot: Common initial spot of the index and all names.
        r: Risk-free rate; ``q_idx`` and ``q_sn`` are the index and single-name dividend yields.
        dt: Step size $\Delta$ in years; VAR(1) coefficients are per step.
        n_steps: Number of steps; ``n_paths`` paths; ``seed`` for ``numpy.random.default_rng``.
        grid: Output ``(moneyness, tau)`` grid for implied-volatility surfaces.
        fft: Carr--Madan FFT settings for the JAX pricer.
        vol_floor: Non-negative volatility floor shared by all factors; both variance coordinates
            decode as ``vol_floor**2 + exp(x)``. Reference slices retain their original values.
    """

    index: FactorConfig = field(default_factory=default_index_factor)
    residuals: tuple[FactorConfig, ...] = field(default_factory=lambda: (default_residual_factor(),))
    residual_dependence: ResidualDependenceConfig = field(default_factory=ResidualDependenceConfig)
    beta: tuple[float, ...] = (1.0,)  # was (0.8,)
    scaling: AdditiveVGScaling = field(default_factory=lambda: AdditiveVGScaling(variance_timescale=1))
    tau_ref: float = 1.0 / 24.0
    spot: float = 100.0
    r: float = 0.0
    q_idx: float = 0.0
    q_sn: float = 0.0
    dt: float = 1.0 / 252.0  # was 1.0 / 365.0
    n_steps: int = 252
    n_paths: int = 1000
    seed: int | None = 0
    grid: MoneynessGrid = field(default_factory=_default_grid)
    fft: VGSIFFTParams = field(
        default_factory=lambda: VGSIFFTParams(
            damping=VGSI_FFT_DEFAULT_DAMPING,
            base_grid_size=65536,
        )
    )
    vol_floor: float = _DEFAULT_VOL_FLOOR

    def __post_init__(self) -> None:
        if not self.residuals:
            msg = "residuals must contain at least one factor."
            raise ValueError(msg)
        beta = np.asarray(self.beta, dtype=float)
        if beta.shape != (self.n_names,) or not np.all(np.isfinite(beta)) or np.any(beta < 0.0):
            msg = "beta must contain one finite non-negative loading per residual factor."
            raise ValueError(msg)
        for name in ("n_steps", "n_paths"):
            positive_int(getattr(self, name), name)
        for name in ("tau_ref", "spot", "dt"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0.0:
                msg = f"{name} must be finite and positive."
                raise ValueError(msg)
        for name in ("r", "q_idx", "q_sn"):
            if not np.isfinite(getattr(self, name)):
                msg = f"{name} must be finite."
                raise ValueError(msg)
        _check_fft_settings(self.fft, len(self.grid.taus))
        _variance_floor(self.vol_floor)
        self._check_residual_dependence()
        self._check_baseline_moments()

    @property
    def n_names(self) -> int:
        """Return the number of single names."""
        return len(self.residuals)

    @property
    def n_state(self) -> int:
        """Return the state dimension ``4 (1 + n_names)``."""
        return _N_FACTOR_STATE * (1 + self.n_names)

    def _check_residual_dependence(self) -> None:
        """Validate the shared-NIG state and exponential-moment restrictions."""
        if not isinstance(self.residual_dependence, ResidualDependenceConfig):
            msg = "residual_dependence must be a ResidualDependenceConfig instance."
            raise TypeError(msg)
        if self.residual_dependence.distribution == "gaussian":
            return

        d_v0 = []
        for j, factor in enumerate(self.residuals):
            transition_row = factor.dynamics.a[0, 0]
            if np.any(transition_row[1:] != 0.0):
                msg = f"shared_nig requires residual {j} v0 to be autonomous with no off-diagonal transitions."
                raise ValueError(msg)
            if abs(transition_row[0]) >= 1.0:
                msg = f"shared_nig requires residual {j} v0 to be stable with abs(a_v0) < 1."
                raise ValueError(msg)
            d_v0.append(float(factor.dynamics.d[0]))

        threshold = 4.0 * max(scale * scale for scale in d_v0)
        if self.residual_dependence.inverse_gaussian_shape <= threshold:
            msg = (
                "shared_nig requires inverse_gaussian_shape > "
                f"4 * max(residual d_v0**2) = {threshold:g} for finite first and second exponential moments."
            )
            raise ValueError(msg)

    def _check_baseline_moments(self) -> None:
        """Verify the required Q exponential moments at the state mean for ``dt`` and every output maturity."""
        taus = np.asarray((self.dt, *self.grid.taus))
        factors = decode_state(state_mean(self), self.n_names, vol_floor=self.vol_floor)
        si, ni, ti = np.moveaxis(_vg_at_tau(factors[0], taus, self.scaling), -1, 0)
        check_vg_moments(si, ni, ti, orders=(1.0, *self.beta), label="index factor at the state mean")
        for j in range(self.n_names):
            sr, nr, tr = np.moveaxis(_vg_at_tau(factors[1 + j], taus, self.scaling), -1, 0)
            check_vg_moments(sr, nr, tr, orders=(1.0,), label=f"residual factor {j} at the state mean")


# --------------------------------------------------------------------------------------
# State codec
# --------------------------------------------------------------------------------------


def _variance_floor(vol_floor: float) -> float:
    """Validate the volatility floor and return its squared variance floor."""
    if not np.isfinite(vol_floor) or vol_floor < 0.0:
        msg = "vol_floor must be finite and non-negative."
        raise ValueError(msg)
    v_min = float(vol_floor) * float(vol_floor)
    if not np.isfinite(v_min):
        msg = "vol_floor**2 must be finite."
        raise ValueError(msg)
    return v_min


def state_mean(config: VGSIEngineConfig) -> FloatArray:
    r"""Encode the reference parameters as $\mu_x$, using log excess variance for $v_0,v_\infty$."""
    factors = (config.index, *config.residuals)
    v_min = _variance_floor(config.vol_floor)
    rows = []
    for j, factor in enumerate(factors):
        params = params_from_reference(factor.reference, config.tau_ref, factor.v_inf, config.scaling).as_array()
        if np.any(params[[0, 3]] <= v_min):
            label = "index factor" if j == 0 else f"residual factor {j - 1}"
            msg = f"{label}: initial v0 and v_inf must exceed vol_floor**2 ({v_min:g})."
            raise ValueError(msg)
        params[[0, 3]] -= v_min
        rows.append(np.log(params))
    return np.concatenate(rows)


def decode_state(x: ArrayLike, n_names: int, *, vol_floor: float = _DEFAULT_VOL_FLOOR) -> FloatArray:
    """Decode ``(..., n_state)`` to ``(..., 1 + n_names, 4)``, adding ``vol_floor**2`` to both variances."""
    positive_int(n_names, "n_names")
    v_min = _variance_floor(vol_floor)
    x_arr = np.asarray(x, dtype=float)
    if x_arr.ndim < 1 or x_arr.shape[-1] != _N_FACTOR_STATE * (1 + n_names):
        msg = f"states must have trailing dimension {_N_FACTOR_STATE * (1 + n_names)}."
        raise ValueError(msg)
    if not np.all(np.isfinite(x_arr)):
        msg = "states must contain only finite coordinates."
        raise ValueError(msg)
    with np.errstate(over="ignore", under="ignore"):
        factors = np.exp(x_arr).reshape(*x_arr.shape[:-1], 1 + n_names, _N_FACTOR_STATE)
    factors[..., [0, 3]] += v_min
    if not np.all(np.isfinite(factors)) or np.any(factors <= 0.0):
        msg = "Decoded factor parameters must be finite and strictly positive."
        raise ValueError(msg)
    return factors


def _vg_at_tau(factors: FloatArray, tau: FloatArray, scaling: AdditiveVGScaling) -> FloatArray:
    """Return VG triples ``(..., n_tau, 3)`` for factor parameters ``(..., 4)`` and maturities ``(n_tau,)``."""
    v0, k_bar, eta_bar, v_inf = (factors[..., i, None] for i in range(_N_FACTOR_STATE))
    return np.stack(vg_params_at_tau(v0, k_bar, eta_bar, v_inf, tau, scaling), axis=-1)


# --------------------------------------------------------------------------------------
# Esscher return step
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FactorLaws:
    """Reconstructible Q/P VG triples and Esscher tilts for one requested horizon."""

    index_q: FloatArray
    index_p: FloatArray
    index_xi: FloatArray
    residual_q: FloatArray
    residual_p: FloatArray
    residual_xi: FloatArray


def factor_laws(config: VGSIEngineConfig, states: ArrayLike, *, tau: float | None = None) -> FactorLaws:
    """Construct factor laws from ``states (..., n_state)`` without sampling or consuming RNG state."""
    horizon = config.dt if tau is None else tau
    if isinstance(horizon, (bool, np.bool_)) or np.ndim(horizon) != 0 or not np.isfinite(horizon) or horizon <= 0.0:
        msg = "tau must be a finite positive scalar."
        raise ValueError(msg)
    factors = decode_state(states, config.n_names, vol_floor=config.vol_floor)
    taus = np.asarray([horizon], dtype=float)
    index_q = _vg_at_tau(factors[..., 0, :], taus, config.scaling)[..., 0, :]
    residual_q = _vg_at_tau(factors[..., 1:, :], taus, config.scaling)[..., 0, :]
    si, ni, ti = np.moveaxis(index_q, -1, 0)
    sr, nr, tr = np.moveaxis(residual_q, -1, 0)
    check_vg_moments(si, ni, ti, orders=(1.0, *config.beta), label="index Q law")
    check_vg_moments(sr, nr, tr, orders=(1.0,), label="residual Q laws")
    index_xi = solve_esscher_tilt(si, ni, ti, config.index.premium)
    residual_xi = solve_esscher_tilt(sr, nr, tr, [f.premium for f in config.residuals])
    index_p = apply_esscher_tilt(si, ni, ti, index_xi)
    residual_p = apply_esscher_tilt(sr, nr, tr, residual_xi)
    check_vg_moments(*index_p, orders=tuple(config.beta), label="index P law")
    return FactorLaws(
        index_q=index_q,
        index_p=np.stack(index_p, axis=-1),
        index_xi=index_xi,
        residual_q=residual_q,
        residual_p=np.stack(residual_p, axis=-1),
        residual_xi=residual_xi,
    )


@dataclass(frozen=True, slots=True)
class EsscherStep:
    """One-step log returns and the Q/P factor laws that generated them (appendix eq. 12-16)."""

    index_return: FloatArray
    name_return: FloatArray
    index_q: FloatArray
    index_p: FloatArray
    index_xi: FloatArray
    residual_q: FloatArray
    residual_p: FloatArray
    residual_xi: FloatArray
    vg_clock_uniform: FloatArray


def _esscher_step(
    config: VGSIEngineConfig,
    laws: FactorLaws,
    z_index: FloatArray,
    z_residual: FloatArray,
    index_clock: FloatArray,
    residual_clock: FloatArray,
) -> EsscherStep:
    """Assemble P log returns from factor laws, Gaussian drivers and Gamma clocks."""
    beta = np.asarray(config.beta, dtype=float)
    si, ni, ti = np.moveaxis(laws.index_q, -1, 0)
    sr, nr, tr = np.moveaxis(laws.residual_q, -1, 0)
    omega_index = -vg_cumulant(si, ni, ti, 1.0)
    lambda_name = -vg_cumulant(si[:, None], ni[:, None], ti[:, None], beta) - vg_cumulant(sr, nr, tr, 1.0)

    p_index = np.moveaxis(laws.index_p, -1, 0)
    p_residual = np.moveaxis(laws.residual_p, -1, 0)
    dx = vg_increment(p_index[0], p_index[2], index_clock, z_index)
    dy = vg_increment(p_residual[0], p_residual[2], residual_clock, z_residual)
    clock_uniform = np.concatenate(
        (
            vg_clock_pit(p_index[1], config.dt, index_clock)[:, np.newaxis],
            vg_clock_pit(p_residual[1], config.dt, residual_clock),
        ),
        axis=1,
    )
    return EsscherStep(
        index_return=(config.r - config.q_idx + omega_index) * config.dt + dx,
        name_return=(config.r - config.q_sn + lambda_name) * config.dt + beta * dx[:, None] + dy,
        index_q=laws.index_q,
        index_p=laws.index_p,
        index_xi=laws.index_xi,
        residual_q=laws.residual_q,
        residual_p=laws.residual_p,
        residual_xi=laws.residual_xi,
        vg_clock_uniform=clock_uniform,
    )


def esscher_return_step(
    config: VGSIEngineConfig,
    x: FloatArray,
    z_index: FloatArray,
    z_residual: FloatArray,
    rng: np.random.Generator,
) -> EsscherStep:
    r"""Generate one step of P returns from the current Q codebook.

    The state fixes the Q VG laws at $\tau = \Delta$; each factor is tilted to P by its growth
    premium, sampled with the supplied Gaussian drivers, and combined with the Q compensators
    $\omega(1)$ and $\lambda_j = \omega(\beta_j) + \omega_j(1)$.

    Args:
        config: Engine configuration.
        x: States, shape ``(n_paths, n_state)``.
        z_index: Standard normal index drivers, shape ``(n_paths,)``.
        z_residual: Standard normal residual drivers, shape ``(n_paths, n_names)``.
        rng: Generator for the Gamma clocks.

    Returns:
        Returns and per-factor Q/P VG triples ``(sigma, nu, theta)`` plus tilts.
    """
    laws = factor_laws(config, x)
    p_index = np.moveaxis(laws.index_p, -1, 0)
    p_residual = np.moveaxis(laws.residual_p, -1, 0)
    _, index_clock = sample_vg_increment_with_clock(p_index[0], p_index[1], p_index[2], config.dt, z_index, rng)
    _, residual_clock = sample_vg_increment_with_clock(
        p_residual[0], p_residual[1], p_residual[2], config.dt, z_residual, rng
    )
    return _esscher_step(config, laws, z_index, z_residual, index_clock, residual_clock)


def esscher_return_replay(
    config: VGSIEngineConfig,
    x: FloatArray,
    z_index: FloatArray,
    z_residual: FloatArray,
    clock_uniform: FloatArray,
) -> EsscherStep:
    """Deterministic counterpart of :func:`esscher_return_step` driven by stored Gamma-clock PITs.

    ``clock_uniform`` has shape ``(n_paths, 1 + n_names)``: the index PIT first, then one per
    name. Each PIT is inverted under the P law implied by ``x``, so historical innovations are
    actualised to the current state. Replaying the PITs recorded by the random step with the
    same ``x`` and Gaussian drivers reproduces its returns.
    """
    laws = factor_laws(config, x)
    uniform = finite_array(clock_uniform, "clock_uniform")
    if uniform.shape != (x.shape[0], 1 + config.n_names):
        msg = f"clock_uniform must have shape ({x.shape[0]}, {1 + config.n_names})."
        raise ValueError(msg)
    index_clock = vg_clock_from_pit(laws.index_p[..., 1], config.dt, uniform[:, 0])
    residual_clock = vg_clock_from_pit(laws.residual_p[..., 1], config.dt, uniform[:, 1:])
    return _esscher_step(config, laws, z_index, z_residual, index_clock, residual_clock)


# --------------------------------------------------------------------------------------
# Path simulation
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class StepInnovations:
    """Pre-transform iid drivers of ``N`` market transitions.

    ``gaussian_iid (N, 5(1+J))`` are the standard normals behind the VAR and return shocks,
    ``vg_clock_uniform (N, 1+J)`` the Gamma-clock PITs (index first) and
    ``shared_nig_uniform (N,)`` the inverse-Gaussian PITs, present only under ``shared_nig``.
    """

    gaussian_iid: FloatArray
    vg_clock_uniform: FloatArray
    shared_nig_uniform: FloatArray | None = None

    def __post_init__(self) -> None:
        iid = finite_array(self.gaussian_iid, "gaussian_iid")
        uniform = finite_array(self.vg_clock_uniform, "vg_clock_uniform")
        if iid.ndim != 2 or uniform.ndim != 2 or iid.shape[0] != uniform.shape[0]:
            msg = "gaussian_iid and vg_clock_uniform must be two-dimensional with one row per transition."
            raise ValueError(msg)
        nig = None if self.shared_nig_uniform is None else finite_array(self.shared_nig_uniform, "shared_nig_uniform")
        if nig is not None and nig.shape != (iid.shape[0],):
            msg = "shared_nig_uniform must contain one value per transition."
            raise ValueError(msg)
        object.__setattr__(self, "gaussian_iid", iid)
        object.__setattr__(self, "vg_clock_uniform", uniform)
        object.__setattr__(self, "shared_nig_uniform", nig)

    @property
    def n_transitions(self) -> int:
        """Return the number of stored transitions ``N``."""
        return int(self.gaussian_iid.shape[0])


@dataclass(frozen=True, slots=True)
class PathResult:
    """Canonical spot and transformed-state histories; factor laws are reconstructed on demand.

    Shapes: ``index_spot (P,T+1)``, ``name_spot (P,J,T+1)``, ``states (P,T+1,4(1+J))``,
    ``gaussian_iid (P,T,5(1+J))``, ``vg_clock_uniform (P,T,1+J)`` and optional
    ``shared_nig_uniform (P,T)``. Variance states store log excess variance above the floor.
    """

    index_spot: FloatArray
    name_spot: FloatArray
    states: FloatArray
    gaussian_iid: FloatArray
    vg_clock_uniform: FloatArray
    shared_nig_uniform: FloatArray | None

    @property
    def index_log_return(self) -> FloatArray:
        """Return index log returns with shape ``(n_paths, n_steps)``."""
        return np.diff(np.log(self.index_spot), axis=-1)

    @property
    def name_log_return(self) -> FloatArray:
        """Return name log returns with shape ``(n_paths, n_names, n_steps)``."""
        return np.diff(np.log(self.name_spot), axis=-1)

    def innovations(self, path_id: int = 0) -> StepInnovations:
        """Copy the ``T`` historical innovation records of one path."""
        n_paths = self.gaussian_iid.shape[0]
        if isinstance(path_id, bool) or not isinstance(path_id, (int, np.integer)) or not 0 <= path_id < n_paths:
            msg = f"path_id must be an integer in [0, {n_paths})."
            raise ValueError(msg)
        return StepInnovations(
            gaussian_iid=self.gaussian_iid[path_id].copy(),
            vg_clock_uniform=self.vg_clock_uniform[path_id].copy(),
            shared_nig_uniform=None if self.shared_nig_uniform is None else self.shared_nig_uniform[path_id].copy(),
        )


def _market_var(config: VGSIEngineConfig) -> tuple[VAR, VARParams]:
    """Compose factor dynamics and translate their deviations to the reference state."""
    params = compose([factor.dynamics for factor in (config.index, *config.residuals)])
    mu = state_mean(config)
    intercept = params.intercept + mu - np.sum(params.a, axis=0) @ mu
    return VAR(n_series=config.n_state), VARParams(intercept, params.a, params.d, params.corr)


@dataclass(frozen=True, slots=True)
class _MarketStepResult:
    """One state/return transition and the random innovations that generated it."""

    state: FloatArray
    index_return: FloatArray
    name_return: FloatArray
    gaussian_iid: FloatArray
    vg_clock_uniform: FloatArray
    shared_nig_uniform: FloatArray | None


def _advance(
    model: VAR,
    params: VARParams,
    x: FloatArray,
    shocks: MarketShockDraw,
    step: EsscherStep,
) -> _MarketStepResult:
    """Combine drawn shocks and returns into a validated transition record."""
    next_x = model.step(params, x[:, np.newaxis, :], shocks.state_innovations)[:, 0, :]
    values = (next_x, step.index_return, step.name_return, shocks.gaussian_iid, step.vg_clock_uniform)
    if not all(np.all(np.isfinite(value)) for value in values):
        msg = "Non-finite state or return; check state scales and premia."
        raise ValueError(msg)
    if shocks.shared_nig_uniform is not None and not np.all(np.isfinite(shocks.shared_nig_uniform)):
        msg = "Non-finite shared-NIG clock PIT; check inverse-Gaussian parameters."
        raise ValueError(msg)
    return _MarketStepResult(
        state=next_x,
        index_return=step.index_return,
        name_return=step.name_return,
        gaussian_iid=shocks.gaussian_iid,
        vg_clock_uniform=step.vg_clock_uniform,
        shared_nig_uniform=shocks.shared_nig_uniform,
    )


def _market_step_with_innovations(
    config: VGSIEngineConfig,
    model: VAR,
    params: VARParams,
    x: FloatArray,
    rng: np.random.Generator,
    gamma_rng: np.random.Generator,
    dependence_rng: np.random.Generator,
) -> _MarketStepResult:
    """Advance paired states/returns and retain the underlying random innovations."""
    shocks = draw_market_shocks_with_innovations(
        model,
        params,
        rng,
        dependence_rng,
        x.shape[0],
        dependence=config.residual_dependence,
        n_names=config.n_names,
    )
    z = shocks.return_shocks
    step = esscher_return_step(config, x, z[:, 0], z[:, 1:], gamma_rng)
    return _advance(model, params, x, shocks, step)


def _market_step_from_innovations(
    config: VGSIEngineConfig,
    model: VAR,
    params: VARParams,
    x: FloatArray,
    innovations: StepInnovations,
) -> _MarketStepResult:
    """Advance paired states/returns deterministically from stored innovations."""
    if x.shape != (innovations.n_transitions, config.n_state):
        msg = f"x must have shape ({innovations.n_transitions}, {config.n_state}), one state per innovation row."
        raise ValueError(msg)
    shocks = market_shocks_from_innovations(
        model,
        params,
        innovations.gaussian_iid,
        innovations.shared_nig_uniform,
        dependence=config.residual_dependence,
        n_names=config.n_names,
    )
    z = shocks.return_shocks
    step = esscher_return_replay(config, x, z[:, 0], z[:, 1:], innovations.vg_clock_uniform)
    return _advance(model, params, x, shocks, step)


def _market_step(
    config: VGSIEngineConfig,
    model: VAR,
    params: VARParams,
    x: FloatArray,
    rng: np.random.Generator,
    gamma_rng: np.random.Generator,
    dependence_rng: np.random.Generator,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Advance paired states and log returns using the same jointly drawn shocks."""
    result = _market_step_with_innovations(config, model, params, x, rng, gamma_rng, dependence_rng)
    return result.state, result.index_return, result.name_return


def _positive_spots(log_spots: FloatArray) -> FloatArray:
    """Convert log spots and reject overflow or underflow to zero."""
    with np.errstate(over="ignore", under="ignore"):
        spots = np.exp(log_spots)
    if not np.all(np.isfinite(spots)) or np.any(spots <= 0.0):
        msg = "Simulated spots must be finite and positive; check state scales and simulation length."
        raise ValueError(msg)
    return spots


def simulate_paths(config: VGSIEngineConfig, *, burn_in: int = 0) -> PathResult:
    """Simulate the state VAR(1) and Esscher-tilted spot returns; no option pricing.

    Gaussian shocks, residual-dependence scales, and Gamma clocks use separate streams,
    so changing residual dependence leaves the Gaussian and Gamma streams unchanged.
    ``burn_in`` extra transitions warm the state before the retained initial date. Spots
    restart at ``config.spot`` after burn-in; the retained history has ``n_steps + 1`` dates.
    """
    non_negative_int(burn_in, "burn_in")
    rng = np.random.default_rng(config.seed)
    gamma_rng = np.random.default_rng(np.random.SeedSequence(config.seed, spawn_key=(1,)))
    dependence_rng = np.random.default_rng(np.random.SeedSequence(config.seed, spawn_key=(2,)))
    n, steps, paths = config.n_names, config.n_steps, config.n_paths
    model, params = _market_var(config)

    x = np.tile(state_mean(config), (paths, 1))
    log_index = np.full(paths, np.log(config.spot))
    log_names = np.full((paths, n), np.log(config.spot))
    states = np.empty((paths, steps + 1, config.n_state))
    index_spot = np.empty((paths, steps + 1))
    name_spot = np.empty((paths, n, steps + 1))
    gaussian_iid = np.empty((paths, steps, params.n_shocks))
    vg_clock_uniform = np.empty((paths, steps, 1 + n))
    shared_nig_uniform = np.empty((paths, steps)) if config.residual_dependence.distribution == "shared_nig" else None
    for t in range(burn_in):
        try:
            x, _, _ = _market_step(config, model, params, x, rng, gamma_rng, dependence_rng)
        except ValueError as exc:
            msg = f"Return generation failed at burn-in step {t}: {exc}"
            raise ValueError(msg) from exc
    states[:, 0], index_spot[:, 0], name_spot[:, :, 0] = x, config.spot, config.spot

    for t in range(steps):
        try:
            result = _market_step_with_innovations(config, model, params, x, rng, gamma_rng, dependence_rng)
            x = result.state
            log_index = log_index + result.index_return
            log_names = log_names + result.name_return
            index_spot[:, t + 1] = _positive_spots(log_index)
            name_spot[:, :, t + 1] = _positive_spots(log_names)
            gaussian_iid[:, t] = result.gaussian_iid
            vg_clock_uniform[:, t] = result.vg_clock_uniform
            if shared_nig_uniform is not None:
                if result.shared_nig_uniform is None:
                    msg = "shared_nig simulation did not return its inverse-Gaussian clock PIT."
                    raise RuntimeError(msg)
                shared_nig_uniform[:, t] = result.shared_nig_uniform
        except ValueError as exc:
            msg = f"Return generation failed at step {t}: {exc}"
            raise ValueError(msg) from exc
        states[:, t + 1] = x

    decode_state(x, config.n_names, vol_floor=config.vol_floor)
    return PathResult(
        index_spot=index_spot,
        name_spot=name_spot,
        states=states,
        gaussian_iid=gaussian_iid,
        vg_clock_uniform=vg_clock_uniform,
        shared_nig_uniform=shared_nig_uniform,
    )


# --------------------------------------------------------------------------------------
# Surface pricing along a state path
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SurfaceResult:
    """Implied-volatility cubes ``(n_dates, n_taus, n_moneyness)`` along one state path, priced at the fixed spot."""

    index_iv: FloatArray
    name_iv: FloatArray
    index_strikes: FloatArray
    name_strikes: FloatArray


def _invert_cube(
    prices: FloatArray, spot: float, strikes: FloatArray, taus: FloatArray, r: float, q: float
) -> FloatArray:
    """Invert a ``(n_dates, n_taus, n_moneyness)`` call cube to Black IVs, logging failures."""
    tau_col = taus[:, None]
    fwd = spot * np.exp((r - q) * tau_col)
    disc = np.exp(-r * tau_col)
    iv = implied_black_vol_otm(prices, fwd, strikes, tau_col, disc)
    n_invalid = int(np.count_nonzero(~np.isfinite(iv)))
    if n_invalid:
        log.warning("VGSI surface inversion produced %d of %d non-finite implied volatilities.", n_invalid, iv.size)
    return iv


def price_surfaces(config: VGSIEngineConfig, states: FloatArray, *, quad_fallback: bool = True) -> SurfaceResult:
    """Price index and single-name IV surfaces along one state path ``states (n_dates, n_state)``.

    Pricing uses the fixed initial spot so surface changes isolate parameter-state variation.
    Adaptive decay uses model-derived tail envelopes; fixed decay uses the
    configured maturity curve. Relative grids share the normalized batching path;
    absolute strikes retain the fixed spot convention. ``quad_fallback=False``
    skips quadrature retries on the normalized path.
    """
    if states.ndim != 2 or states.shape[1] != config.n_state:
        msg = f"states must have shape (n_dates, {config.n_state})."
        raise ValueError(msg)
    index_lin_mkt = make_simple_linear_market(spot=config.spot, r=config.r, q=config.q_idx)
    name_lin_mkt = make_simple_linear_market(spot=config.spot, r=config.r, q=config.q_sn)
    if config.fft.grid_type == "aligned" or config.grid.moneyness_type not in {"base", "k"}:
        from vol_risk.vol_sim.vgsi_surfaces import price_surface_batch  # noqa: PLC0415

        surfaces = price_surface_batch(config, states, quad_fallback=quad_fallback)
        return SurfaceResult(
            index_iv=surfaces.index_iv,
            name_iv=np.moveaxis(surfaces.name_iv, 1, 0),
            index_strikes=config.grid.strikes(index_lin_mkt),
            name_strikes=config.grid.strikes(name_lin_mkt),
        )
    taus = np.asarray(config.grid.taus, dtype=float)
    beta = np.asarray(config.beta, dtype=float)
    factors = decode_state(states, config.n_names, vol_floor=config.vol_floor)
    index_vg = _vg_at_tau(factors[:, 0], taus, config.scaling)
    residual_vg = _vg_at_tau(factors[:, 1:], taus, config.scaling)
    si, ni, ti = np.moveaxis(index_vg, -1, 0)
    sr, nr, tr = np.moveaxis(residual_vg, -1, 0)
    check_vg_moments(si, ni, ti, orders=(1.0, *beta), label="index surface")
    check_vg_moments(sr, nr, tr, orders=(1.0,), label="residual surfaces")
    null_residual = np.broadcast_to(np.asarray([0.0, 1.0, 0.0]), index_vg.shape)
    warn_vgsi_fft_moment_condition(
        VGSIParams(VGParams(si, ni, ti), 1.0, VGParams(*np.moveaxis(null_residual, -1, 0))),
        damping=config.fft.damping,
        context="VGSI index surface",
    )
    warn_vgsi_fft_moment_condition(
        VGSIParams(VGParams(si[:, None], ni[:, None], ti[:, None]), beta[None, :, None], VGParams(sr, nr, tr)),
        damping=config.fft.damping,
        context="VGSI name surfaces",
    )

    index_strikes = config.grid.strikes(index_lin_mkt)
    name_strikes = config.grid.strikes(name_lin_mkt)

    laws = np.concatenate((index_vg[:, None], residual_vg), axis=1)
    if config.fft.decay_policy == "fixed":
        fixed_rates = config.fft.fixed_tail_rates
        if fixed_rates is None:
            msg = "Fixed FFT decay policy requires fixed_tail_rates."
            raise ValueError(msg)
        tail_envelope = np.broadcast_to(np.asarray(fixed_rates), (1 + config.n_names, len(taus)))
    else:
        tail_envelope = surface_tail_rates(laws, config.beta, config.fft.damping).min(axis=0)
    normalized_index = index_strikes / (config.spot * np.exp((config.r - config.q_idx) * taus[:, None]))
    index_pricer = make_surface_pricer(taus, normalized_index, config.fft, tail_envelope[0], label="index")
    index_prices = index_pricer(index_vg, null_residual, 1.0)
    index_prices = index_prices * (config.spot * np.exp(-config.q_idx * taus[:, None]))
    index_iv = _invert_cube(index_prices, config.spot, index_strikes, taus, config.r, config.q_idx)
    name_iv = np.empty((config.n_names, *index_iv.shape))
    normalized_name = name_strikes / (config.spot * np.exp((config.r - config.q_sn) * taus[:, None]))
    for j in range(config.n_names):
        pricer = make_surface_pricer(taus, normalized_name, config.fft, tail_envelope[1 + j], label=f"name {j}")
        prices = pricer(index_vg, residual_vg[:, j], float(beta[j]))
        prices = prices * (config.spot * np.exp(-config.q_sn * taus[:, None]))
        name_iv[j] = _invert_cube(prices, config.spot, name_strikes, taus, config.r, config.q_sn)
    return SurfaceResult(index_iv=index_iv, name_iv=name_iv, index_strikes=index_strikes, name_strikes=name_strikes)


# --------------------------------------------------------------------------------------
# End-to-end
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class VGSIEngineResult:
    """Simulated paths and the IV surfaces priced along ``paths.states[surface_path]``."""

    paths: PathResult
    surfaces: SurfaceResult
    surface_path: int


def simulate(config: VGSIEngineConfig, surface_path: int = 0, *, quad_fallback: bool = True) -> VGSIEngineResult:
    """Simulate all paths, then price surfaces with optional quadrature retries."""
    if not 0 <= surface_path < config.n_paths:
        msg = f"surface_path must lie in [0, {config.n_paths})."
        raise ValueError(msg)
    paths = simulate_paths(config)
    surfaces = price_surfaces(config, paths.states[surface_path], quad_fallback=quad_fallback)
    return VGSIEngineResult(paths=paths, surfaces=surfaces, surface_path=surface_path)
