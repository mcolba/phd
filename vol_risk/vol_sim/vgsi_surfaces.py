"""Forward-normalized VGSI implied-volatility surfaces for arbitrary state batches."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

import numpy as np

from vol_risk.models.black76 import implied_black_vol_otm
from vol_risk.models.linear import make_simple_linear_market
from vol_risk.models.numerical.fourier.quad import QuadEngineParams
from vol_risk.models.vg_base import VGParams, check_vg_moments
from vol_risk.models.vg_term import vg_params_at_tau
from vol_risk.models.vgsi import VGSIParams, vgsi_price_np
from vol_risk.utils.validation import positive_int
from vol_risk.vol_sim.vgsi_engine import decode_state
from vol_risk.vol_sim.vgsi_fft import (
    SurfacePricer,
    make_surface_pricer,
    surface_tail_rates,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    import jax
    from numpy.typing import ArrayLike, NDArray

    from vol_risk.vol_sim.vgsi_engine import VGSIEngineConfig

    FloatArray = NDArray[np.float64]


log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class SurfacePricingDiagnostics:
    """Aggregate fallback activity and unresolved output nodes for one surface batch."""

    quadrature_calls: int = 0
    quadrature_nodes: int = 0
    unresolved_nodes: int = 0


@dataclass(frozen=True, slots=True)
class MarketSurfaceResult:
    """IVs on a relative-moneyness grid, without absolute strikes or spot levels.

    ``index_iv`` has shape ``(*batch, n_taus, n_moneyness)`` and ``name_iv`` has
    shape ``(*batch, n_names, n_taus, n_moneyness)``. The grid metadata is shared
    across the complete batch. Maturities are constant tenors in model years.
    """

    index_iv: FloatArray
    name_iv: FloatArray
    moneyness: FloatArray
    taus: FloatArray
    moneyness_type: str
    diagnostics: SurfacePricingDiagnostics | None = None


def _surface_laws(config: VGSIEngineConfig, states: FloatArray, start: int) -> FloatArray:
    """Decode one bounded state batch and validate its Q and FFT-contour moments."""
    with np.errstate(over="ignore", invalid="ignore"):
        factors = decode_state(states, config.n_names, vol_floor=config.vol_floor)
        laws = np.stack(
            vg_params_at_tau(
                factors[..., 0, None],
                factors[..., 1, None],
                factors[..., 2, None],
                factors[..., 3, None],
                np.asarray(config.grid.taus),
                config.scaling,
            ),
            axis=-1,
        )
    order = 1.0 + config.fft.damping
    beta = np.asarray(config.beta)
    index_orders = (1.0, order, *beta, *(beta * order))
    check_vg_moments(
        laws[:, 0, :, 0],
        laws[:, 0, :, 1],
        laws[:, 0, :, 2],
        orders=index_orders,
        label=f"surface batch starting at row {start}, index factor",
    )
    check_vg_moments(
        laws[:, 1:, :, 0],
        laws[:, 1:, :, 1],
        laws[:, 1:, :, 2],
        orders=(1.0, order),
        label=f"surface batch starting at row {start}, residual factors",
    )
    if np.any(laws[..., 1] <= 0.0):
        msg = f"Surface batch starting at row {start}: JAX VG pricing requires strictly positive nu."
        raise ValueError(msg)
    return laws


def _normalized_iv(
    prices: FloatArray,
    strikes: FloatArray,
    taus: FloatArray,
    start: int,
    asset: str,
    index_laws: FloatArray,
    residual_laws: FloatArray,
    factor_loading: float,
    fft_price_tol: float,
    quad: QuadEngineParams | None,
) -> tuple[FloatArray, int, int]:
    """Retry unreliable FFT nodes and return IVs, quadrature calls and nodes."""
    iv = implied_black_vol_otm(prices, 1.0, strikes, taus[:, None], 1.0)
    if quad is None:
        iv[prices >= 1.0] = np.nan
        return iv, 0, 0
    otm_price = prices - np.maximum(1.0 - strikes, 0.0)
    retry = ~np.isfinite(iv) | (iv <= 0.0) | (otm_price <= fft_price_tol) | (prices >= 1.0)
    quadrature_calls = int(np.count_nonzero(retry.any(axis=-1)))
    quadrature_nodes = int(np.count_nonzero(retry))
    quad_options = asdict(quad)
    for row, maturity in np.argwhere(retry.any(axis=-1)):
        selected = retry[row, maturity]
        strike = strikes[maturity, selected]
        tau = float(taus[maturity])
        params = VGSIParams(
            VGParams(*(float(value) for value in index_laws[row, maturity])),
            factor_loading,
            VGParams(*(float(value) for value in residual_laws[row, maturity])),
        )
        call = np.asarray(
            vgsi_price_np(spot=1.0, strike=strike, tau=tau, params=params, engine="quad", engine_opt=quad_options),
            dtype=float,
        )
        recovered = implied_black_vol_otm(call, 1.0, strike, tau, 1.0)
        premium = call - np.maximum(1.0 - strike, 0.0)
        precision_floor = max(10.0 * quad.epsabs, 32.0 * np.finfo(float).eps)
        recovered[(premium <= precision_floor) | (call >= 1.0)] = np.nan
        iv[row, maturity, selected] = recovered

    invalid = ~np.isfinite(iv) | (iv <= 0.0)
    if np.any(invalid):
        row, maturity, money = (int(value) for value in np.argwhere(invalid)[0])
        iv[invalid] = np.nan
        log.warning(
            "Quadrature left %d unresolved %s surface IV(s) as NaN; first at flattened batch row %d, "
            "maturity index %d, moneyness index %d (tau=%.17g, K/F=%.17g).",
            np.count_nonzero(invalid),
            asset,
            start + row,
            maturity,
            money,
            taus[maturity],
            strikes[maturity, money],
        )
    return iv, quadrature_calls, quadrature_nodes


def _normalized_strikes(config: VGSIEngineConfig, q: float) -> FloatArray:
    """Map relative coordinates to K/F, retaining carry for K/S coordinates."""
    if config.grid.moneyness_type == "ks":
        taus = np.asarray(config.grid.taus)[:, None]
        return np.asarray(config.grid.moneyness)[None, :] * np.exp(-(config.r - q) * taus)
    return config.grid.strikes(make_simple_linear_market(spot=1.0))


def _prepare_surface_pricers(
    config: VGSIEngineConfig,
    rows: FloatArray,
    taus: FloatArray,
    index_strikes: FloatArray,
    name_strikes: FloatArray,
    chunk_size: int,
) -> tuple[Callable[[FloatArray, FloatArray, float], FloatArray], ...]:
    """Prepare reusable asset pricers from adaptive or fixed maturity rates."""
    if config.fft.decay_policy == "fixed":
        fixed_rates = config.fft.fixed_tail_rates
        if fixed_rates is None:
            msg = "Fixed FFT decay policy requires fixed_tail_rates."
            raise ValueError(msg)
        tail_envelope = np.broadcast_to(np.asarray(fixed_rates), (1 + config.n_names, len(taus)))
    else:
        tail_envelope = np.full((1 + config.n_names, len(taus)), np.inf)
        for start in range(0, len(rows), chunk_size):
            laws = _surface_laws(config, rows[start : start + chunk_size], start)
            rates = surface_tail_rates(laws, config.beta, config.fft.damping)
            tail_envelope = np.minimum(tail_envelope, rates.min(axis=0))
    assets = []
    for asset in range(1 + config.n_names):
        strikes = index_strikes if asset == 0 else name_strikes
        label = "index" if asset == 0 else f"name {asset - 1}"
        assets.append(make_surface_pricer(taus, strikes, config.fft, tail_envelope[asset], label=label))
    return tuple(assets)


def _price_batched_histories(
    config: VGSIEngineConfig,
    rows: FloatArray,
    asset_pricers: tuple[Callable[[FloatArray, FloatArray, float], FloatArray], ...],
    chunk_size: int,
) -> tuple[FloatArray | None, dict[int, FloatArray]]:
    """Run complete FFT date scans only for assets with equal-length maturity grids."""
    batch_assets = [
        asset
        for asset, pricer in enumerate(asset_pricers)
        if isinstance(pricer, SurfacePricer) and pricer.batch_maturities
    ]
    if not batch_assets:
        return None, {}
    laws = np.concatenate(
        [_surface_laws(config, rows[start : start + chunk_size], start) for start in range(0, len(rows), chunk_size)]
    )
    null_residual = np.broadcast_to(np.asarray([0.0, 1.0, 0.0]), laws[:, 0].shape)
    prices = {
        asset: asset_pricers[asset](
            laws[:, 0],
            null_residual if asset == 0 else laws[:, asset],
            1.0 if asset == 0 else config.beta[asset - 1],
        )
        for asset in batch_assets
    }
    return laws, prices


def price_surface_batch(
    config: VGSIEngineConfig,
    states: ArrayLike,
    *,
    chunk_size: int = 32,
    fft_price_tol: float = 1.0e-8,
    quad: QuadEngineParams | None = None,
    quad_fallback: bool = True,
) -> MarketSurfaceResult:
    """Construct spot-independent IV surfaces for ``states (*batch, n_state)``.

    Pricing uses ``F = D = 1`` with strikes implied by the relative-moneyness
    convention. ``lkft`` therefore uses ``K = exp(m * sqrt(tau))``; ``ks``
    retains the configured carry when converting K/S to K/F. State rows
    are decoded and inverted in bounded chunks. Equal-length maturity grids
    use a batched FFT inside one compiled scan over all state rows per asset;
    mixed lengths retain sequential maturity pricing within state chunks.
    Transform working memory is bounded to one date's maturity grids.
    Both grid types prepare one grid per asset and tenor using the minimum
    controlled tail rate over the complete input batch, independently of chunk
    boundaries. An explicit tail rate caps that model envelope. Aligned targets
    use native FFT indices; regular grids use linear strike interpolation.
    With ``quad_fallback=True``, failed inversions and OTM premiums at or below
    ``fft_price_tol`` are repriced with quadrature. Unresolved nodes remain NaN
    with a contextual warning. Disabling fallback retains FFT IVs and leaves
    failed inversions as NaN.

    Args:
        config: Q factor scaling, loadings, variance floor, output grid and FFT settings.
        states: Finite transformed states; a single ``(n_state,)`` state is supported.
        chunk_size: Positive maximum number of rows in each state-decoding,
            IV-inversion and quadrature-retry chunk. Batched FFT scans retain
            the full parameter history and price cubes, not full FFT histories.
        fft_price_tol: Non-negative OTM-premium threshold in forward-normalized
            price units. Premiums at or below this value use quadrature.
        quad: Fallback settings; by default use infinite-range oscillatory
            quadrature with the configured FFT damping and ``quad_epsabs``.
            Quadrature premiums within ten absolute tolerances or 32 machine
            epsilons of zero remain unresolved.
        quad_fallback: Retry unreliable FFT prices with quadrature. If false,
            skip all retries and ignore ``quad``.

    Returns:
        Normalized IV surfaces with the input's leading batch dimensions retained.

    Raises:
        ValueError: For invalid shapes, moments, FFT coverage or price tolerance.
        NotImplementedError: For absolute-strike grids, which require a spot scale.
    """
    positive_int(chunk_size, "chunk_size")
    if (
        isinstance(fft_price_tol, (bool, np.bool_))
        or np.ndim(fft_price_tol) != 0
        or not np.isfinite(fft_price_tol)
        or fft_price_tol < 0.0
    ):
        msg = "fft_price_tol must be a finite, non-negative scalar."
        raise ValueError(msg)
    if not quad_fallback:
        quad = None
    elif quad is None:
        quad = QuadEngineParams(
            damping=config.fft.damping,
            upper_bound=np.inf,
            epsabs=config.fft.quad_epsabs,
            epsrel=1.0e-10,
            limit=500,
        )
    if config.grid.moneyness_type in {"base", "k"}:
        msg = "Normalized IV surfaces require a relative-moneyness convention, not absolute strikes."
        raise NotImplementedError(msg)
    x = np.asarray(states, dtype=float)
    if x.ndim < 1 or x.shape[-1] != config.n_state or x.size == 0:
        msg = f"states must have non-empty shape (*batch, {config.n_state})."
        raise ValueError(msg)
    if np.any(~np.isfinite(x)):
        msg = "states must contain only finite values."
        raise ValueError(msg)
    batch_shape = x.shape[:-1]
    rows = x.reshape(-1, config.n_state)
    taus = np.asarray(config.grid.taus, dtype=float)
    index_strikes = _normalized_strikes(config, config.q_idx)
    name_strikes = _normalized_strikes(config, config.q_sn)
    asset_pricers = _prepare_surface_pricers(config, rows, taus, index_strikes, name_strikes, chunk_size)
    all_laws, batched_prices = _price_batched_histories(config, rows, asset_pricers, chunk_size)
    index_iv = np.empty((len(rows), *config.grid.shape))
    name_iv = np.empty((len(rows), config.n_names, *config.grid.shape))
    quadrature_calls = 0
    quadrature_nodes = 0
    for start in range(0, len(rows), chunk_size):
        stop = min(start + chunk_size, len(rows))
        laws = _surface_laws(config, rows[start:stop], start) if all_laws is None else all_laws[start:stop]
        null_residual = np.broadcast_to(np.asarray([0.0, 1.0, 0.0]), laws[:, 0].shape)
        prices = (
            batched_prices[0][start:stop] if 0 in batched_prices else asset_pricers[0](laws[:, 0], null_residual, 1.0)
        )
        chunk_iv, chunk_calls, chunk_nodes = _normalized_iv(
            prices,
            index_strikes,
            taus,
            start,
            "index",
            laws[:, 0],
            null_residual,
            factor_loading=1.0,
            fft_price_tol=fft_price_tol,
            quad=quad,
        )
        index_iv[start:stop] = chunk_iv
        quadrature_calls += chunk_calls
        quadrature_nodes += chunk_nodes
        for name, beta in enumerate(config.beta):
            prices = (
                batched_prices[1 + name][start:stop]
                if 1 + name in batched_prices
                else asset_pricers[1 + name](laws[:, 0], laws[:, 1 + name], beta)
            )
            chunk_iv, chunk_calls, chunk_nodes = _normalized_iv(
                prices,
                name_strikes,
                taus,
                start,
                f"name {name}",
                laws[:, 0],
                laws[:, 1 + name],
                factor_loading=beta,
                fft_price_tol=fft_price_tol,
                quad=quad,
            )
            name_iv[start:stop, name] = chunk_iv
            quadrature_calls += chunk_calls
            quadrature_nodes += chunk_nodes
    unresolved_nodes = int(np.count_nonzero(np.isnan(index_iv)) + np.count_nonzero(np.isnan(name_iv)))
    return MarketSurfaceResult(
        index_iv=index_iv.reshape(*batch_shape, *config.grid.shape),
        name_iv=name_iv.reshape(*batch_shape, config.n_names, *config.grid.shape),
        moneyness=np.array(config.grid.moneyness, dtype=float, copy=True),
        taus=taus,
        moneyness_type=config.grid.moneyness_type,
        diagnostics=SurfacePricingDiagnostics(
            quadrature_calls=quadrature_calls,
            quadrature_nodes=quadrature_nodes,
            unresolved_nodes=unresolved_nodes,
        ),
    )
