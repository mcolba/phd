"""Calibrate VGSI FFT grids against accurate quadrature prices.

Run with ``.venv/Scripts/python.exe -m scripts.make_vgsi_data.fft_grid_search``.
The sorted report is written to ``results/fft_grid_search.csv`` beside this script.
"""

from __future__ import annotations

import csv
import logging
import sys
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Literal, TypeAlias, cast

import jax
import numpy as np
from numpy.typing import NDArray

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.make_vgsi_data.run_vgsi_sim import CONFIG_PATH, _read_config, build_config
from vol_risk.models.black76 import black76_vega, implied_black_vol_otm
from vol_risk.models.vg_base import VGParams
from vol_risk.models.vgsi import VGSIParams, vgsi_price_np
from vol_risk.vol_sim.vgsi_fft import VGSIFFTParams, make_surface_pricer, surface_tail_rates
from vol_risk.vol_sim.vgsi_market import VGSIMarketDataSim
from vol_risk.vol_sim.vgsi_surfaces import _normalized_strikes, _surface_laws

if TYPE_CHECKING:
    from vol_risk.vol_sim.vgsi_engine import VGSIEngineConfig

# None follows the combined training and testing lengths in config.yaml.
N_STEPS_OVERRIDE = 10_000

# Contour moment order p; the Carr--Madan damping used below is p - 1.
ALPHA_GRID = [1.001, 1.01, 1.03]
N_GRID = [16_384, 32_768, 65_536, 131_072]
ALIAS_TOL = [1e-2, 1e-3, 1e-4, 1e-5]

N_SURFACES = 20
TAIL_DECAY_QUANTILES = (("q01", 0.01), ("q50", 0.5), ("q99", 0.99))
GRID_TYPES = ("standard_adaptive", "fixed_decay_01q")
FIXED_DECAY_QUANTILES = (("fixed_decay_01q", 0.01),)
REPORT_PATH = Path(__file__).parent / "results" / Path(__file__).with_suffix(".csv").name

FloatArray: TypeAlias = NDArray[np.float64]
ReportRow: TypeAlias = dict[str, float | int | str]
GridType: TypeAlias = Literal["standard_adaptive", "fixed_decay_01q"]
FixedDecayRates: TypeAlias = dict[float, dict[str, FloatArray]]

log = logging.getLogger(__name__)


def _grid_settings(
    damping: float,
    grid_size: int,
    alias_tol: float,
) -> VGSIFFTParams:
    """Construct one regular fixed-length FFT configuration."""
    return VGSIFFTParams(
        grid_type="regular",
        damping=damping,
        base_grid_size=grid_size,
        alias_tol=alias_tol,
    )


@dataclass(frozen=True, slots=True)
class SurfaceCase:
    """One simulated asset/date surface and its model laws."""

    tail_decay_quantile: str
    path_id: int
    date_id: int
    asset_id: int
    tail_decay: float
    index_laws: FloatArray
    residual_laws: FloatArray
    beta: float
    strikes: FloatArray


@dataclass(frozen=True, slots=True)
class ReferenceSurface:
    """Quadrature prices and their Black vegas for one selected surface."""

    case: SurfaceCase
    prices: FloatArray
    vegas: FloatArray


def _case_tail_rates(case: SurfaceCase, damping: float) -> FloatArray:
    """Return the selected asset's controlled tail rate at every maturity."""
    laws = np.stack((case.index_laws, case.residual_laws), axis=0)[None, ...]
    rates = surface_tail_rates(laws, (case.beta,), damping)
    asset = 0 if case.asset_id == 0 else 1
    return np.asarray(rates[0, asset], dtype=float)


def _fixed_decay_rates(
    laws: FloatArray,
    beta: tuple[float, ...],
    valid: NDArray[np.bool_],
) -> FixedDecayRates:
    """Return damping-specific per-expiry decay quantiles over valid surfaces."""
    quantiles = [quantile for _, quantile in FIXED_DECAY_QUANTILES]
    resolved = dict[float, dict[str, FloatArray]]()
    for alpha in ALPHA_GRID:
        rates = surface_tail_rates(laws, beta, alpha - 1.0)
        population = rates[valid]
        if population.size == 0 or np.any(~np.isfinite(population)) or np.any(population <= 0.0):
            msg = f"Invalid tail-decay population for alpha={alpha}."
            raise ValueError(msg)
        curves = np.quantile(population, quantiles, axis=0)
        resolved[alpha] = {
            grid_type: np.asarray(curve, dtype=float)
            for (grid_type, _), curve in zip(FIXED_DECAY_QUANTILES, curves, strict=True)
        }
    return resolved


def _make_case(
    config: VGSIEngineConfig,
    laws: FloatArray,
    row: int,
    asset: int,
    tail_decay_quantile: str,
    tail_decay: float,
    n_dates: int,
) -> SurfaceCase:
    """Materialize a selected candidate without retaining the full simulation."""
    if asset == 0:
        residual = np.broadcast_to(np.asarray([0.0, 1.0, 0.0]), laws[row, 0].shape).copy()
        beta = 1.0
        strikes = _normalized_strikes(config, config.q_idx)
    else:
        residual = laws[row, asset].copy()
        beta = float(config.beta[asset - 1])
        strikes = _normalized_strikes(config, config.q_sn)
    return SurfaceCase(
        tail_decay_quantile=tail_decay_quantile,
        path_id=row // n_dates,
        date_id=row % n_dates,
        asset_id=asset,
        tail_decay=tail_decay,
        index_laws=laws[row, 0].copy(),
        residual_laws=residual,
        beta=beta,
        strikes=np.asarray(strikes, dtype=float),
    )


def _select_cases(config: VGSIEngineConfig, states: FloatArray) -> tuple[list[SurfaceCase], FixedDecayRates]:
    """Select q01/q50/q99 cases and resolve fixed per-expiry decay curves."""
    rows = np.asarray(states, dtype=float).reshape(-1, config.n_state)
    laws = _surface_laws(config, rows, 0)
    base_rates = surface_tail_rates(laws, config.beta, config.fft.damping)
    surface_decay = np.min(base_rates, axis=-1)

    # Every selected case must also admit the largest requested contour order.
    max_damping = max(ALPHA_GRID) - 1.0
    search_rates = surface_tail_rates(laws, config.beta, max_damping)
    valid = np.isfinite(surface_decay) & (surface_decay > 0.0) & np.all(search_rates > 0.0, axis=-1)
    candidate_ids = np.flatnonzero(valid)
    required = len(TAIL_DECAY_QUANTILES) * N_SURFACES
    if candidate_ids.size < required:
        msg = f"Only {candidate_ids.size} surfaces support every requested contour; need {required}."
        raise ValueError(msg)

    fixed_decay_rates = _fixed_decay_rates(laws, config.beta, valid)
    flat_decay = surface_decay.ravel()
    targets = np.quantile(flat_decay[candidate_ids], [quantile for _, quantile in TAIL_DECAY_QUANTILES])
    remaining = candidate_ids
    selected_groups = []
    for (tail_decay_quantile, _), target in zip(TAIL_DECAY_QUANTILES, targets, strict=True):
        nearest = np.argsort(np.abs(flat_decay[remaining] - target), kind="stable")[:N_SURFACES]
        selected = remaining[nearest]
        selected_groups.append((tail_decay_quantile, selected))
        remaining = remaining[~np.isin(remaining, selected)]

    n_assets = 1 + config.n_names
    n_dates = states.shape[-2]
    cases: list[SurfaceCase] = []
    for tail_decay_quantile, selected in selected_groups:
        for flat_id in selected:
            row, asset = divmod(int(flat_id), n_assets)
            cases.append(
                _make_case(
                    config,
                    laws,
                    row,
                    asset,
                    tail_decay_quantile,
                    float(surface_decay[row, asset]),
                    n_dates,
                )
            )
    return cases, fixed_decay_rates


def _model_params(case: SurfaceCase, maturity: int) -> VGSIParams:
    """Build scalar model parameters for one selected maturity."""
    index = VGParams(*(float(value) for value in case.index_laws[maturity]))
    residual = VGParams(*(float(value) for value in case.residual_laws[maturity]))
    return VGSIParams(index=index, beta=case.beta, residual=residual)


def _reference_surface(case: SurfaceCase, taus: FloatArray, damping: float) -> ReferenceSurface:
    """Price all nodes with controlled quadrature and a hard-tail fallback."""
    prices = np.empty_like(case.strikes)
    quad_options: dict[str, float | int] = {
        "damping": damping,
        "upper_bound": np.inf,
        "epsabs": 1.0e-13,
        "epsrel": 1.0e-10,
        "limit": 1_000,
    }
    for maturity, tau in enumerate(taus):
        strikes = case.strikes[maturity]
        maturity_prices = np.asarray(
            vgsi_price_np(
                spot=1.0,
                strike=strikes,
                tau=float(tau),
                params=_model_params(case, maturity),
                r=0.0,
                q=0.0,
                engine="quad",
                engine_opt=quad_options,
                control="bs",
            ),
            dtype=float,
        )
        lower = np.maximum(1.0 - strikes, 0.0)
        valid = (
            np.all(np.isfinite(maturity_prices))
            and np.all(maturity_prices >= lower - 1.0e-11)
            and np.all(maturity_prices <= 1.0 + 1.0e-11)
        )
        if not valid:
            # Infinite QUADPACK cycles can fail for the deliberately slowest tails.
            # The 8,192 cutoff agrees with 32,768 to about 6e-11 in price there.
            finite_options = {**quad_options, "upper_bound": 8_192.0, "limit": 2_000}
            maturity_prices = np.asarray(
                vgsi_price_np(
                    spot=1.0,
                    strike=strikes,
                    tau=float(tau),
                    params=_model_params(case, maturity),
                    r=0.0,
                    q=0.0,
                    engine="quad",
                    engine_opt=finite_options,
                    control="bs",
                ),
                dtype=float,
            )
        prices[maturity] = maturity_prices

    lower = np.maximum(1.0 - case.strikes, 0.0)
    if np.any(~np.isfinite(prices)) or np.any(prices < lower - 1.0e-11) or np.any(prices > 1.0 + 1.0e-11):
        msg = (
            f"Invalid quadrature price for path={case.path_id}, date={case.date_id}, "
            f"asset={case.asset_id}, tail_decay={case.tail_decay_quantile}; "
            f"min(price-intrinsic)={np.min(prices - lower):.6e}, max(price-1)={np.max(prices - 1.0):.6e}."
        )
        raise ValueError(msg)
    iv = implied_black_vol_otm(prices, 1.0, case.strikes, taus[:, None], 1.0)
    vegas = np.asarray(black76_vega(1.0, case.strikes, taus[:, None], iv, 1.0), dtype=float)
    if np.any(~np.isfinite(iv)) or np.any(iv <= 0.0) or np.any(~np.isfinite(vegas)) or np.any(vegas <= 0.0):
        msg = (
            f"Quadrature reference has invalid Black IV/vega for path={case.path_id}, "
            f"date={case.date_id}, asset={case.asset_id}."
        )
        raise ValueError(msg)
    return ReferenceSurface(case=case, prices=prices, vegas=vegas)


def _reference_prices(cases: list[SurfaceCase], taus: FloatArray, damping: float) -> list[ReferenceSurface]:
    """Build accurate references once, independently of the FFT search grid."""
    log.info("Pricing %d quadrature reference surfaces ...", len(cases))
    return [_reference_surface(case, taus, damping) for case in cases]


def _fft_surface(
    reference: ReferenceSurface,
    taus: FloatArray,
    settings: VGSIFFTParams,
    grid_type: GridType,
    fixed_decay_rates: dict[str, FloatArray],
) -> FloatArray:
    """Construct the candidate grids and return synchronized FFT prices."""
    case = reference.case
    if grid_type == "standard_adaptive":
        tail_rates = _case_tail_rates(case, settings.damping)
    else:
        try:
            tail_rates = fixed_decay_rates[grid_type]
        except KeyError as error:
            msg = f"Missing fixed tail-decay curve for grid type {grid_type!r}."
            raise ValueError(msg) from error
    pricer = make_surface_pricer(
        taus,
        case.strikes,
        settings,
        tail_rates,
        label=f"{grid_type} {case.tail_decay_quantile} asset {case.asset_id}",
    )
    prices = pricer(case.index_laws[None, ...], case.residual_laws[None, ...], case.beta)
    return np.asarray(prices[0], dtype=float)


def _evaluate_grid(
    references: list[ReferenceSurface],
    taus: FloatArray,
    alpha: float,
    grid_size: int,
    alias_tol: float,
    grid_type: GridType,
    fixed_decay_rates: dict[str, FloatArray],
) -> list[ReportRow]:
    """Warm one candidate and aggregate accuracy and runtime by tail-decay quantile."""
    damping = alpha - 1.0
    settings = _grid_settings(damping, grid_size, alias_tol)

    # Compile every FFT length before measuring. Grid construction is still included below.
    for reference in references:
        _fft_surface(reference, taus, settings, grid_type, fixed_decay_rates)

    errors: dict[str, list[FloatArray]] = {quantile: [] for quantile, _ in TAIL_DECAY_QUANTILES}
    runtimes: dict[str, list[float]] = {quantile: [] for quantile, _ in TAIL_DECAY_QUANTILES}
    tail_decay: dict[str, list[float]] = {quantile: [] for quantile, _ in TAIL_DECAY_QUANTILES}
    for reference in references:
        started = perf_counter()
        prices = _fft_surface(reference, taus, settings, grid_type, fixed_decay_rates)
        elapsed_ms = 1_000.0 * (perf_counter() - started)
        scaled_error = np.abs(prices - reference.prices) / reference.vegas
        if np.any(~np.isfinite(scaled_error)):
            msg = (
                f"Non-finite FFT error for grid_type={grid_type}, alpha={alpha}, N={grid_size}, alias_tol={alias_tol}."
            )
            raise ValueError(msg)
        quantile = reference.case.tail_decay_quantile
        errors[quantile].append(scaled_error)
        runtimes[quantile].append(elapsed_ms)
        tail_decay[quantile].append(reference.case.tail_decay)

    rows: list[ReportRow] = []
    for quantile, _ in TAIL_DECAY_QUANTILES:
        group_errors = np.concatenate([values.ravel() for values in errors[quantile]])
        rows.append(
            {
                "grid_type": grid_type,
                "alpha": alpha,
                "damping": damping,
                "n_grid": grid_size,
                "alias_tol": alias_tol,
                "tail_decay": quantile,
                "average_tail_decay": float(np.mean(tail_decay[quantile])),
                "average_mae": float(np.mean(group_errors)),
                "worst_error": float(np.max(group_errors)),
                "average_runtime_ms": float(np.mean(runtimes[quantile])),
            }
        )
    return rows


def _write_report(rows: list[ReportRow]) -> None:
    """Sort, persist, and print the calibration report."""
    rows.sort(key=lambda row: float(row["average_mae"]))
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with REPORT_PATH.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        f"Sorted report: {REPORT_PATH}",
        "           grid_type  alpha       N  alias_tol tail_decay       avg_MAE      worst_err  avg_time_ms",
    ]
    lines.extend(
        (
            f"{row['grid_type']!s:>20s} {float(row['alpha']):6.3f} {int(row['n_grid']):7d} "
            f"{float(row['alias_tol']):10.1e} {row['tail_decay']!s:>10s} "
            f"{float(row['average_mae']):13.6e} {float(row['worst_error']):13.6e} "
            f"{float(row['average_runtime_ms']):12.3f}"
        )
        for row in rows
    )
    log.info("\n%s", "\n".join(lines))


def main() -> None:
    """Run the simulation, reference pricing, FFT search, and report."""
    if not log.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False
    jax.config.update("jax_enable_x64", val=True)
    settings = _read_config(CONFIG_PATH)
    config = build_config(n_steps=N_STEPS_OVERRIDE, config_path=CONFIG_PATH)
    burn_in = int(settings["run"]["burn_in"])

    log.info("Comparing %s FFT grid policies ...", ", ".join(GRID_TYPES))
    log.info("Simulating VGSI states without pricing ...")
    states = VGSIMarketDataSim(config).simulate(burn_in=burn_in, with_surfaces=False).paths.states
    cases, fixed_decay_rates = _select_cases(config, np.asarray(states, dtype=float))
    taus = np.asarray(config.grid.taus, dtype=float)
    references = _reference_prices(cases, taus, config.fft.damping)

    rows: list[ReportRow] = []
    combinations = list(product(GRID_TYPES, ALPHA_GRID, N_GRID, ALIAS_TOL))
    for number, (grid_name, alpha, grid_size, alias_tol) in enumerate(combinations, start=1):
        grid_type = cast("GridType", grid_name)
        log.info(
            "[%03d/%d] grid_type=%s, alpha=%g, N=%d, alias_tol=%g",
            number,
            len(combinations),
            grid_type,
            alpha,
            grid_size,
            alias_tol,
        )
        rows.extend(
            _evaluate_grid(
                references,
                taus,
                alpha,
                grid_size,
                alias_tol,
                grid_type,
                fixed_decay_rates[alpha],
            )
        )
    _write_report(rows)


if __name__ == "__main__":
    main()
