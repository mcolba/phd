"""Simulate one index and one single name with the VGSI Esscher engine and build the full report.

New-infrastructure version of the ``vg_param_term_esscher`` branch of ``vgsi_sim_index_name.py``
(same figures and tables). Model parameters follow the engine defaults, i.e. the best-tested
realism configuration ``balanced_fine_001`` of ``results/vgsi_realism_relaxed/report.html``; the
previous legacy-example settings are kept in comments. Select the residual
innovation model with ``RESIDUAL_DEPENDENCE`` below.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from statsmodels.graphics.tsaplots import plot_acf

from vol_risk.models import vg_term
from vol_risk.utils.plot_helpers import AXIS_LABELS
from vol_risk.vol_sim import ResidualDependenceConfig
from vol_risk.vol_sim import vgsi_engine as engine
from vol_risk.vol_sim.vgsi_fft import VGSIFFTParams
from vol_risk.vol_surface.moneyness import MoneynessGrid

if TYPE_CHECKING:
    from matplotlib.axes import Axes

ChangeMode = Literal["log", "simple"]
DependenceModel = Literal["gaussian", "shared_nig"]

N_DAYS = 252 * 20
DT = 1.0 / 252.0  # was 1.0 / 365.0
SEED = 49
BETA = (1.0,)  # One loading shared by P and Q; was (1.0,)
INDEX_PREMIUM = 0.04
RESIDUAL_PREMIUM = (0.02,)
TAU_REF = 0.5 / 12.0
VOL_FLOOR = 0.08
VARIANCE_TIMESCALE = 0.5
ETA_TIME_SHIFT = 0.02  # Years; set to 5.0 / 252.0 for a five-trading-day shift.
FFT = VGSIFFTParams(
    grid_type="aligned",
    damping=0.01,
    base_grid_size=32_768,
    alias_tol=1.0e-4,
)
QUAD_FALLBACK = False  # Set true to reprice unreliable FFT nodes with quadrature.
MONEYNESS_TYPE = "lkft"  # base/k, ks, kf, lkf, lkft, slkf, or delta.
MONEYNESS_SIGMA = 0.20  # Reference Black volatility for slkf and delta grids.
MONEYNESS_GRIDS = {
    "ks": np.linspace(0.7, 1.3, 15),
    "kf": np.linspace(0.7, 1.3, 15),
    "lkf": np.linspace(-0.3, 0.3, 15),
    "lkft": np.linspace(-0.6, 0.6, 15),  # was np.linspace(-0.8, 0.8, 7)
    "slkf": np.linspace(-2.0, 2.0, 15),
    "delta": np.linspace(0.01, 0.99, 15),
}
MONEYNESS = MONEYNESS_GRIDS[MONEYNESS_TYPE]
MONEYNESS_LABEL = AXIS_LABELS.get(MONEYNESS_TYPE, {"base": "$K$", "ks": "$K/S$"}.get(MONEYNESS_TYPE, MONEYNESS_TYPE))
MONEYNESS_LABEL = MONEYNESS_LABEL.replace(r"\sigma_{ATM}", r"\sigma_{ref}")
if MONEYNESS_TYPE == "delta":
    MONEYNESS_LABEL = r"Call delta (reference $\sigma$)"
MATURITIES = tuple(x / 12 for x in (1.0, 2.0, 3.0, 6.0, 9.0, 12.0, 18.0))
GRID = MoneynessGrid(
    moneyness=tuple(float(m) for m in MONEYNESS),
    taus=MATURITIES,
    moneyness_type=MONEYNESS_TYPE,
    sigma=MONEYNESS_SIGMA if MONEYNESS_TYPE in ("slkf", "delta") else None,
)
_GRID_STRIKES = GRID.strikes()
LABELS = tuple(
    f"{MONEYNESS_TYPE.upper()} {value:.2f} ({'OTM put' if strike < 100.0 else 'OTM call' if strike > 100.0 else 'ATM'})"
    for value, strike in zip(MONEYNESS, _GRID_STRIKES[0], strict=True)
)
ATM_K = int(np.argmin(np.abs(MONEYNESS - GRID.atm()[0])))
NAME_J = 0
PCA_CHANGE_MODE: ChangeMode = "log"
RETURN_ACF_MAX_LAG = 20
RETURN_ACF_ALPHA = 0.05
DEPENDENCE_WINDOW = 63
DEPENDENCE_TAU_IDX = 0
RESIDUAL_DEPENDENCE: DependenceModel = "gaussian"  # "gaussian" or "shared_nig"
INVERSE_GAUSSIAN_SHAPE = 8.0  # Used only by the shared-NIG model.

log = logging.getLogger(__name__)
log.setLevel(logging.INFO)


def _output_path(stem: str) -> Path:
    return Path(__file__).with_name(f"v2_{stem}.png")


# --------------------------------------------------------------------------------------
# Result adapters: legacy report helpers use IV cubes shaped (dates, moneyness, taus)
# --------------------------------------------------------------------------------------


def _iv_cubes(surfaces: engine.SurfaceResult) -> tuple[np.ndarray, np.ndarray]:
    """Return index and single-name IV cubes as ``(dates, n_moneyness, n_taus)``."""
    return np.transpose(surfaces.index_iv, (0, 2, 1)), np.transpose(surfaces.name_iv[NAME_J], (0, 2, 1))


def _base_parameter_paths(
    config: engine.VGSIEngineConfig, states: np.ndarray
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Return additive VG base paths ``(v0, k_bar, eta_bar, v_inf)`` for the index and name residual."""
    factors = engine.decode_state(states, config.n_names, vol_floor=config.vol_floor)
    labels = ("v0", "k_bar", "eta_bar", "v_inf")
    index = {label: factors[:, 0, i] for i, label in enumerate(labels)}
    name = {label: factors[:, 1 + NAME_J, i] for i, label in enumerate(labels)}
    return index, name


def _standard_vg_params(
    base: dict[str, np.ndarray], taus: np.ndarray, scaling: vg_term.AdditiveVGScaling
) -> dict[str, np.ndarray]:
    """Return standard VG ``(sigma, nu, theta)`` paths with shape ``(dates, n_taus)``."""
    sigma, nu, theta = vg_term.vg_params_at_tau(
        base["v0"][:, None], base["k_bar"][:, None], base["eta_bar"][:, None], base["v_inf"][:, None], taus, scaling
    )
    return {"sigma": sigma, "nu": nu, "theta": theta}


# --------------------------------------------------------------------------------------
# Statistics helpers
# --------------------------------------------------------------------------------------


def _safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    finite = np.isfinite(x) & np.isfinite(y)
    if finite.sum() < 2:
        return float("nan")
    x_clean, y_clean = x[finite], y[finite]
    if np.std(x_clean, ddof=1) == 0.0 or np.std(y_clean, ddof=1) == 0.0:
        return float("nan")
    return float(np.corrcoef(x_clean, y_clean)[0, 1])


def _skewness(x: np.ndarray) -> float:
    x_clean = x[np.isfinite(x)]
    if x_clean.size < 3:
        return float("nan")
    centered = x_clean - x_clean.mean()
    scale = np.sqrt(np.mean(centered * centered))
    return float(np.mean((centered / scale) ** 3)) if scale > 0.0 else float("nan")


def _kurtosis(x: np.ndarray) -> float:
    x_clean = x[np.isfinite(x)]
    if x_clean.size < 4:
        return float("nan")
    centered = x_clean - x_clean.mean()
    scale = np.sqrt(np.mean(centered * centered))
    return float(np.mean((centered / scale) ** 4)) if scale > 0.0 else float("nan")


def _mean_reversion_time_days(x: np.ndarray) -> float:
    x_clean = x[np.isfinite(x)]
    if x_clean.size < 3:
        return float("nan")
    y, lagged = x_clean[1:], x_clean[:-1]
    lagged_centered = lagged - lagged.mean()
    denom = float(lagged_centered @ lagged_centered)
    if denom == 0.0:
        return float("nan")
    phi = float((lagged_centered @ (y - y.mean())) / denom)
    return float(-1.0 / np.log(phi)) if 0.0 < phi < 1.0 else float("nan")


def _ffill_bfill(values: np.ndarray) -> np.ndarray:
    """Forward/backward fill NaNs along the first axis of an array of any shape."""
    flat = pd.DataFrame(values.reshape(values.shape[0], -1)).ffill(axis=0).bfill(axis=0).to_numpy()
    return flat.reshape(values.shape)


def _first_3_smile_pcs(
    smile_series: np.ndarray, change_mode: ChangeMode = "log"
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(pcs [3 x K], explained [3], scores [T x 3])`` of daily smile changes."""
    clean = _ffill_bfill(np.where(np.isfinite(smile_series) & (smile_series > 0.0), smile_series, np.nan))
    d_iv = np.diff(np.log(clean), axis=0) if change_mode == "log" else np.diff(clean, axis=0)
    if d_iv.shape[0] < 3:
        msg = "At least three finite smile changes are required for PCA."
        raise ValueError(msg)
    x = d_iv - d_iv.mean(axis=0, keepdims=True)
    _, singular_values, vh = np.linalg.svd(x, full_matrices=False)
    pcs = vh[:3] * np.where(vh[:3, ATM_K] < 0.0, -1.0, 1.0)[:, None]
    variances = singular_values * singular_values
    explained = variances[:3] / variances.sum() if variances.sum() > 0.0 else np.zeros(3)
    return pcs, explained, x @ pcs.T


def _first_3_surface_pcs(
    surface_series: np.ndarray, change_mode: ChangeMode = "log"
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Karhunen-Loeve decomposition of an IV surface following Cont & da Fonseca (2002).

    Eigenmodes are extracted from the daily variations of the surface; the PC processes are the
    projections of the day-0-referenced (log) surface onto each eigenmode (their eqs 20-21).
    Returns ``(pcs [3 x M x T], explained [3], inc_scores [N x 3], level_scores [V x 3])``.
    """
    clean = _ffill_bfill(np.where((surface_series <= 0.02) | (surface_series >= 3.0), np.nan, surface_series))
    levels = np.log(clean) if change_mode == "log" else clean
    d_iv = np.diff(levels, axis=0)
    if d_iv.shape[0] < 3:
        msg = "At least three finite surface changes are required for PCA."
        raise ValueError(msg)
    m_dim, tau_dim = surface_series.shape[1:]
    x = d_iv.reshape(d_iv.shape[0], -1)
    x = x - x.mean(axis=0, keepdims=True)
    _, singular_values, vh = np.linalg.svd(x, full_matrices=False)
    atm_flat_idx = ATM_K * tau_dim + tau_dim // 2
    flat_pcs = vh[:3] * np.where(vh[:3, atm_flat_idx] < 0.0, -1.0, 1.0)[:, None]
    variances = singular_values * singular_values
    explained = variances[:3] / variances.sum() if variances.sum() > 0.0 else np.zeros(3)
    level_flat = levels.reshape(levels.shape[0], -1)
    return flat_pcs.reshape(3, m_dim, tau_dim), explained, x @ flat_pcs.T, (level_flat - level_flat[0]) @ flat_pcs.T


def _finite_mean_std_surface(surface_series: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(surface_series, dtype=float)
    finite = np.isfinite(values)
    counts = finite.sum(axis=0)
    mean = np.divide(
        np.where(finite, values, 0.0).sum(axis=0), counts, out=np.full(values.shape[1:], np.nan), where=counts > 0
    )
    centered = np.where(finite, values - mean[None], 0.0)
    variance = np.divide(
        (centered * centered).sum(axis=0), counts - 1, out=np.full(values.shape[1:], np.nan), where=counts > 1
    )
    return mean, np.sqrt(variance)


def _finite_limits(*surfaces: np.ndarray) -> tuple[float, float]:
    finite_values = np.concatenate([np.ravel(surface[np.isfinite(surface)]) for surface in surfaces])
    if finite_values.size == 0:
        return 0.0, 1.0
    z_min, z_max = float(finite_values.min()), float(finite_values.max())
    if z_min == z_max:
        pad = max(abs(z_min) * 0.05, 1e-6)
        return z_min - pad, z_max + pad
    return z_min, z_max


# --------------------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------------------


def _print_iv_std_stats(index_ivs: np.ndarray, name_ivs: np.ndarray, tau_idx: int = 0) -> None:
    """Log daily IV standard deviation (and related stats) as a function of moneyness."""
    coordinate = MONEYNESS_TYPE.upper()
    lines = [f"\n{'=' * 80}", f"  Daily IV statistics by {coordinate}  (tau={MATURITIES[tau_idx]:.3f}y)"]
    hdr = f"  {coordinate:>10s}  {'mean IV':>10s}  {'std IV':>10s}  {'std log dIV':>12s}  {'std/ATM':>8s}"
    for asset_label, ivs in (("Index", index_ivs[:, :, tau_idx]), ("Name", name_ivs[:, :, tau_idx])):
        iv_clean = ivs[np.all(np.isfinite(ivs), axis=1)]
        d_logiv = np.diff(np.log(iv_clean), axis=0)
        mean_iv, std_iv, std_log = iv_clean.mean(axis=0), iv_clean.std(axis=0, ddof=1), d_logiv.std(axis=0, ddof=1)
        atm_std = std_iv[ATM_K]
        rel = std_iv / atm_std if atm_std > 0.0 else np.ones_like(std_iv)
        lines += [f"\n  {asset_label}", hdr]
        lines += [
            f"  {m:>10.2f}  {mean_iv[k]:>10.4f}  {std_iv[k]:>10.5f}  {std_log[k]:>12.5f}  {rel[k]:>8.3f}"
            for k, m in enumerate(MONEYNESS)
        ]
        lines.append(
            f"\n  ATM std = {atm_std:.5f}  |  annualised volvol = {atm_std * np.sqrt(252 / MATURITIES[0]):.4f}"
        )
    log.info("\n".join(lines))


def _print_log_iv_change_stats(
    index_ivs: np.ndarray, name_ivs: np.ndarray, idx_ret: np.ndarray, nm_ret: np.ndarray, tau_idx: int = 0
) -> None:
    """Print daily log-change statistics for ATM, butterfly, risk reversal and spot."""
    strikes = _GRID_STRIKES[tau_idx]
    put_k, call_k = int(np.argmin(strikes)), int(np.argmax(strikes))
    coordinate = MONEYNESS_TYPE.upper()
    lines = [
        f"\n{'=' * 80}",
        f"  Daily log-IV change statistics  (tau={MATURITIES[tau_idx]:.3f}y)",
        f"  {coordinate} nodes: put={MONEYNESS[put_k]:g}, ATM={MONEYNESS[ATM_K]:g}, call={MONEYNESS[call_k]:g}.",
        "  ATM = dlog IV(ATM); FLY = (dlog IV(put) + dlog IV(call))/2 - ATM;",
        "  RR = dlog IV(call) - dlog IV(put). Kurtosis: normal=3.",
        "  Spot = daily log price change.",
    ]
    hdr = f"  {'series':<6s}  {'daily std':>10s}  {'skewness':>10s}  {'kurtosis':>10s}"
    for asset_label, ivs, spot_ret in (("Index", index_ivs, idx_ret), ("Single name", name_ivs, nm_ret)):
        wing_atm_ivs = ivs[:, [put_k, ATM_K, call_k], tau_idx]
        log_ivs = np.full(wing_atm_ivs.shape, np.nan)
        np.log(wing_atm_ivs, out=log_ivs, where=np.isfinite(wing_atm_ivs) & (wing_atm_ivs > 0.0))
        put, atm, call = np.diff(log_ivs, axis=0).T
        series = (("ATM", atm), ("FLY", 0.5 * (put + call) - atm), ("RR", call - put), ("Spot", spot_ret))
        lines += [f"\n  {asset_label}", hdr]
        for label, changes in series:
            finite_changes = changes[np.isfinite(changes)]
            std = float(np.std(finite_changes, ddof=1)) if finite_changes.size > 1 else float("nan")
            lines.append(
                f"  {label:<6s}  {std:>10.5f}  {_skewness(finite_changes):>10.4f}  {_kurtosis(finite_changes):>10.4f}"
            )
    print("\n".join(lines), flush=True)  # noqa: T201


def _print_smile_spot_correlations(
    index_ivs: np.ndarray,
    name_ivs: np.ndarray,
    idx_ret: np.ndarray,
    nm_ret: np.ndarray,
    tau_idx: int = 0,
    change_mode: ChangeMode = "log",
) -> None:
    """Log correlation of PC1/PC2/PC3 score changes vs stock log-returns."""
    lines = [
        f"\n{'=' * 70}",
        f"  PC score changes ({change_mode} IV changes) vs spot log-returns  (tau={MATURITIES[tau_idx]:.2f}y)",
    ]
    for asset_label, smile_series, spot_ret in (
        ("Index", index_ivs[:, :, tau_idx], idx_ret),
        ("Name", name_ivs[:, :, tau_idx], nm_ret),
    ):
        _, explained, scores = _first_3_smile_pcs(smile_series, change_mode=change_mode)
        finite = np.all(np.isfinite(scores), axis=1) & np.isfinite(spot_ret)
        corr = np.corrcoef(np.column_stack([scores[finite], spot_ret[finite]]).T)
        col_labels = [f"PC{k + 1} ({explained[k]:.0%})" for k in range(3)] + ["spot ret"]
        lines.append(f"\n  {asset_label}\n  {'':18s}" + "".join(f"  {lbl:>13s}" for lbl in col_labels))
        lines += [
            f"  {row_lbl:18s}" + "".join(f"  {corr[i, j]:>13.4f}" for j in range(4))
            for i, row_lbl in enumerate(col_labels)
        ]
    log.info("\n".join(lines))


def _print_pc_time_series_stats(
    index_ivs: np.ndarray,
    name_ivs: np.ndarray,
    idx_ret: np.ndarray,
    nm_ret: np.ndarray,
    change_mode: ChangeMode = "log",
) -> None:
    """Print summary statistics for daily full-surface PC scores."""
    _, index_explained, index_inc, index_level = _first_3_surface_pcs(index_ivs, change_mode=change_mode)
    _, name_explained, name_inc, name_level = _first_3_surface_pcs(name_ivs, change_mode=change_mode)
    index_mask, name_mask = np.all(np.isfinite(index_inc), axis=1), np.all(np.isfinite(name_inc), axis=1)
    hdr = (
        f"  {'series':<6s}  {'daily std':>10s}  {'prop var':>10s}  {'kurtosis':>10s}  {'skewness':>10s}"
        f"  {'MR days':>10s}  {'corr spot':>10s}"
    )
    lines = [
        f"\n{'=' * 100}",
        f"  PC score statistics  (daily {change_mode}-IV changes, full surface)",
        "  Kurtosis: normal=3.",
        "\n  IDX",
        hdr,
    ]
    for i in range(3):
        inc, level = index_inc[:, i], index_level[:, i]
        lines.append(
            f"  PC{i + 1:<4d}  {np.std(inc, ddof=1):>10.5f}  {index_explained[i]:>10.4f}"
            f"  {_kurtosis(inc):>10.4f}  {_skewness(inc):>10.4f}  {_mean_reversion_time_days(level):>10.2f}"
            f"  {_safe_corr(inc, idx_ret[index_mask]):>10.4f}"
        )
    common = np.flatnonzero(index_mask & name_mask)
    index_common = index_inc[np.searchsorted(np.flatnonzero(index_mask), common)]
    name_common = name_inc[np.searchsorted(np.flatnonzero(name_mask), common)]
    lines += ["\n  SN", hdr + f"  {'corr IDX1':>10s}  {'corr IDX2':>10s}  {'corr IDX3':>10s}"]
    for i in range(3):
        inc, level = name_inc[:, i], name_level[:, i]
        idx_corrs = [_safe_corr(name_common[:, i], index_common[:, j]) for j in range(3)]
        lines.append(
            f"  PC{i + 1:<4d}  {np.std(inc, ddof=1):>10.5f}  {name_explained[i]:>10.4f}"
            f"  {_kurtosis(inc):>10.4f}  {_skewness(inc):>10.4f}  {_mean_reversion_time_days(level):>10.2f}"
            f"  {_safe_corr(inc, nm_ret[name_mask]):>10.4f}"
            f"  {idx_corrs[0]:>10.4f}  {idx_corrs[1]:>10.4f}  {idx_corrs[2]:>10.4f}"
        )
    print("\n".join(lines), flush=True)  # noqa: T201


def _print_vg_term_base_stats(index_params: dict[str, np.ndarray], name_params: dict[str, np.ndarray]) -> None:
    """Log start/end values for the additive VG base paths."""
    lines = [
        f"\n{'=' * 80}",
        "  Additive VG base parameters",
        f"  {'asset':<15s}  {'param':<8s}  {'start':>12s}  {'end':>12s}  {'mean':>12s}",
    ]
    for asset_label, params in (("Index", index_params), ("Name residual", name_params)):
        lines += [
            f"  {asset_label:<15s}  {label:<8s}  {values[0]:>12.5f}  {values[-1]:>12.5f}  {values.mean():>12.5f}"
            for label, values in params.items()
        ]
    log.info("\n".join(lines))


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------


def _plot_price_and_iv_paths(
    days: np.ndarray,
    index_price: np.ndarray,
    name_price: np.ndarray,
    index_ivs: np.ndarray,
    name_ivs: np.ndarray,
    beta: float,
    output_path: Path,
) -> None:
    """Plot price/log changes and 1M/1Y ATM, RR and FLY using the outer put/call grid nodes."""
    maturities = ((MATURITIES.index(1.0 / 12.0), "1M"), (MATURITIES.index(1.0), "1Y"))
    fig, axes = plt.subplots(4, 2, figsize=(14, 12), sharex=True, sharey="row")
    return_axes = [ax.twinx() for ax in axes[0]]
    return_axes[1].sharey(return_axes[0])
    for col, (asset, prices, ivs) in enumerate((("Index", index_price, index_ivs), ("SN", name_price, name_ivs))):
        price_ax = axes[0, col]
        price_label = "Price" if col == 0 else f"Price (shared beta={beta:g})"
        price_line = price_ax.plot(days, prices, color="C0", label=price_label)[0]
        returns_axis = return_axes[col]
        return_line = returns_axis.plot(
            days[1:],
            np.diff(np.log(prices)),
            color="C1",
            linestyle="--",
            linewidth=0.8,
            alpha=0.45,
            label="Daily log change",
        )[0]
        returns_axis.axhline(0.0, color="gray", linewidth=0.6, alpha=0.5)
        returns_axis.set_ylabel("Daily log change")
        returns_axis.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
        price_ax.set_title(f"{asset} - price path / daily log changes")
        price_ax.set_ylabel("Price")
        returns_axis.legend(handles=[price_line, return_line], fontsize="small")

        for tau_idx, tau_label in maturities:
            strikes = _GRID_STRIKES[tau_idx]
            put_k, call_k = int(np.argmin(strikes)), int(np.argmax(strikes))
            atm_k = int(np.argmin(np.abs(strikes - 100.0)))
            atm = ivs[:, atm_k, tau_idx]
            put, call = ivs[:, put_k, tau_idx], ivs[:, call_k, tau_idx]
            for row, values in enumerate((atm, call - put, 0.5 * (put + call) - atm), start=1):
                axes[row, col].plot(days, values, label=tau_label, linestyle="-" if tau_label == "1M" else "--")
        for row, (label, ylabel) in enumerate(
            (("ATM", "Implied vol"), ("RR", "IV(call) - IV(put)"), ("FLY", "(IV(put) + IV(call))/2 - ATM")), start=1
        ):
            ax = axes[row, col]
            ax.set_title(f"{asset} - {label} (1M / 1Y)")
            ax.set_ylabel(ylabel)
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
            ax.legend()
        axes[-1, col].set_xlabel("day")
    for ax in axes.flat:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=110)
    log.info("saved %s", output_path.name)


def _plot_iv_surface_summary(index_ivs: np.ndarray, name_ivs: np.ndarray, output_path: Path) -> None:
    index_mean, index_std = _finite_mean_std_surface(index_ivs)
    name_mean, name_std = _finite_mean_std_surface(name_ivs)
    mesh_money, mesh_taus = np.meshgrid(MONEYNESS, MATURITIES, indexing="ij")
    mean_limits, std_limits = _finite_limits(index_mean, name_mean), _finite_limits(index_std, name_std)
    fig = plt.figure(figsize=(12, 9))
    panels = (
        ("Index average IV surface", index_mean, mean_limits, "viridis"),
        ("Index IV standard deviation", index_std, std_limits, "magma"),
        ("Single name average IV surface", name_mean, mean_limits, "viridis"),
        ("Single name IV standard deviation", name_std, std_limits, "magma"),
    )
    for i, (title, surface, limits, cmap) in enumerate(panels, start=1):
        ax = fig.add_subplot(2, 2, i, projection="3d")
        ax.plot_surface(
            mesh_money, mesh_taus, surface, cmap=cmap, vmin=limits[0], vmax=limits[1], edgecolor="k", linewidth=0.2
        )
        ax.set_title(title, y=1.0, pad=0.0)
        ax.set_xlabel(MONEYNESS_LABEL)
        ax.set_ylabel("maturity")
        ax.set_zlim(*limits)
        ax.view_init(elev=24, azim=-130)
    fig.suptitle("Average implied-volatility surface and time-series dispersion")
    fig.subplots_adjust(left=0.0, right=1.0, top=0.94, bottom=0.02, wspace=0.0, hspace=0.05)
    fig.savefig(output_path, dpi=110)
    log.info("saved %s", output_path.name)


def _plot_sampled_smiles(
    index_ivs: np.ndarray, name_ivs: np.ndarray, output_path: Path, tau_idx: int = 0, n_smiles: int = 50
) -> None:
    """Plot 1x2 smile panels sampled at equal intervals (shortest maturity)."""
    sample_steps = np.linspace(0, index_ivs.shape[0] - 1, n_smiles).round().astype(int)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
    colors = plt.colormaps["viridis"](np.linspace(0.0, 1.0, sample_steps.size))
    for title, ax, smiles in (
        ("Index smiles", axes[0], index_ivs[:, :, tau_idx]),
        ("Single name smiles", axes[1], name_ivs[:, :, tau_idx]),
    ):
        for color, t in zip(colors, sample_steps, strict=True):
            ax.plot(MONEYNESS, smiles[t], "o-", color=color, linewidth=1.2, markersize=3.0)
        ax.set_title(f"{title} (tau={MATURITIES[tau_idx]:.2f}y)")
        ax.set_xlabel(MONEYNESS_LABEL)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("implied vol")
    fig.suptitle("Smiles sampled at equal intervals")
    fig.tight_layout()
    fig.savefig(output_path, dpi=110)
    log.info("saved %s", output_path.name)


def _plot_smile_pcs(
    index_smile_series: np.ndarray, name_smile_series: np.ndarray, output_path: Path, change_mode: ChangeMode = "log"
) -> None:
    index_pcs, index_explained, index_scores = _first_3_smile_pcs(index_smile_series, change_mode=change_mode)
    name_pcs, name_explained, name_scores = _first_3_smile_pcs(name_smile_series, change_mode=change_mode)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for col, (title, pcs, explained) in enumerate(
        (("Index", index_pcs, index_explained), ("Single name", name_pcs, name_explained))
    ):
        ax = axes[0, col]
        ax.plot(MONEYNESS, pcs[0], "o-", label=f"PC1 ({explained[0]:.1%})")
        ax.plot(MONEYNESS, pcs[1], "s--", label=f"PC2 ({explained[1]:.1%})")
        ax.plot(MONEYNESS, pcs[2], "^:", label=f"PC3 ({explained[2]:.1%})")
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_title(f"{title} - PC loadings")
        ax.set_xlabel(MONEYNESS_LABEL)
        ax.set_ylabel("loading")
        ax.legend()
    for col, (title, scores) in enumerate((("Index", index_scores), ("Single name", name_scores))):
        ax = axes[1, col]
        score_days = np.arange(len(scores))
        for k in range(3):
            ax.plot(score_days, scores[:, k], label=f"PC{k + 1}", alpha=0.8)
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_title(f"{title} - PC scores")
        ax.set_xlabel("day")
        ax.set_ylabel("score")
        ax.legend()
    fig.suptitle(f"PCA of daily {change_mode}-IV variations (1M smile)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=110)
    log.info("saved %s", output_path.name)


def _plot_surface_pcs(
    index_ivs: np.ndarray, name_ivs: np.ndarray, output_path: Path, change_mode: ChangeMode = "log"
) -> None:
    index_pcs, index_explained, _, _ = _first_3_surface_pcs(index_ivs, change_mode=change_mode)
    name_pcs, name_explained, _, _ = _first_3_surface_pcs(name_ivs, change_mode=change_mode)
    mesh_money, mesh_taus = np.meshgrid(MONEYNESS, MATURITIES, indexing="ij")
    vmax = float(np.max(np.abs(np.stack([index_pcs, name_pcs]))))
    zero_plane = np.zeros_like(mesh_money)
    fig = plt.figure(figsize=(8, 12))
    for row, pc_label in enumerate(("PC1", "PC2", "PC3")):
        for col, (title, pcs, explained) in enumerate(
            (("Index", index_pcs, index_explained), ("Single name", name_pcs, name_explained))
        ):
            ax = fig.add_subplot(3, 2, row * 2 + col + 1, projection="3d")
            ax.plot_surface(mesh_money, mesh_taus, zero_plane, color="0.7", alpha=0.12, edgecolor="none", shade=False)
            ax.plot_surface(
                mesh_money, mesh_taus, pcs[row], cmap="coolwarm", vmin=-vmax, vmax=vmax, edgecolor="k", linewidth=0.2
            )
            ax.set_title(f"{title} {pc_label} ({explained[row]:.1%})", y=1.0, pad=0.0)
            ax.set_xlabel(MONEYNESS_LABEL)
            ax.set_ylabel("maturity")
            ax.set_xlim(float(MONEYNESS.min()), float(MONEYNESS.max()))
            ax.set_ylim(float(min(MATURITIES)), float(max(MATURITIES)))
            ax.set_zlim(-vmax, vmax)
            ax.view_init(elev=24, azim=-130)
    fig.subplots_adjust(left=-0.02, right=1.02, top=0.97, bottom=0.10, wspace=-0.15, hspace=0.02)
    fig.savefig(output_path, dpi=110)
    log.info("saved %s", output_path.name)


def _add_term_transform_background(
    ax: Axes,
    days: np.ndarray,
    label: str,
    index_params: dict[str, np.ndarray],
    name_params: dict[str, np.ndarray],
    colors: tuple[str, str],
    taus: np.ndarray,
    scaling: vg_term.AdditiveVGScaling,
) -> None:
    """Shade the per-day range across maturities of the transformed coordinate behind a base path."""
    specs = {"v0": ("sigma", "sigma"), "k_bar": ("nu", r"$\hat{k}(\tau)$"), "eta_bar": ("eta", r"$\eta(\tau)$")}
    if label not in specs:
        return
    key, transformed_label = specs[label]
    for params, color, asset, alpha in (
        (index_params, colors[0], "index", 0.16),
        (name_params, colors[1], "name residual", 0.12),
    ):
        clock = vg_term.integrated_variance(
            taus[None, :], params["v0"][:, None], params["v_inf"][:, None], scaling.variance_timescale
        )
        if key == "sigma":
            values = np.sqrt(clock / taus[None, :])
        elif key == "nu":
            values = params["k_bar"][:, None] * clock**scaling.k_exp
        else:
            values = params["eta_bar"][:, None] * clock**scaling.eta_exp
        ax.fill_between(
            days,
            values.min(axis=1),
            values.max(axis=1),
            color=color,
            alpha=alpha,
            linewidth=0.0,
            zorder=0,
            label=f"{asset} {transformed_label} maturity range",
        )


def _plot_parameter_paths(
    days: np.ndarray,
    index_params: dict[str, np.ndarray],
    name_params: dict[str, np.ndarray],
    title: str,
    output_path: Path,
    taus: np.ndarray,
    scaling: vg_term.AdditiveVGScaling,
) -> None:
    labels = tuple(index_params)
    range_labels = {"k_bar": r"$\hat{k}(\tau)$", "eta_bar": r"$\eta(\tau)$"}
    fig, axes = plt.subplots(len(labels), 1, figsize=(12, 8), sharex=True)
    for ax, label in zip(np.atleast_1d(axes), labels, strict=True):
        index_line = ax.plot(days, index_params[label], label="index")[0]
        name_line = ax.plot(days, name_params[label], label="name residual")[0]
        range_ax = ax
        if label in range_labels:
            range_ax = ax.twinx()
            range_ax.set_ylabel(range_labels[label])
            range_ax.set_zorder(ax.get_zorder() - 1)
            ax.patch.set_visible(False)
        _add_term_transform_background(
            range_ax,
            days,
            label,
            index_params,
            name_params,
            (index_line.get_color(), name_line.get_color()),
            taus,
            scaling,
        )
        ax.set_ylabel(label)
        handles, legend_labels = ax.get_legend_handles_labels()
        if range_ax is not ax:
            range_handles, range_legend_labels = range_ax.get_legend_handles_labels()
            handles += range_handles
            legend_labels += range_legend_labels
        ax.legend(handles, legend_labels)
    axes[0].set_title(title)
    axes[-1].set_xlabel("day")
    fig.tight_layout()
    fig.savefig(output_path, dpi=110)
    log.info("saved %s", output_path.name)


def _plot_vg_term_standard_parameter_paths(
    days: np.ndarray,
    index_params: dict[str, np.ndarray],
    name_params: dict[str, np.ndarray],
    taus: np.ndarray,
    scaling: vg_term.AdditiveVGScaling,
    output_path: Path,
) -> None:
    """Plot reconstructed standard VG parameter paths for maturities from 2w to 2y."""
    index_vg = _standard_vg_params(index_params, taus, scaling)
    name_vg = _standard_vg_params(name_params, taus, scaling)
    tau_labels = [f"{52 * tau:.0f}w" if tau < 2.0 / 12.0 else f"{12 * tau:.0f}m" for tau in taus]
    tau_labels[-1] = "2y"
    fig, axes = plt.subplots(3, 2, figsize=(13, 9), sharex=True)
    for row, label in enumerate(("sigma", "nu", "theta")):
        for col, (asset_label, params) in enumerate((("Index", index_vg), ("Name residual", name_vg))):
            ax = axes[row, col]
            for tau_idx, tau_label in enumerate(tau_labels):
                ax.plot(days, params[label][:, tau_idx], linewidth=1.1, label=tau_label)
            ax.set_title(f"{asset_label} standard VG {label}")
            ax.set_ylabel(label)
            ax.grid(alpha=0.25)
            if row == 0:
                ax.legend(ncol=3, fontsize=8)
    axes[-1, 0].set_xlabel("day")
    axes[-1, 1].set_xlabel("day")
    fig.suptitle("Reconstructed standard VG parameter paths (2w-2y maturities)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=110)
    log.info("saved %s", output_path.name)


def _rolling_dependence_statistics(
    config: engine.VGSIEngineConfig,
    result: engine.VGSIEngineResult,
    window: int,
    tau_idx: int = 0,
) -> pd.DataFrame:
    """Return conditional P dependence and trailing sample estimates, indexed by the return's ending day."""
    if isinstance(window, bool) or not isinstance(window, (int, np.integer)) or window < 2:
        msg = "window must be an integer of at least two observations."
        raise ValueError(msg)
    paths, surfaces, p = result.paths, result.surfaces, result.surface_path
    tau = config.grid.taus[tau_idx]
    index_fwd = config.spot * np.exp((config.r - config.q_idx) * tau)
    name_fwd = config.spot * np.exp((config.r - config.q_sn) * tau)
    index_atm = int(np.argmin(np.abs(np.log(surfaces.index_strikes[tau_idx] / index_fwd))))
    name_atm = int(np.argmin(np.abs(np.log(surfaces.name_strikes[tau_idx] / name_fwd))))
    days = np.arange(1, paths.index_spot.shape[-1])
    index_return = pd.Series(np.diff(np.log(paths.index_spot[p])), index=days)
    name_return = pd.Series(np.diff(np.log(paths.name_spot[p, NAME_J])), index=days)
    iv = pd.DataFrame(
        {
            "index": surfaces.index_iv[:, tau_idx, index_atm],
            "name": surfaces.name_iv[NAME_J, :, tau_idx, name_atm],
        }
    )
    iv = iv.where(np.isfinite(iv) & (iv > 0.0))
    iv_changes = np.log(iv).diff().iloc[1:]
    iv_changes.index = days

    laws = engine.factor_laws(config, paths.states[p, :-1])
    si, ni, ti = laws.index_p.T
    sr, nr, tr = laws.residual_p[:, NAME_J].T
    index_variance = config.dt * (si * si + ni * ti * ti)
    residual_variance = config.dt * (sr * sr + nr * tr * tr)
    beta = config.beta[NAME_J]
    name_variance = beta * beta * index_variance + residual_variance
    conditional_corr = np.divide(
        beta * index_variance,
        np.sqrt(index_variance * name_variance),
        out=np.full_like(index_variance, np.nan),
        where=(index_variance > 0.0) & (name_variance > 0.0),
    )
    index_window = index_return.rolling(window, min_periods=window)
    index_sample_variance = index_window.var(ddof=1)
    sample_covariance = index_window.cov(name_return, ddof=1)
    return pd.DataFrame(
        {
            "conditional_return_corr": conditional_corr,
            "rolling_return_corr": index_window.corr(name_return),
            "rolling_iv_corr": iv_changes["index"].rolling(window, min_periods=window).corr(iv_changes["name"]),
            "true_beta": beta,
            "rolling_beta": sample_covariance / index_sample_variance.where(index_sample_variance > 0.0),
        },
        index=days,
    )


def _plot_rolling_dependence(
    config: engine.VGSIEngineConfig,
    result: engine.VGSIEngineResult,
    output_path: Path,
    window: int,
    tau_idx: int = 0,
) -> None:
    """Plot index/name return correlation, ATM log-IV-change correlation and rolling OLS beta."""
    statistics = _rolling_dependence_statistics(config, result, window, tau_idx)
    days = statistics.index.to_numpy()
    sample_label = f"{window}-day trailing estimate"
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True, constrained_layout=True)
    axes[0].plot(days, statistics["conditional_return_corr"], label="Conditional correlation (P)", linewidth=0.8)
    axes[0].plot(days, statistics["rolling_return_corr"], label=sample_label, linewidth=1.0)
    axes[0].set(title="Index / single-name log-return correlation", ylabel="Correlation", ylim=(-1.0, 1.0))
    axes[1].plot(days, statistics["rolling_iv_corr"], label=sample_label, linewidth=1.0)
    axes[1].set(
        title=f"Index / single-name ATM log-IV-change correlation ({12 * config.grid.taus[tau_idx]:g}M)",
        ylabel="Correlation",
        ylim=(-1.0, 1.0),
    )
    axes[2].plot(days, statistics["true_beta"], label="True beta (P)", color="black", linestyle="--")
    axes[2].plot(days, statistics["rolling_beta"], label=f"{window}-day rolling OLS beta", color="C1", linewidth=1.0)
    axes[2].set(title="Single-name exposure to index returns", xlabel="Day", ylabel="Beta")
    for ax in axes:
        ax.axhline(0.0, color="gray", linewidth=0.5)
        ax.grid(alpha=0.25)
        ax.legend(loc="upper right")
    # fig.suptitle("Index / single-name dependence")
    fig.savefig(output_path, dpi=110)
    log.info("saved %s", output_path.name)


def _plot_return_autocorrelations(
    index_price: np.ndarray, name_price: np.ndarray, output_path: Path, max_lag: int, alpha: float
) -> None:
    """Plot prices, log changes and their ACFs in the stylised-facts notebook layout."""
    fig, axes = plt.subplots(2, 4, figsize=(20, 6), squeeze=False, constrained_layout=True)
    for row, (label, prices) in enumerate((("Index", index_price), ("Name", name_price))):
        days = np.arange(prices.size)
        returns = np.diff(np.log(prices))
        axes[row, 0].plot(days, prices, color="C0", linewidth=0.7)
        axes[row, 0].set(title=f"{label}: price", xlabel="Day", ylabel="Price")
        axes[row, 1].plot(days[1:], returns, color="C1", linewidth=0.6)
        axes[row, 1].set(title=f"{label}: daily log changes", xlabel="Day", ylabel="Log change")
        axes[row, 1].yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
        for column, values, title in ((2, returns, "log changes"), (3, returns**2, "squared log changes")):
            ax = axes[row, column]
            if values.size > 1 and np.all(np.isfinite(values)) and np.ptp(values) > 0.0:
                plot_acf(
                    values,
                    ax=ax,
                    lags=min(max_lag, values.size - 1),
                    alpha=alpha,
                    zero=False,
                    bartlett_confint=True,
                    auto_ylims=True,
                )
            else:
                ax.text(0.5, 0.5, "ACF undefined\n(short, constant or non-finite series)", ha="center", va="center")
            ax.set(title=f"{label}: ACF of {title}", xlabel="Lag (days)", ylabel="ACF")
    fig.suptitle(f"Spot-return dynamics; {1.0 - alpha:.0%} pointwise Bartlett ACF bands")
    fig.savefig(output_path, dpi=110)
    log.info("saved %s", output_path.name)


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------


def _engine_config(
    residual_dependence: DependenceModel = RESIDUAL_DEPENDENCE,
    inverse_gaussian_shape: float = INVERSE_GAUSSIAN_SHAPE,
) -> engine.VGSIEngineConfig:
    """Build the report configuration for the selected residual model."""
    return engine.VGSIEngineConfig(
        index=replace(engine.default_index_factor(), premium=INDEX_PREMIUM),
        residuals=tuple(replace(engine.default_residual_factor(), premium=premium) for premium in RESIDUAL_PREMIUM),
        residual_dependence=ResidualDependenceConfig(
            distribution=residual_dependence,
            inverse_gaussian_shape=inverse_gaussian_shape,
        ),
        beta=BETA,
        scaling=vg_term.AdditiveVGScaling(
            variance_timescale=VARIANCE_TIMESCALE,
            eta_time_shift=ETA_TIME_SHIFT,
        ),
        tau_ref=TAU_REF,
        vol_floor=VOL_FLOOR,
        dt=DT,
        n_steps=N_DAYS,
        n_paths=1,
        seed=SEED,
        grid=GRID,
        fft=FFT,
    )


def main(
    residual_dependence: DependenceModel = RESIDUAL_DEPENDENCE,
    inverse_gaussian_shape: float = INVERSE_GAUSSIAN_SHAPE,
) -> None:
    config = _engine_config(residual_dependence, inverse_gaussian_shape)
    log.info(
        "Residual v0 innovations: %s%s",
        config.residual_dependence.distribution,
        (
            f" (inverse-Gaussian shape={config.residual_dependence.inverse_gaussian_shape:g})"
            if config.residual_dependence.distribution == "shared_nig"
            else ""
        ),
    )
    log.info(
        "Inverse Esscher: shared beta=%s; annual index premium=%.2f%%; residual premia=%s",
        config.beta,
        100.0 * config.index.premium,
        tuple(f.premium for f in config.residuals),
    )
    result = engine.simulate(config, quad_fallback=QUAD_FALLBACK)
    paths, surfaces, p = result.paths, result.surfaces, result.surface_path
    index_ivs, name_ivs = _iv_cubes(surfaces)
    index_price, name_price = paths.index_spot[p], paths.name_spot[p, NAME_J]
    days = np.arange(config.n_steps + 1)
    idx_ret, nm_ret = np.diff(np.log(index_price)), np.diff(np.log(name_price))
    log.info("corr(index, name) returns (path %d): %.2f", p, np.corrcoef(idx_ret, nm_ret)[0, 1])
    log.info("Index price S0=%.1f -> S_T mean=%.2f", index_price[0], paths.index_spot[:, -1].mean())
    log.info("Name price  S0=%.1f -> S_T mean=%.2f", name_price[0], paths.name_spot[:, NAME_J, -1].mean())
    log.info("Index ATM(1M) vol: start=%.3f end=%.3f", index_ivs[0, ATM_K, 0], index_ivs[-1, ATM_K, 0])
    log.info("Name  ATM(1M) vol: start=%.3f end=%.3f", name_ivs[0, ATM_K, 0], name_ivs[-1, ATM_K, 0])
    laws = engine.factor_laws(config, paths.states[:, :-1])
    log.info(
        "Q-to-P tilts xi: index [%.4f, %.4f]; residual [%.4f, %.4f]",
        laws.index_xi.min(),
        laws.index_xi.max(),
        laws.residual_xi.min(),
        laws.residual_xi.max(),
    )

    _plot_price_and_iv_paths(
        days, index_price, name_price, index_ivs, name_ivs, config.beta[NAME_J], _output_path("vgsi_sim_index_name")
    )
    _plot_iv_surface_summary(index_ivs, name_ivs, _output_path("vgsi_sim_average_iv_surface"))
    _plot_sampled_smiles(index_ivs, name_ivs, _output_path("vgsi_sim_smiles"), tau_idx=0)
    _plot_smile_pcs(
        index_ivs[:, :, 0], name_ivs[:, :, 0], _output_path("vgsi_sim_smile_pcs"), change_mode=PCA_CHANGE_MODE
    )
    _plot_surface_pcs(index_ivs, name_ivs, _output_path("vgsi_sim_surface_pcs"), change_mode=PCA_CHANGE_MODE)

    index_base, name_base = _base_parameter_paths(config, paths.states[p])
    _print_vg_term_base_stats(index_base, name_base)
    _plot_parameter_paths(
        days,
        index_base,
        name_base,
        "Additive VG deterministic-variance base paths",
        _output_path("vgsi_sim_vgsi_params"),
        np.asarray(MATURITIES),
        config.scaling,
    )
    _plot_vg_term_standard_parameter_paths(
        days,
        index_base,
        name_base,
        np.geomspace(2.0 / 52.0, 2.0, 7),
        config.scaling,
        _output_path("vgsi_sim_standard_vg_params_2w_2y"),
    )
    _print_iv_std_stats(index_ivs, name_ivs, tau_idx=0)
    _print_log_iv_change_stats(index_ivs, name_ivs, idx_ret, nm_ret, tau_idx=0)
    _print_pc_time_series_stats(index_ivs, name_ivs, idx_ret, nm_ret, change_mode=PCA_CHANGE_MODE)
    _print_smile_spot_correlations(index_ivs, name_ivs, idx_ret, nm_ret, tau_idx=0, change_mode=PCA_CHANGE_MODE)
    _plot_return_autocorrelations(
        index_price,
        name_price,
        _output_path("vgsi_sim_return_autocorrelations"),
        max_lag=RETURN_ACF_MAX_LAG,
        alpha=RETURN_ACF_ALPHA,
    )
    _plot_rolling_dependence(
        config,
        result,
        _output_path("vgsi_sim_rolling_dependence"),
        window=DEPENDENCE_WINDOW,
        tau_idx=DEPENDENCE_TAU_IDX,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
