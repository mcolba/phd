"""VGSI market histories and final-date one-step spot/volatility scenarios."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from vol_risk.utils.validation import positive_int
from vol_risk.vol_sim.vgsi_engine import (
    FactorLaws,
    PathResult,
    StepInnovations,
    VGSIEngineConfig,
    _market_step_from_innovations,
    _market_step_with_innovations,
    _market_var,
    _MarketStepResult,
    _positive_spots,
    decode_state,
    factor_laws,
    simulate_paths,
)
from vol_risk.vol_sim.vgsi_surfaces import MarketSurfaceResult, price_surface_batch

if TYPE_CHECKING:
    from typing import TypeAlias

    from numpy.typing import NDArray

    FloatArray: TypeAlias = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class MarketSnapshot:
    """Final-date state and spots on the model-year clock; asset 0 is the index, 1..J are names."""

    time: float
    index_spot: float
    name_spot: FloatArray
    state: FloatArray


@dataclass(frozen=True, slots=True)
class MarketDataResult:
    """Shared configuration, canonical histories and optional all-path moneyness surfaces."""

    config: VGSIEngineConfig
    paths: PathResult
    surfaces: MarketSurfaceResult | None = None
    burn_in: int = 0
    start_time: float = 0.0

    def __post_init__(self) -> None:
        if (
            isinstance(self.start_time, (bool, np.bool_))
            or np.ndim(self.start_time) != 0
            or not np.isfinite(self.start_time)
            or self.start_time < 0.0
        ):
            msg = "start_time must be a finite non-negative scalar."
            raise ValueError(msg)

    def snapshot(self, step: int = -1, path_id: int = 0) -> MarketSnapshot:
        """Copy one stored checkpoint using the result's simulation clock."""
        n_paths, n_dates = self.paths.states.shape[:2]
        if isinstance(path_id, bool) or not isinstance(path_id, (int, np.integer)) or not 0 <= path_id < n_paths:
            msg = f"path_id must be an integer in [0, {n_paths})."
            raise ValueError(msg)
        if isinstance(step, bool) or not isinstance(step, (int, np.integer)) or not -n_dates <= step < n_dates:
            msg = f"step must be an integer in [{-n_dates}, {n_dates - 1}]."
            raise ValueError(msg)
        position = int(step) % n_dates
        return MarketSnapshot(
            time=self.start_time + position * self.config.dt,
            index_spot=float(self.paths.index_spot[path_id, position]),
            name_spot=self.paths.name_spot[path_id, :, position].copy(),
            state=self.paths.states[path_id, position].copy(),
        )

    def terminal_snapshot(self, path_id: int = 0) -> MarketSnapshot:
        """Copy the selected path's final checkpoint; burn-in precedes model time zero."""
        return self.snapshot(step=-1, path_id=path_id)


@dataclass(frozen=True, slots=True)
class ContinuationResult:
    """Paired P forecast samples: index spots (B,), name spots (B,J) and states (B,D).

    Optional surfaces are Q-priced at each sampled next state, so their variation
    across scenarios represents the P forecast distribution of tomorrow's IVs.
    """

    config: VGSIEngineConfig
    source: MarketSnapshot
    index_spot: FloatArray
    name_spot: FloatArray
    states: FloatArray
    seed: int | None
    surfaces: MarketSurfaceResult | None = None

    @property
    def time(self) -> float:
        """Return the next valuation time in model years."""
        return self.source.time + self.config.dt

    @property
    def index_log_return(self) -> FloatArray:
        """Return next-step index log returns (B,)."""
        return np.log(self.index_spot) - np.log(self.source.index_spot)

    @property
    def name_log_return(self) -> FloatArray:
        """Return next-step single-name log returns (B,J)."""
        return np.log(self.name_spot) - np.log(self.source.name_spot)


def _validate_snapshot(config: VGSIEngineConfig, snapshot: MarketSnapshot) -> None:
    """Validate a checkpoint before branching."""
    if not np.isfinite(snapshot.time) or snapshot.time < 0.0:
        msg = "snapshot.time must be finite and non-negative on the simulation clock."
        raise ValueError(msg)
    names = np.asarray(snapshot.name_spot, dtype=float)
    if names.shape != (config.n_names,) or not np.all(np.isfinite(names)) or np.any(names <= 0.0):
        msg = f"snapshot.name_spot must contain {config.n_names} finite positive spots."
        raise ValueError(msg)
    if not np.isfinite(snapshot.index_spot) or snapshot.index_spot <= 0.0:
        msg = "snapshot.index_spot must be finite and positive."
        raise ValueError(msg)
    if np.shape(snapshot.state) != (config.n_state,):
        msg = f"snapshot.state must have shape ({config.n_state},)."
        raise ValueError(msg)
    decode_state(snapshot.state, config.n_names, vol_floor=config.vol_floor)


def _copy_snapshot(config: VGSIEngineConfig, snapshot: MarketSnapshot) -> MarketSnapshot:
    """Validate a checkpoint and return an owned copy."""
    _validate_snapshot(config, snapshot)
    return MarketSnapshot(
        time=float(snapshot.time),
        index_spot=float(snapshot.index_spot),
        name_spot=np.asarray(snapshot.name_spot, dtype=float).copy(),
        state=np.asarray(snapshot.state, dtype=float).copy(),
    )


def _continuation(
    config: VGSIEngineConfig,
    source: MarketSnapshot,
    step: _MarketStepResult,
    *,
    seed: int | None,
    with_surfaces: bool,
    chunk_size: int,
) -> ContinuationResult:
    """Assemble spots and optional surfaces from one branched transition."""
    decode_state(step.state, config.n_names, vol_floor=config.vol_floor)
    index_spot = _positive_spots(np.log(source.index_spot) + step.index_return)
    name_spot = _positive_spots(np.log(source.name_spot) + step.name_return)
    surfaces = price_surface_batch(config, step.state, chunk_size=chunk_size) if with_surfaces else None
    return ContinuationResult(config, source, index_spot, name_spot, step.state, seed, surfaces)


def simulate_continuation(
    config: VGSIEngineConfig,
    snapshot: MarketSnapshot,
    *,
    n_scenarios: int,
    seed: int | None = 0,
    with_surfaces: bool = True,
    chunk_size: int = 32,
) -> ContinuationResult:
    """Forecast paired spots and VAR(1) states under P over ``config.dt`` years.

    Spot increments use the source state's VG laws tilted from Q to P by the
    configured growth premia. Their Gaussian drivers are correlated with the
    next-state innovations. Optional IV surfaces are repriced under Q from the
    sampled next states on the configured constant-tenor moneyness grid.
    With ``dt = 1/252``, the horizon is one trading day. Random streams are fresh.
    """
    source = _copy_snapshot(config, snapshot)
    positive_int(n_scenarios, "n_scenarios")
    model, params = _market_var(config)
    rng = np.random.default_rng(seed)
    gamma_rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1,)))
    dependence_rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(2,)))
    x = np.broadcast_to(source.state, (n_scenarios, config.n_state))
    step = _market_step_with_innovations(config, model, params, x, rng, gamma_rng, dependence_rng)
    return _continuation(config, source, step, seed=seed, with_surfaces=with_surfaces, chunk_size=chunk_size)


def simulate_continuation_from_innovations(
    config: VGSIEngineConfig,
    snapshot: MarketSnapshot,
    innovations: StepInnovations,
    *,
    with_surfaces: bool = True,
    chunk_size: int = 32,
) -> ContinuationResult:
    """Branch a checkpoint by actualising stored innovations (filtered historical simulation).

    Every innovation record is applied to the same source state: Gaussian drivers pass
    through the current VAR scales and correlation, Gamma-clock PITs are inverted under
    the current P laws and inverse-Gaussian PITs under the configured shape. One scenario
    is produced per record, so a path's own history yields a ``(n_steps,)`` forecast sample
    whose dependence structure is inherited from the realised, rather than fresh, noise.
    """
    if not isinstance(innovations, StepInnovations):
        msg = "innovations must be a StepInnovations instance."
        raise TypeError(msg)
    source = _copy_snapshot(config, snapshot)
    model, params = _market_var(config)
    x = np.broadcast_to(source.state, (innovations.n_transitions, config.n_state))
    step = _market_step_from_innovations(config, model, params, x, innovations)
    return _continuation(config, source, step, seed=None, with_surfaces=with_surfaces, chunk_size=chunk_size)


@dataclass(frozen=True, slots=True)
class VGSIMarketDataSim:
    """Thin coordinator for VGSI histories, normalized IV surfaces and terminal branching."""

    config: VGSIEngineConfig

    def simulate(self, *, burn_in: int = 0, with_surfaces: bool = True, chunk_size: int = 32) -> MarketDataResult:
        """Simulate all paths, optionally pricing each retained date's moneyness surface."""
        paths = simulate_paths(self.config, burn_in=burn_in)
        surfaces = price_surface_batch(self.config, paths.states, chunk_size=chunk_size) if with_surfaces else None
        return MarketDataResult(self.config, paths, surfaces, burn_in)

    def continue_one_step(
        self,
        market: MarketDataResult,
        *,
        path_id: int = 0,
        n_scenarios: int,
        seed: int | None = 0,
        with_surfaces: bool = True,
        chunk_size: int = 32,
    ) -> ContinuationResult:
        """Branch a selected path at its final retained date using that market's configuration."""
        return simulate_continuation(
            market.config,
            market.terminal_snapshot(path_id),
            n_scenarios=n_scenarios,
            seed=seed,
            with_surfaces=with_surfaces,
            chunk_size=chunk_size,
        )

    def continue_one_step_historical(
        self,
        market: MarketDataResult,
        *,
        path_id: int = 0,
        with_surfaces: bool = True,
        chunk_size: int = 32,
    ) -> ContinuationResult:
        """Branch a selected path at its final date by actualising that path's own historical innovations."""
        return simulate_continuation_from_innovations(
            market.config,
            market.terminal_snapshot(path_id),
            market.paths.innovations(path_id),
            with_surfaces=with_surfaces,
            chunk_size=chunk_size,
        )

    def next_step_laws(self, market: MarketDataResult, *, path_id: int = 0) -> FactorLaws:
        """Reconstruct the terminal factor laws for the upcoming return step, without sampling."""
        return factor_laws(market.config, market.terminal_snapshot(path_id).state)
