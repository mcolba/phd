"""Shared contracts for VAR, GARCH and composed observation-driven models.

Predict the next observation, score or sample it, then update process state.
"""

from __future__ import annotations

from abc import ABC
from dataclasses import dataclass
from typing import TYPE_CHECKING, Generic, Protocol, TypeVar, runtime_checkable

from vol_risk.utils._protocols import Array

if TYPE_CHECKING:
    from typing import TypeAlias

    import numpy as np
    from numpy.typing import ArrayLike, NDArray

    FloatArray: TypeAlias = NDArray[np.float64]

ParamsT = TypeVar("ParamsT")
ParamsT_contra = TypeVar("ParamsT_contra", contravariant=True)
StateT = TypeVar("StateT")


@dataclass(frozen=True, slots=True)
class FitResult(Generic[ParamsT, StateT]):
    """Fitted parameters, terminal state and conditional-likelihood diagnostics.

    final_state is recomputed at the selected parameters. log_likelihood is the raw
    sum of joint observation scores; n_observations excludes presample observations.
    """

    params: ParamsT
    final_state: StateT
    log_likelihood: float
    n_observations: int
    converged: bool
    message: str


class PredictiveLaw(Protocol):
    """Joint conditional distribution of the next observation, including its scale."""

    def log_prob(self, observation: ArrayLike) -> float:
        """Return one joint log density for a (K,) observation, including scale terms.

        Singular laws without an ordinary density must raise an actionable error.
        """
        ...

    def sample(self, rng: np.random.Generator) -> FloatArray:
        """Draw one (K,) observation without changing process state."""
        ...


class MeanModel(Protocol[ParamsT_contra, StateT]):
    """Conditional mean component, such as a constant mean or VAR of any order.

    State retains observation history after the latest observation. Initialization
    policy belongs to component configuration; calls do not mutate supplied state.
    """

    @property
    def n_series(self) -> int:
        """Return the number of observation coordinates K."""
        ...

    def initialize(self, params: ParamsT_contra, presample: ArrayLike) -> StateT:
        """Construct state from presample observations (T0, K)."""
        ...

    def predict(self, params: ParamsT_contra, state: StateT) -> FloatArray:
        """Return the next conditional mean (K,) without advancing state."""
        ...

    def update(self, params: ParamsT_contra, state: StateT, observation: ArrayLike) -> StateT:
        """Assimilate one observation (K,) and return the next mean-component state."""
        ...


class VarianceModel(Protocol[ParamsT_contra, StateT]):
    """Conditional variance/covariance component, such as constant covariance or GARCH.

    Predict full covariance (K, K), including (1, 1) for univariate models. State
    retains residual and covariance history; calls do not mutate supplied state.
    Initialization policy, including backcasting, belongs to component configuration.
    """

    @property
    def n_series(self) -> int:
        """Return the number of residual coordinates K."""
        ...

    def initialize(self, params: ParamsT_contra, residuals: ArrayLike) -> StateT:
        """Construct state from raw presample residuals (T0, K) under candidate mean parameters."""
        ...

    def predict(self, params: ParamsT_contra, state: StateT) -> FloatArray:
        """Return the next symmetric covariance (K, K), positive semidefinite for simulation.

        Ordinary density evaluation requires positive definiteness.
        """
        ...

    def update(self, params: ParamsT_contra, state: StateT, residual: ArrayLike) -> StateT:
        """Assimilate a residual (K,), retaining the covariance predicted for its observation.

        The coordinator computes the residual from the pre-update conditional mean;
        this update advances covariance history using predict(params, state).
        """
        ...


class InnovationDistribution(Protocol[ParamsT_contra]):
    """Joint standardized return innovations z, with zero mean and identity covariance.

    Parameters may include fitted tail or shape coefficients. Student-t innovations
    require degrees of freedom above two and variance normalization. Identity covariance
    does not imply independence. The coordinator maps z to returns as mean + L z;
    for positive-definite covariance, use its lower Cholesky factor for sampling and
    scoring, including the scale Jacobian in the return density.
    """

    @property
    def n_series(self) -> int:
        """Return the number of jointly distributed innovation coordinates K."""
        ...

    def log_prob(self, params: ParamsT_contra, innovation: ArrayLike) -> float:
        """Return the joint log density of standardized innovations (K,)."""
        ...

    def sample(self, params: ParamsT_contra, rng: np.random.Generator) -> FloatArray:
        """Draw standardized innovations (K,) from the declared joint distribution."""
        ...


class EconometricModel(Protocol[ParamsT, StateT]):
    """Model with explicit parameters and state, shared by fitting and simulation.

    State contains history after the latest observation; calls do not mutate it.
    Histories are (T, K), with (T,) accepted for univariate input; observations are
    (K,). Boundaries validate finite inputs, shape, series order, units and frequency.
    Initialization policy and fitting options belong to the model configuration.
    Composed models combine MeanModel, VarianceModel and InnovationDistribution
    components with matching n_series; fitting estimates their parameters jointly.
    Independent composition joins observations and sums log densities. VAR-GARCH
    composition shares observations and updates volatility from pre-update residuals.
    """

    @property
    def n_series(self) -> int:
        """Return the number of jointly modeled observation coordinates K."""
        ...

    def initialize(self, params: ParamsT, presample: ArrayLike) -> StateT:
        """Construct state after presample observations, which condition but are not scored."""
        ...

    def predict(self, params: ParamsT, state: StateT) -> PredictiveLaw:
        """Return the next observation's conditional law without advancing state."""
        ...

    def update(self, params: ParamsT, state: StateT, observation: ArrayLike) -> StateT:
        """Assimilate an observation, using its pre-update location for residual-based dynamics."""
        ...

    def fit(
        self,
        observations: ArrayLike,
        *,
        initial_params: ParamsT,
        presample: ArrayLike,
    ) -> FitResult[ParamsT, StateT]:
        """Fit by conditional likelihood over observations, conditioning on presample.

        Reinitialize for every candidate, enforce model-specific parameter constraints,
        and score each observation before updating. Fit declared free parameters jointly;
        recompute terminal state at the selected parameters and report convergence.
        """
        ...


class RiskFactorProcess(ABC):
    """E.g., GARCH, Neural-SDE, etc."""

    params: list[Array]  # needs a calibrated model

    def simulate(self, dim: tuple[int, int]) -> Array:
        raise NotImplementedError

    def sample_std_error(self, x: Array) -> Array:
        """Sample the standard error of the process at x."""
        raise NotImplementedError

    def actualise(self, x: Array) -> Array:
        """Scale by the current volatiltiy."""
        raise NotImplementedError

    def simulate_hist(x: Array) -> Array:
        """Poduce historical scenarios for the process."""
        raise NotImplementedError


@runtime_checkable
class RiskFactorProcessFitter(Protocol):
    """Protocol for fitting risk factor processes.

    Separates fitting logic from process dynamics, following JAX ecosystem style.
    """

    def fit(self, ts: Array, **kwargs) -> RiskFactorProcess:
        """Fit a risk factor process to historical data ts."""
        ...


class MultivariateProcess:
    """E.g., Univariate GARCH + Copula. Used in Monte Carlo engines"""

    marginals: list[RiskFactorProcess]
    corr: None  # "Copula"
