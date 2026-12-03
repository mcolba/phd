"""VAR(p) parameters, pure numerical kernels and a thin MeanModel wrapper."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, TypeAlias

import numpy as np
from numpy.typing import NDArray

from vol_risk.utils.validation import finite_array, positive_int
from vol_risk.vol_sim._protocols import MeanModel

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import ArrayLike

FloatArray: TypeAlias = NDArray[np.float64]


@dataclass(frozen=True, init=False)
class VARParams:
    """VAR(p): x[t+1] = intercept + sum(a[lag] @ x[t-lag]) + D @ u[t+1].

    a has shape (p, K, K), with indices [lag, output, input]. d contains K innovation
    standard deviations and D = diag(d). corr is the (M, M) correlation matrix of
    standardized shocks: the first K drive the state; M-K trailing coordinates are
    extra standard-normal shocks. d defaults to ones and corr to identity (K, K).
    The intercept is not the unconditional mean. Arrays are owned and read-only;
    a is unrestricted and zero d supports deterministic state coordinates.
    """

    intercept: FloatArray
    a: FloatArray
    d: FloatArray
    corr: FloatArray

    def __init__(
        self,
        intercept: ArrayLike,
        a: ArrayLike,
        d: ArrayLike | None = None,
        corr: ArrayLike | None = None,
    ) -> None:
        intercept_arr = finite_array(intercept, "intercept")
        a_arr = finite_array(a, "a")
        if intercept_arr.ndim != 1 or intercept_arr.size == 0:
            msg = "intercept must be a non-empty vector with shape (n_series,)."
            raise ValueError(msg)
        n_series = intercept_arr.size
        if a_arr.ndim != 3 or a_arr.shape[0] == 0 or a_arr.shape[1:] != (n_series, n_series):
            msg = "a must have shape (order, n_series, n_series), with order >= 1."
            raise ValueError(msg)
        d_arr = np.ones(n_series) if d is None else finite_array(d, "d")
        if d_arr.shape != (n_series,) or np.any(d_arr < 0.0):
            msg = f"d must contain {n_series} non-negative innovation standard deviations."
            raise ValueError(msg)
        corr_arr = np.eye(n_series) if corr is None else finite_array(corr, "corr")
        if corr_arr.ndim != 2 or corr_arr.shape[0] != corr_arr.shape[1] or corr_arr.shape[0] < n_series:
            msg = "corr must be square with dimension >= n_series."
            raise ValueError(msg)
        if not np.allclose(np.diag(corr_arr), 1.0, rtol=0.0, atol=1e-12):
            msg = "corr must have a unit diagonal."
            raise ValueError(msg)
        if not np.allclose(corr_arr, corr_arr.T, rtol=0.0, atol=1e-12):
            msg = "corr must be symmetric positive definite."
            raise ValueError(msg)
        for name, array in (("intercept", intercept_arr), ("a", a_arr), ("d", d_arr), ("corr", corr_arr)):
            owned = array.copy()
            owned.setflags(write=False)
            object.__setattr__(self, name, owned)
        _ = self.chol

    @cached_property
    def chol(self) -> FloatArray:
        """Derive the lower Cholesky factor of corr; exclude this cache from serialization."""
        try:
            factor = np.asarray(np.linalg.cholesky(self.corr), dtype=float)
        except np.linalg.LinAlgError as exc:
            msg = "corr must be symmetric positive definite."
            raise ValueError(msg) from exc
        factor.setflags(write=False)
        return factor

    @property
    def n_series(self) -> int:
        """Return the observation dimension."""
        return self.intercept.size

    @property
    def order(self) -> int:
        """Return the number of autoregressive lags."""
        return int(self.a.shape[0])

    @property
    def n_shocks(self) -> int:
        """Return the joint shock dimension, including extra coordinates."""
        return int(self.corr.shape[0])


def _initialize(history: FloatArray, order: int) -> FloatArray:
    return history[-order:][::-1].copy()


def _predict(params: VARParams, state: FloatArray) -> FloatArray:
    return np.asarray(params.intercept + np.einsum("lij,...lj->...i", params.a, state), dtype=float)


def _update(state: FloatArray, observation: FloatArray) -> FloatArray:
    return np.concatenate((observation[..., np.newaxis, :], state[..., :-1, :]), axis=-2)


def _draw_shocks(d: FloatArray, chol: FloatArray, independent: FloatArray) -> tuple[FloatArray, FloatArray]:
    standardized = independent @ chol.T
    return standardized[:, : d.size] * d, standardized[:, d.size :]


def compose(blocks: Sequence[VARParams]) -> VARParams:
    """Combine independent VAR blocks, padding lags and ordering state shocks before extras."""
    if not blocks or any(not isinstance(block, VARParams) for block in blocks):
        msg = "blocks must be a non-empty sequence of VARParams."
        raise ValueError(msg)
    n_series = sum(block.n_series for block in blocks)
    n_shocks = sum(block.n_shocks for block in blocks)
    a = np.zeros((max(block.order for block in blocks), n_series, n_series))
    corr = np.zeros((n_shocks, n_shocks))
    state_rows = list[int]()
    extra_rows = list[int]()
    state_offset = shock_offset = 0
    for block in blocks:
        state_end = state_offset + block.n_series
        shock_end = shock_offset + block.n_shocks
        a[: block.order, state_offset:state_end, state_offset:state_end] = block.a
        corr[shock_offset:shock_end, shock_offset:shock_end] = block.corr
        state_rows.extend(range(shock_offset, shock_offset + block.n_series))
        extra_rows.extend(range(shock_offset + block.n_series, shock_end))
        state_offset, shock_offset = state_end, shock_end
    order = state_rows + extra_rows
    return VARParams(
        intercept=np.concatenate([block.intercept for block in blocks]),
        a=a,
        d=np.concatenate([block.d for block in blocks]),
        corr=corr[np.ix_(order, order)],
    )


class VAR(MeanModel[VARParams, FloatArray]):
    """Thin VAR(p) interface; order defaults to one and parameters/state stay explicit.

    State is (..., p, K), newest observation first; leading axes represent batches.
    initialize consumes chronological presample (T0, K), also accepting univariate
    (T0,). Predict returns (..., K); update/step retain all lag coordinates.
    """

    __slots__ = ("_n_series", "_order")

    def __init__(self, n_series: int = 1, order: int = 1) -> None:
        positive_int(n_series, "n_series")
        positive_int(order, "order")
        self._n_series = n_series
        self._order = order

    @property
    def n_series(self) -> int:
        """Return the configured observation dimension."""
        return self._n_series

    @property
    def order(self) -> int:
        """Return the configured lag order."""
        return self._order

    def _check_params(self, params: VARParams) -> None:
        if not isinstance(params, VARParams):
            msg = "params must be a VARParams instance."
            raise TypeError(msg)
        if (params.order, params.n_series) != (self.order, self.n_series):
            msg = f"a must have shape {(self.order, self.n_series, self.n_series)}."
            raise ValueError(msg)

    def _state(self, params: VARParams, state: ArrayLike) -> FloatArray:
        self._check_params(params)
        array = finite_array(state, "state")
        if array.ndim < 2 or array.shape[-2:] != (self.order, self.n_series):
            msg = f"state must have shape (..., {self.order}, {self.n_series}), newest observation first."
            raise ValueError(msg)
        return array

    def initialize(self, params: VARParams, presample: ArrayLike) -> FloatArray:
        """Copy the final p presample observations into a new state (p, K)."""
        self._check_params(params)
        history = finite_array(presample, "presample")
        if history.ndim == 1 and self.n_series == 1:
            history = history[:, np.newaxis]
        if history.ndim != 2 or history.shape[1] != self.n_series or history.shape[0] < self.order:
            msg = f"presample must have shape (T0, {self.n_series}) with at least {self.order} observations."
            raise ValueError(msg)
        return _initialize(history, self.order)

    def predict(self, params: VARParams, state: FloatArray) -> FloatArray:
        """Return the next conditional mean without advancing state."""
        state_arr = self._state(params, state)
        with np.errstate(over="ignore", invalid="ignore"):
            mean = _predict(params, state_arr)
        return finite_array(mean, "VAR prediction")

    def update(self, params: VARParams, state: FloatArray, observation: ArrayLike) -> FloatArray:
        """Assimilate (..., K) observations into a new lag state; accept scalar univariate input."""
        state_arr = self._state(params, state)
        observation_arr = finite_array(observation, "observation")
        expected = (*state_arr.shape[:-2], self.n_series)
        if observation_arr.ndim == 0 and expected == (1,):
            observation_arr = observation_arr.reshape(1)
        if observation_arr.shape != expected:
            msg = f"observation must have shape {expected}."
            raise ValueError(msg)
        return _update(state_arr, observation_arr)

    def step(self, params: VARParams, state: FloatArray, innovation: ArrayLike) -> FloatArray:
        """Advance lag state using an already scaled innovation (..., K)."""
        mean = self.predict(params, state)
        innovation_arr = finite_array(innovation, "innovation")
        if innovation_arr.shape != mean.shape:
            msg = f"innovation must have shape {mean.shape}."
            raise ValueError(msg)
        return self.update(params, state, mean + innovation_arr)

    def draw_shocks(self, params: VARParams, rng: np.random.Generator, n_paths: int) -> tuple[FloatArray, FloatArray]:
        """Draw paired scaled state innovations (N, K) and extra shocks (N, M-K)."""
        innovations, extras, _ = self.draw_shocks_with_iid(params, rng, n_paths)
        return innovations, extras

    def draw_shocks_with_iid(
        self,
        params: VARParams,
        rng: np.random.Generator,
        n_paths: int,
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Draw paired shocks and return their pre-Cholesky iid normal drivers."""
        self._check_params(params)
        positive_int(n_paths, "n_paths")
        independent = rng.standard_normal((n_paths, params.n_shocks))
        innovations, extras = self.transform_shocks(params, independent)
        return innovations, extras, independent

    def transform_shocks(self, params: VARParams, independent: ArrayLike) -> tuple[FloatArray, FloatArray]:
        """Map iid standard normals (N, M) to scaled state innovations (N, K) and extra shocks (N, M-K)."""
        self._check_params(params)
        independent_arr = finite_array(independent, "iid normal shocks")
        if independent_arr.ndim != 2 or independent_arr.shape[1] != params.n_shocks:
            msg = f"iid normal shocks must have shape (n_paths, {params.n_shocks})."
            raise ValueError(msg)
        with np.errstate(over="ignore", invalid="ignore"):
            innovations, extras = _draw_shocks(params.d, params.chol, independent_arr)
        return finite_array(innovations, "VAR innovations"), finite_array(extras, "extra shocks")
