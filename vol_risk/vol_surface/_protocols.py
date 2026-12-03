"""Volatility interpolation, surface and factor-encoding contracts."""

from typing import Protocol, runtime_checkable

from vol_risk.utils._protocols import Array


@runtime_checkable
class VolInterpolator(Protocol):
    """Valatility interpolation method.

    Protocol is used since an interpolator can be both a spline or a valuation model.

    # ========== Example 1 (Closure) ========== #

    from scipy.interpolate import RegularGridInterpolator

    def make_spline_interpolator(t_nodes, k_nodes, vol, method='cubic', **kwargs):
        interp = RegularGridInterpolator(points=(t_nodes, k_nodes), values=vol, *kwargs)
        def _vol_interp(t: Array, k: Array) -> Array:
            return interp(np.stack([t, k]))
    return _vol_interp

    # ========== Example 2 (Class) ========== #

    class GausianMixtureIntepolator:
        means: Array
        sigmas: Array
        weights: Array
        def __call__(self, t: Array, k: Array) -> Array:
            ...
    """

    def __call__(self, t: Array, k: Array) -> Array: ...


class VolSurface:
    def __init__(self, interpolator: VolInterpolator):
        self._interpolator = interpolator

    def vol(self, t, k) -> Array:
        return self._interpolator(t, k)


@runtime_checkable
class VolSurfaceEncoder(Protocol):
    """Used to convert a vol surfaces to a reduced set of risk factors.

    For instance, VG, Melz, PCA factor, functional PCA, Heston parameters).
    """

    def encode(self, ivs: VolSurface, kwargs: None) -> Array: ...
    def decode(self, rf: Array, kwargs: None) -> VolSurface: ...
