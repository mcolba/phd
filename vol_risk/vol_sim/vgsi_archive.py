"""Load persisted VGSI training and testing histories into canonical results."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, cast
from zipfile import BadZipFile

import numpy as np

from vol_risk.models.vg_base import VGParams
from vol_risk.models.vg_term import AdditiveVGScaling
from vol_risk.vol_sim.vgsi_engine import (
    FactorConfig,
    PathResult,
    VGSIEngineConfig,
    decode_state,
    var_params_from_settings,
)
from vol_risk.vol_sim.vgsi_fft import vgsi_fft_from_settings
from vol_risk.vol_sim.vgsi_market import MarketDataResult
from vol_risk.vol_sim.vgsi_shocks import ResidualDependenceConfig
from vol_risk.vol_sim.vgsi_surfaces import MarketSurfaceResult
from vol_risk.vol_surface.moneyness import MoneynessGrid

if TYPE_CHECKING:
    from os import PathLike
    from typing import Any, TypeAlias

    from numpy.lib.npyio import NpzFile
    from numpy.typing import NDArray

    FloatArray: TypeAlias = NDArray[np.float64]

VGSISplit = Literal["training", "testing"]

log = logging.getLogger(__name__)

_ARCHIVE_KEYS = frozenset(
    {
        "states",
        "index_spot",
        "name_spot",
        "index_iv",
        "name_iv",
        "gaussian_iid",
        "vg_clock_uniform",
        "times",
        "taus",
        "moneyness",
        "metadata",
    }
)


@dataclass(frozen=True, slots=True)
class _StoredPath:
    """Validated arrays and metadata for one persisted simulation path."""

    archive: Path
    config: VGSIEngineConfig
    config_signature: str
    path_id: int
    path_seed: int
    burn_in: int
    chunk_size: int
    split: str | None
    start_step: int | None
    metadata_steps: int | None
    states: FloatArray
    index_spot: FloatArray
    name_spot: FloatArray
    index_iv: FloatArray
    name_iv: FloatArray
    gaussian_iid: FloatArray
    vg_clock_uniform: FloatArray
    shared_nig_uniform: FloatArray | None
    times: FloatArray
    taus: FloatArray
    moneyness: FloatArray

    @property
    def n_steps(self) -> int:
        """Return the number of stored transitions."""
        return self.states.shape[0] - 1


def _mapping(value: object, *, label: str) -> dict[str, object]:
    """Return a mutable string-keyed mapping or reject malformed metadata."""
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        msg = f"{label} must be a mapping with string keys."
        raise ValueError(msg)
    return dict(value)


def _sequence(value: object, *, label: str) -> list[object] | tuple[object, ...]:
    """Return a JSON sequence or reject malformed metadata."""
    if not isinstance(value, list | tuple):
        msg = f"{label} must be a sequence."
        raise TypeError(msg)
    return value


def _restore_factor(settings: object, *, label: str) -> FactorConfig:
    """Restore one factor configuration from JSON-compatible settings."""
    try:
        factor = cast("dict[str, Any]", _mapping(settings, label=label))
        reference = cast("dict[str, Any]", _mapping(factor.get("reference"), label=f"{label}.reference"))
        dynamics = cast("dict[str, Any]", _mapping(factor.get("dynamics"), label=f"{label}.dynamics"))
        factor["reference"] = VGParams(**reference)
        factor["dynamics"] = var_params_from_settings(dynamics)
        return FactorConfig(**factor)
    except (TypeError, ValueError) as error:
        msg = f"Invalid {label}: {error}"
        raise ValueError(msg) from error


def _restore_config(settings: object) -> VGSIEngineConfig:
    """Restore nested engine dataclasses from archive metadata."""
    model = cast("dict[str, Any]", _mapping(settings, label="metadata.config"))
    try:
        model["index"] = _restore_factor(model.get("index"), label="metadata.config.index")
        residuals = _sequence(model.get("residuals"), label="metadata.config.residuals")
        model["residuals"] = tuple(
            _restore_factor(factor, label=f"metadata.config.residuals[{position}]")
            for position, factor in enumerate(residuals)
        )
        dependence = cast(
            "dict[str, Any]",
            _mapping(model.get("residual_dependence"), label="metadata.config.residual_dependence"),
        )
        model["residual_dependence"] = ResidualDependenceConfig(**dependence)
        beta = _sequence(model.get("beta"), label="metadata.config.beta")
        model["beta"] = tuple(beta)
        scaling = cast(
            "dict[str, Any]",
            _mapping(model.get("scaling"), label="metadata.config.scaling"),
        )
        model["scaling"] = AdditiveVGScaling(**scaling)

        fft = _mapping(model.get("fft"), label="metadata.config.fft")
        if "log_strike_step" in fft:
            legacy_step = fft.pop("log_strike_step")
            log.warning(
                "Archived FFT log_strike_step=%s is obsolete; grid spacing is derived from current pricing inputs.",
                legacy_step,
            )
        model["fft"] = vgsi_fft_from_settings(fft)

        grid = cast("dict[str, Any]", _mapping(model.get("grid"), label="metadata.config.grid"))
        sigma = grid.get("sigma")
        model["grid"] = MoneynessGrid(
            moneyness=tuple(grid["moneyness"]),
            taus=tuple(grid["taus"]),
            moneyness_type=grid["moneyness_type"],
            sigma=tuple(sigma) if isinstance(sigma, list) else sigma,
        )
        return VGSIEngineConfig(**model)
    except KeyError as error:
        msg = f"metadata.config is missing {error.args[0]!r}."
        raise ValueError(msg) from error
    except (TypeError, ValueError) as error:
        if str(error).startswith("Invalid metadata.config"):
            raise
        msg = f"Invalid metadata.config: {error}"
        raise ValueError(msg) from error


def _configuration_signature(settings: object) -> str:
    """Return a stable signature, excluding only the aggregate path count."""
    model = _mapping(settings, label="metadata.config")
    comparable = {key: value for key, value in model.items() if key != "n_paths"}
    return json.dumps(comparable, allow_nan=False, separators=(",", ":"), sort_keys=True)


def _metadata_integer(
    metadata: Mapping[str, object],
    key: str,
    *,
    archive: Path,
    minimum: int = 0,
    required: bool = True,
) -> int | None:
    """Read a non-boolean integer metadata field."""
    if key not in metadata:
        if not required:
            return None
        msg = f"VGSI archive {archive} metadata is missing {key!r}."
        raise ValueError(msg)
    value = metadata[key]
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        msg = f"VGSI archive {archive} metadata.{key} must be an integer >= {minimum}."
        raise ValueError(msg)
    return value


def _read_metadata(data: NpzFile, archive: Path) -> dict[str, object]:
    """Decode one scalar JSON metadata value."""
    missing = sorted(_ARCHIVE_KEYS.difference(data.files))
    if missing:
        msg = f"VGSI archive {archive} is missing keys: {', '.join(missing)}."
        raise ValueError(msg)
    raw = np.asarray(data["metadata"])
    if raw.shape != () or not isinstance(raw.item(), str):
        msg = f"VGSI archive {archive} metadata must be a scalar JSON string."
        raise ValueError(msg)
    try:
        decoded = json.loads(raw.item())
    except json.JSONDecodeError as error:
        msg = f"VGSI archive {archive} metadata is not valid JSON."
        raise ValueError(msg) from error
    return _mapping(decoded, label=f"VGSI archive {archive} metadata")


def _array(data: NpzFile, key: str, archive: Path) -> FloatArray:
    """Copy one numeric archive array as float64."""
    try:
        return np.asarray(data[key], dtype=float).copy()
    except (TypeError, ValueError) as error:
        msg = f"VGSI archive {archive} key {key!r} must be numeric."
        raise ValueError(msg) from error


def _validate_shape(array: FloatArray, expected: tuple[int, ...], *, key: str, archive: Path) -> None:
    """Require one exact archive-array shape."""
    if array.shape != expected:
        msg = f"VGSI archive {archive} key {key!r} must have shape {expected}, got {array.shape}."
        raise ValueError(msg)


def _validate_archive_shapes(stored: _StoredPath) -> None:
    """Validate all stored shapes and transition counts."""
    archive, config = stored.archive, stored.config
    if stored.states.ndim != 2:
        msg = f"VGSI archive {archive} key 'states' must be a two-dimensional array, got {stored.states.shape}."
        raise ValueError(msg)
    n_dates = stored.states.shape[0]
    n_taus, n_moneyness = config.grid.shape
    _validate_shape(stored.states, (n_dates, config.n_state), key="states", archive=archive)
    _validate_shape(stored.index_spot, (n_dates,), key="index_spot", archive=archive)
    _validate_shape(stored.name_spot, (config.n_names, n_dates), key="name_spot", archive=archive)
    _validate_shape(stored.index_iv, (n_dates, n_taus, n_moneyness), key="index_iv", archive=archive)
    _validate_shape(
        stored.name_iv,
        (n_dates, config.n_names, n_taus, n_moneyness),
        key="name_iv",
        archive=archive,
    )
    n_steps = n_dates - 1
    _validate_shape(
        stored.gaussian_iid,
        (n_steps, 5 * (1 + config.n_names)),
        key="gaussian_iid",
        archive=archive,
    )
    _validate_shape(
        stored.vg_clock_uniform,
        (n_steps, 1 + config.n_names),
        key="vg_clock_uniform",
        archive=archive,
    )
    if stored.shared_nig_uniform is not None:
        _validate_shape(
            stored.shared_nig_uniform,
            (n_steps,),
            key="shared_nig_uniform",
            archive=archive,
        )
    _validate_shape(stored.times, (n_dates,), key="times", archive=archive)
    _validate_shape(stored.taus, (n_taus,), key="taus", archive=archive)
    _validate_shape(stored.moneyness, (n_moneyness,), key="moneyness", archive=archive)

    if n_dates < 2:
        msg = f"VGSI archive {archive} must contain at least two dates."
        raise ValueError(msg)
    if config.n_steps != stored.n_steps:
        msg = (
            f"VGSI archive {archive} stores {stored.n_steps} transitions but "
            f"metadata.config.n_steps is {config.n_steps}."
        )
        raise ValueError(msg)
    if stored.metadata_steps is not None and stored.metadata_steps != stored.n_steps:
        msg = f"VGSI archive {archive} metadata.n_steps does not match its {stored.n_steps} transitions."
        raise ValueError(msg)


def _validate_path_values(stored: _StoredPath) -> None:
    """Validate states, spots and implied volatilities."""
    archive, config = stored.archive, stored.config
    if not np.all(np.isfinite(stored.states)):
        msg = f"VGSI archive {archive} states must be finite."
        raise ValueError(msg)
    try:
        decode_state(stored.states, config.n_names, vol_floor=config.vol_floor)
    except ValueError as error:
        msg = f"VGSI archive {archive} contains invalid states: {error}"
        raise ValueError(msg) from error
    if (
        not np.all(np.isfinite(stored.index_spot))
        or np.any(stored.index_spot <= 0.0)
        or not np.all(np.isfinite(stored.name_spot))
        or np.any(stored.name_spot <= 0.0)
    ):
        msg = f"VGSI archive {archive} spot histories must be finite and positive."
        raise ValueError(msg)
    if (
        np.any(np.isinf(stored.index_iv))
        or np.any(np.isinf(stored.name_iv))
        or np.any(stored.index_iv < 0.0)
        or np.any(stored.name_iv < 0.0)
    ):
        msg = f"VGSI archive {archive} IV histories may contain NaN but not infinity or negative values."
        raise ValueError(msg)
    if not np.all(np.isfinite(stored.gaussian_iid)):
        msg = f"VGSI archive {archive} Gaussian IID innovations must be finite."
        raise ValueError(msg)
    uniforms = [stored.vg_clock_uniform]
    if stored.shared_nig_uniform is not None:
        uniforms.append(stored.shared_nig_uniform)
    if any(not np.all(np.isfinite(values)) or np.any((values < 0.0) | (values > 1.0)) for values in uniforms):
        msg = f"VGSI archive {archive} PIT uniforms must be finite and lie in [0, 1]."
        raise ValueError(msg)


def _validate_clock(stored: _StoredPath) -> None:
    """Validate the global, uniform simulation clock."""
    archive, config = stored.archive, stored.config
    if not np.all(np.isfinite(stored.times)) or stored.times[0] < 0.0:
        msg = f"VGSI archive {archive} times must be finite and non-negative."
        raise ValueError(msg)
    expected_times = stored.times[0] + np.arange(stored.times.size, dtype=float) * config.dt
    tolerance = max(1.0e-14, config.dt * 1.0e-12)
    if not np.allclose(stored.times, expected_times, rtol=0.0, atol=tolerance):
        msg = f"VGSI archive {archive} times must advance uniformly by config.dt={config.dt}."
        raise ValueError(msg)
    if stored.start_step is not None and not np.isclose(
        stored.times[0], stored.start_step * config.dt, rtol=0.0, atol=tolerance
    ):
        msg = f"VGSI archive {archive} metadata.start_step does not match times[0]."
        raise ValueError(msg)
    if stored.split is not None and stored.start_step is None:
        msg = f"VGSI archive {archive} with split metadata must define metadata.start_step."
        raise ValueError(msg)
    if stored.split == "training" and stored.start_step != 0:
        msg = f"VGSI archive {archive} training data must start at step zero."
        raise ValueError(msg)
    if stored.split == "testing" and stored.start_step == 0:
        msg = f"VGSI archive {archive} testing data must start after step zero."
        raise ValueError(msg)


def _validate_grids(stored: _StoredPath) -> None:
    """Validate persisted surface coordinates against the configuration."""
    archive, config = stored.archive, stored.config
    if not np.array_equal(stored.taus, np.asarray(config.grid.taus, dtype=float)):
        msg = f"VGSI archive {archive} taus do not match metadata.config.grid."
        raise ValueError(msg)
    if not np.array_equal(stored.moneyness, np.asarray(config.grid.moneyness, dtype=float)):
        msg = f"VGSI archive {archive} moneyness does not match metadata.config.grid."
        raise ValueError(msg)


def _validate_values(stored: _StoredPath) -> None:
    """Validate path values, clock, grids and optional split metadata."""
    _validate_archive_shapes(stored)
    _validate_path_values(stored)
    _validate_clock(stored)
    _validate_grids(stored)


def _read_archive(archive: Path) -> _StoredPath:
    """Read and validate one path archive without retaining an open file."""
    if not archive.is_file():
        msg = f"VGSI archive not found: {archive}."
        raise FileNotFoundError(msg)
    try:
        data_context = np.load(archive, allow_pickle=False)
    except (BadZipFile, OSError, ValueError) as error:
        msg = f"Could not read VGSI archive {archive}: {error}"
        raise ValueError(msg) from error
    with data_context as data:
        metadata = _read_metadata(data, archive)
        config_settings = metadata.get("config")
        config = _restore_config(config_settings)
        shared_nig = config.residual_dependence.distribution == "shared_nig"
        has_shared_nig = "shared_nig_uniform" in data.files
        if shared_nig and not has_shared_nig:
            msg = f"VGSI archive {archive} is missing key 'shared_nig_uniform'."
            raise ValueError(msg)
        if not shared_nig and has_shared_nig:
            msg = f"VGSI archive {archive} may only store 'shared_nig_uniform' in shared_nig mode."
            raise ValueError(msg)
        path_id = _metadata_integer(metadata, "path_id", archive=archive)
        path_seed = _metadata_integer(metadata, "path_seed", archive=archive)
        burn_in = _metadata_integer(metadata, "burn_in_steps", archive=archive)
        chunk_size = _metadata_integer(metadata, "chunk_size", archive=archive, minimum=1)
        start_step = _metadata_integer(metadata, "start_step", archive=archive, required=False)
        metadata_steps = _metadata_integer(metadata, "n_steps", archive=archive, minimum=1, required=False)
        split = metadata.get("split")
        if split is not None and (not isinstance(split, str) or split not in ("training", "testing")):
            msg = f"VGSI archive {archive} metadata.split must be 'training' or 'testing'."
            raise ValueError(msg)
        stored = _StoredPath(
            archive=archive,
            config=config,
            config_signature=_configuration_signature(config_settings),
            path_id=cast("int", path_id),
            path_seed=cast("int", path_seed),
            burn_in=cast("int", burn_in),
            chunk_size=cast("int", chunk_size),
            split=split,
            start_step=start_step,
            metadata_steps=metadata_steps,
            states=_array(data, "states", archive),
            index_spot=_array(data, "index_spot", archive),
            name_spot=_array(data, "name_spot", archive),
            index_iv=_array(data, "index_iv", archive),
            name_iv=_array(data, "name_iv", archive),
            gaussian_iid=_array(data, "gaussian_iid", archive),
            vg_clock_uniform=_array(data, "vg_clock_uniform", archive),
            shared_nig_uniform=_array(data, "shared_nig_uniform", archive) if shared_nig else None,
            times=_array(data, "times", archive),
            taus=_array(data, "taus", archive),
            moneyness=_array(data, "moneyness", archive),
        )
    _validate_values(stored)
    filename_id = archive.stem.removeprefix("path_")
    if not filename_id.isdigit() or int(filename_id) != stored.path_id:
        msg = f"VGSI archive {archive} filename and metadata.path_id must agree."
        raise ValueError(msg)
    return stored


def _result(stored_paths: list[_StoredPath], config: VGSIEngineConfig) -> MarketDataResult:
    """Stack validated path records into the canonical market result."""
    reference = stored_paths[0]
    paths = PathResult(
        index_spot=np.stack([stored.index_spot for stored in stored_paths]),
        name_spot=np.stack([stored.name_spot for stored in stored_paths]),
        states=np.stack([stored.states for stored in stored_paths]),
        gaussian_iid=np.stack([stored.gaussian_iid for stored in stored_paths]),
        vg_clock_uniform=np.stack([stored.vg_clock_uniform for stored in stored_paths]),
        shared_nig_uniform=(
            None
            if reference.shared_nig_uniform is None
            else np.stack([cast("FloatArray", stored.shared_nig_uniform) for stored in stored_paths])
        ),
    )
    surfaces = MarketSurfaceResult(
        index_iv=np.stack([stored.index_iv for stored in stored_paths]),
        name_iv=np.stack([stored.name_iv for stored in stored_paths]),
        moneyness=reference.moneyness.copy(),
        taus=reference.taus.copy(),
        moneyness_type=config.grid.moneyness_type,
    )
    return MarketDataResult(
        config=config,
        paths=paths,
        surfaces=surfaces,
        burn_in=reference.burn_in,
        start_time=float(reference.times[0]),
    )


def load_vgsi_market_archive(archive: str | PathLike[str]) -> MarketDataResult:
    """Load one path archive and normalize its configuration to one path."""
    stored = _read_archive(Path(archive))
    config = replace(stored.config, n_paths=1, n_steps=stored.n_steps, seed=stored.path_seed)
    return _result([stored], config)


def _validate_collection(stored_paths: list[_StoredPath], *, split: VGSISplit) -> None:
    """Require a complete, mutually consistent collection of split paths."""
    reference = stored_paths[0]
    expected_ids = list(range(reference.config.n_paths))
    actual_ids = [stored.path_id for stored in stored_paths]
    if actual_ids != expected_ids:
        msg = f"VGSI {split} archives must contain path IDs {expected_ids}; found {actual_ids}."
        raise ValueError(msg)
    path_seeds = [stored.path_seed for stored in stored_paths]
    if len(set(path_seeds)) != len(path_seeds):
        msg = f"VGSI {split} archives must use distinct path seeds."
        raise ValueError(msg)
    for stored in stored_paths:
        if stored.split != split:
            msg = f"VGSI archive {stored.archive} metadata.split must be {split!r}."
            raise ValueError(msg)
        if stored.start_step is None or stored.metadata_steps is None:
            msg = f"VGSI archive {stored.archive} must define metadata.start_step and metadata.n_steps."
            raise ValueError(msg)
        if stored.config_signature != reference.config_signature or stored.config.n_paths != reference.config.n_paths:
            msg = f"VGSI archive {stored.archive} has a configuration inconsistent with {reference.archive}."
            raise ValueError(msg)
        if stored.burn_in != reference.burn_in or stored.chunk_size != reference.chunk_size:
            msg = f"VGSI archive {stored.archive} has run metadata inconsistent with {reference.archive}."
            raise ValueError(msg)
        for key, actual, expected in (
            ("times", stored.times, reference.times),
            ("taus", stored.taus, reference.taus),
            ("moneyness", stored.moneyness, reference.moneyness),
        ):
            if not np.array_equal(actual, expected):
                msg = f"VGSI archive {stored.archive} key {key!r} is inconsistent with {reference.archive}."
                raise ValueError(msg)


def load_vgsi_market_data(root: str | PathLike[str], *, split: VGSISplit) -> MarketDataResult:
    """Load every path from ``root/<split>`` into one canonical market result."""
    if not isinstance(split, str) or split not in ("training", "testing"):
        msg = "split must be 'training' or 'testing'."
        raise ValueError(msg)
    directory = Path(root) / split
    if not directory.is_dir():
        msg = f"VGSI {split} dataset directory not found: {directory}."
        raise FileNotFoundError(msg)
    archives = sorted(directory.glob("path_*.npz"))
    if not archives:
        msg = f"No VGSI path archives found in {directory}."
        raise FileNotFoundError(msg)
    stored_paths = sorted((_read_archive(archive) for archive in archives), key=lambda stored: stored.path_id)
    _validate_collection(stored_paths, split=split)
    reference = stored_paths[0]
    config = replace(reference.config, n_paths=len(stored_paths), n_steps=reference.n_steps)
    return _result(stored_paths, config)


__all__ = ["VGSISplit", "load_vgsi_market_archive", "load_vgsi_market_data"]
