"""Archive P spot/state histories and Q-priced IVs using the adjacent ``config.yaml``.

Run with ``.venv/Scripts/python.exe -m scripts.make_vgsi_data.run_vgsi_sim``.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import shutil
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import TYPE_CHECKING

import jax
import numpy as np
import yaml  # type: ignore[import-untyped]
from tqdm import tqdm  # type: ignore[import-untyped]

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from vol_risk.calibration.logging_utils import configure_calibration_logging
from vol_risk.models.vg_base import VGParams
from vol_risk.models.vg_term import AdditiveVGScaling
from vol_risk.vol_sim.vgsi_engine import FactorConfig, VGSIEngineConfig, var_params_from_settings
from vol_risk.vol_sim.vgsi_fft import vgsi_fft_from_settings
from vol_risk.vol_sim.vgsi_shocks import ResidualDependenceConfig
from vol_risk.vol_surface.moneyness import MoneynessGrid

if TYPE_CHECKING:
    from vol_risk.vol_sim.vgsi_engine import PathResult
    from vol_risk.vol_sim.vgsi_surfaces import MarketSurfaceResult

CONFIG_PATH = Path(__file__).resolve().with_name("config.yaml")

log = logging.getLogger(__name__)
_REPOSITORY = Path(__file__).resolve().parents[2]
_SPLITS = ("training", "testing")


def _fft_inline_overrides(settings: dict) -> dict:
    """Return the supported overrides beside an FFT profile reference."""
    overrides = {key: value for key, value in settings.items() if key != "config"}
    if set(overrides).difference({"quad_epsabs"}):
        msg = "model.fft.config cannot be combined with inline FFT settings other than quad_epsabs."
        raise ValueError(msg)
    return overrides


def _resolve_fft_settings(settings: object, *, config_path: Path) -> dict:
    """Load referenced FFT settings relative to the containing configuration."""
    if not isinstance(settings, dict):
        msg = "model.fft must be an FFT configuration mapping."
        raise TypeError(msg)
    if "config" not in settings:
        return settings
    overrides = _fft_inline_overrides(settings)

    profile = settings["config"]
    if not isinstance(profile, str) or not profile.strip():
        msg = "model.fft.config must be a non-empty path string."
        raise ValueError(msg)
    profile_path = Path(profile)
    if not profile_path.is_absolute():
        profile_path = config_path.parent / profile_path
    profile_path = profile_path.resolve()
    try:
        with profile_path.open("r", encoding="utf-8") as stream:
            resolved = yaml.safe_load(stream)
    except FileNotFoundError as error:
        msg = f"FFT configuration file not found: {profile_path}."
        raise FileNotFoundError(msg) from error
    except yaml.YAMLError as error:
        msg = f"FFT configuration {profile_path} is not valid YAML: {error}"
        raise ValueError(msg) from error
    if not isinstance(resolved, dict):
        msg = f"FFT configuration {profile_path} must define a mapping."
        raise TypeError(msg)
    if "config" in resolved:
        msg = f"FFT configuration {profile_path} must define FFT parameters directly, not another config reference."
        raise ValueError(msg)
    resolved.update(overrides)
    return resolved


def _read_config(config_path: Path) -> dict:
    """Read run and model settings from the simulation configuration."""
    with config_path.open("r", encoding="utf-8") as stream:
        settings = yaml.safe_load(stream)
    if not isinstance(settings, dict) or any(not isinstance(settings.get(key), dict) for key in ("run", "model")):
        msg = f"Configuration {config_path} must define run and model mappings."
        raise ValueError(msg)
    for key in (
        "run_id",
        "output",
        "training_steps",
        "testing_steps",
        "burn_in",
        "chunk_size",
        "overwrite",
        "file_log_level",
        "stream_log_level",
    ):
        if key not in settings["run"]:
            msg = f"Configuration {config_path} must define run.{key}."
            raise ValueError(msg)
    run_id = settings["run"]["run_id"]
    if not isinstance(run_id, str) or not run_id.strip():
        msg = f"Configuration {config_path}: run.run_id must be a non-empty directory name."
        raise ValueError(msg)
    if run_id != run_id.strip() or Path(run_id).name != run_id or run_id in {".", ".."}:
        msg = f"Configuration {config_path}: run.run_id must be a single directory name."
        raise ValueError(msg)
    if not isinstance(settings["run"]["output"], str) or not settings["run"]["output"].strip():
        msg = f"Configuration {config_path}: run.output must be a non-empty path string."
        raise ValueError(msg)
    file_log_path = settings["run"].get("file_log_path")
    if file_log_path is not None and not isinstance(file_log_path, str):
        msg = f"Configuration {config_path}: run.file_log_path must be a non-empty path string."
        raise TypeError(msg)
    if isinstance(file_log_path, str) and not file_log_path.strip():
        msg = f"Configuration {config_path}: run.file_log_path must be a non-empty path string."
        raise ValueError(msg)
    if "fft" in settings["model"]:
        settings["model"]["fft"] = _resolve_fft_settings(settings["model"]["fft"], config_path=config_path)
    return settings


def _resolve_log_file(file_log_path: str | None) -> str | Path:
    """Return the default filename or an absolute configured log path."""
    if file_log_path is None:
        return f"{Path(__file__).stem}.log"
    log_file_path = Path(file_log_path).expanduser()
    if not log_file_path.is_absolute():
        log_file_path = _REPOSITORY / log_file_path
    return log_file_path.resolve()


def _snapshot_config(config_path: Path, output: Path) -> Path:
    """Copy the source YAML configuration into a run directory."""
    destination = output / config_path.name
    shutil.copy2(config_path, destination)
    log.info("Copied run configuration to %s", destination)
    return destination


def _read_snapshot_config(config_path: Path) -> dict:
    """Read a configuration snapshot without resolving external references."""
    with config_path.open("r", encoding="utf-8") as stream:
        settings = yaml.safe_load(stream)
    if not isinstance(settings, dict) or any(not isinstance(settings.get(key), dict) for key in ("run", "model")):
        msg = f"Configuration snapshot {config_path} must define run and model mappings."
        raise ValueError(msg)
    return settings


def _resume_path_ids(
    config_path: Path,
    output: Path,
    *,
    n_paths: int,
    overwrite: bool,
) -> list[int]:
    """Validate an existing run and return paths that still need generation."""
    if overwrite or not output.exists():
        return list(range(n_paths))

    split_ids = {}
    for split in _SPLITS:
        directory = output / split
        split_ids[split] = (
            {
                int(path.stem[5:])
                for path in directory.glob("path_*.npz")
                if path.is_file() and path.stem[5:].isdigit()
            }
            if directory.is_dir()
            else set()
        )
    existing_ids = split_ids["training"] | split_ids["testing"]
    if not existing_ids:
        return list(range(n_paths))
    if split_ids["training"] != split_ids["testing"]:
        msg = f"Cannot resume {output}: training and testing path archives are not paired."
        raise ValueError(msg)

    stored_config_path = output / config_path.name
    if not stored_config_path.is_file():
        msg = f"Cannot resume {output}: stored configuration is missing: {stored_config_path}."
        raise FileNotFoundError(msg)
    current = _read_snapshot_config(config_path)
    stored = _read_snapshot_config(stored_config_path)
    current_comparable = copy.deepcopy(current)
    stored_comparable = copy.deepcopy(stored)
    current_comparable["model"].pop("n_paths", None)
    stored_comparable["model"].pop("n_paths", None)
    current_comparable["run"].pop("overwrite", None)
    stored_comparable["run"].pop("overwrite", None)
    if current_comparable != stored_comparable:
        msg = (
            f"Cannot resume {output}: current and stored configurations differ in settings other than "
            "model.n_paths or run.overwrite. "
            "Use the stored settings or set run.overwrite: true."
        )
        raise ValueError(msg)

    stored_n_paths = stored["model"].get("n_paths")
    if isinstance(stored_n_paths, bool) or not isinstance(stored_n_paths, int):
        msg = f"Cannot resume {output}: stored model.n_paths must be an integer."
        raise TypeError(msg)
    if n_paths < stored_n_paths:
        msg = (
            f"Cannot resume {output} with model.n_paths={n_paths}; "
            f"the stored configuration requested {stored_n_paths} paths."
        )
        raise ValueError(msg)
    if any(path_id >= n_paths for path_id in existing_ids):
        msg = f"Cannot resume {output}: existing path IDs exceed model.n_paths={n_paths}."
        raise ValueError(msg)
    return [path_id for path_id in range(n_paths) if path_id not in existing_ids]


def _factor_config(settings: dict, *, label: str) -> FactorConfig:
    """Build one VG factor and its VAR(1) dynamics from explicit YAML settings."""
    if not isinstance(settings, dict):
        msg = f"{label} must be a factor configuration mapping."
        raise TypeError(msg)
    factor = settings.copy()
    try:
        factor["reference"] = VGParams(**factor["reference"])
        factor["dynamics"] = var_params_from_settings(factor["dynamics"])
        return FactorConfig(**factor)
    except (KeyError, TypeError, ValueError) as error:
        msg = f"Invalid {label} configuration: {error}"
        raise ValueError(msg) from error


def _path_seeds(seed: int | list[int], n_paths: int) -> tuple[int, ...]:
    """Resolve a starting seed or an explicit seed vector into path seeds."""
    values = seed if isinstance(seed, list) else [seed]
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in values):
        msg = "model.seed must be a non-negative integer or a list of non-negative integers."
        raise ValueError(msg)
    if isinstance(seed, list):
        if len(seed) != n_paths:
            msg = "model.seed must contain exactly n_paths seeds."
            raise ValueError(msg)
        if len(set(seed)) != len(seed):
            msg = "model.seed must contain distinct seeds for independent simulations."
            raise ValueError(msg)
        return tuple(seed)
    return tuple(seed + path_id for path_id in range(n_paths))


def _engine_config(settings: dict) -> VGSIEngineConfig:
    """Build the engine configuration entirely from the model settings."""
    model = settings.copy()
    try:
        model["index"] = _factor_config(model["index"], label="model.index")
        model["residuals"] = tuple(
            _factor_config(factor, label=f"model.residuals[{index}]") for index, factor in enumerate(model["residuals"])
        )
        model["residual_dependence"] = ResidualDependenceConfig(**model["residual_dependence"])
        model["beta"] = tuple(model["beta"])
        model["scaling"] = AdditiveVGScaling(**model["scaling"])
        grid = model["grid"]
        model["grid"] = MoneynessGrid(
            moneyness=tuple(float(value) for value in np.linspace(**grid["moneyness"])),
            taus=tuple(month / 12.0 for month in grid["maturities_months"]),
            moneyness_type=grid["moneyness_type"],
        )
        model["fft"] = vgsi_fft_from_settings(model["fft"])
        model["seed"] = _path_seeds(model["seed"], model["n_paths"])[0]
        return VGSIEngineConfig(**model)
    except (KeyError, TypeError) as error:
        msg = f"Invalid model configuration: {error}"
        raise ValueError(msg) from error


def build_config(
    *,
    n_paths: int | None = None,
    n_steps: int | None = None,
    seed: int | None = None,
    config_path: Path = CONFIG_PATH,
) -> VGSIEngineConfig:
    """Read model defaults from YAML, optionally overriding dimensions and seed."""
    settings = _read_config(config_path)
    model = settings["model"]
    if n_steps is None:
        training_steps = _positive_step_count("run.training_steps", settings["run"]["training_steps"])
        testing_steps = _positive_step_count("run.testing_steps", settings["run"]["testing_steps"])
        resolved_steps = training_steps + testing_steps
    else:
        resolved_steps = n_steps
    model.update(
        {
            key: value
            for key, value in (("n_paths", n_paths), ("n_steps", resolved_steps), ("seed", seed))
            if value is not None
        }
    )
    return _engine_config(model)


def _json_default(value: object) -> object:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    msg = f"Unsupported metadata value: {type(value).__name__}."
    raise TypeError(msg)


def _positive_step_count(name: str, value: object) -> int:
    """Validate and normalize a positive split transition count."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        msg = f"{name} must be an integer >= 1."
        raise ValueError(msg)
    return int(value)


def _run_options(
    training_steps: int | None,
    testing_steps: int | None,
    burn_in: int | None,
    chunk_size: int | None,
    overwrite: bool | None,
) -> tuple[int, int, int, int, bool]:
    """Resolve generation defaults from YAML and validate explicit overrides."""
    if training_steps is None or testing_steps is None or burn_in is None or chunk_size is None or overwrite is None:
        defaults = _read_config(CONFIG_PATH)["run"]
        training_steps = defaults["training_steps"] if training_steps is None else training_steps
        testing_steps = defaults["testing_steps"] if testing_steps is None else testing_steps
        burn_in = defaults["burn_in"] if burn_in is None else burn_in
        chunk_size = defaults["chunk_size"] if chunk_size is None else chunk_size
        overwrite = defaults["overwrite"] if overwrite is None else overwrite
    training_steps = _positive_step_count("training_steps", training_steps)
    testing_steps = _positive_step_count("testing_steps", testing_steps)
    for name, value, minimum in (
        ("burn_in", burn_in, 0),
        ("chunk_size", chunk_size, 1),
    ):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
            msg = f"{name} must be an integer >= {minimum}."
            raise ValueError(msg)
    if not isinstance(overwrite, bool):
        msg = "overwrite must be a boolean; set run.overwrite to true or false in config.yaml."
        raise TypeError(msg)
    return training_steps, testing_steps, burn_in, chunk_size, overwrite


def _prepare_output(
    output: Path,
    path_ids: list[int],
    *,
    overwrite: bool,
) -> tuple[dict[str, set[Path]], dict[str, list[Path]]]:
    """Create split directories and resolve existing and requested archives."""
    if output.exists() and not output.is_dir():
        msg = f"Dataset output must be a directory: {output}."
        raise NotADirectoryError(msg)
    output.mkdir(parents=True, exist_ok=True)
    split_directories = {split: output / split for split in _SPLITS}
    for directory in split_directories.values():
        if directory.exists() and not directory.is_dir():
            msg = f"Dataset split output must be a directory: {directory}."
            raise NotADirectoryError(msg)
        directory.mkdir(parents=True, exist_ok=True)
    existing = {
        split: {path for path in directory.glob("path_*.npz") if path.is_file() and path.stem[5:].isdigit()}
        for split, directory in split_directories.items()
    }
    destinations = {
        split: [directory / f"path_{path_id:03d}.npz" for path_id in path_ids]
        for split, directory in split_directories.items()
    }
    selected_destinations = {path for paths in destinations.values() for path in paths}
    existing_destinations = {path for paths in existing.values() for path in paths}
    if existing_destinations.intersection(selected_destinations) and not overwrite:
        msg = (
            f"Path archives already exist in {output}. Change run.run_id or run.output, "
            "or set run.overwrite: true in config.yaml."
        )
        raise FileExistsError(msg)
    return existing, destinations


def _write_path_archives(
    *,
    config: VGSIEngineConfig,
    paths: PathResult,
    surfaces: MarketSurfaceResult,
    destinations: dict[str, Path],
    path_id: int,
    path_seed: int,
    training_steps: int,
    testing_steps: int,
    burn_in: int,
    chunk_size: int,
) -> None:
    """Write both contiguous splits for one simulated path through temporary files."""
    splits = {
        "training": (0, training_steps, slice(0, training_steps + 1), slice(0, training_steps)),
        "testing": (
            training_steps,
            testing_steps,
            slice(training_steps, training_steps + testing_steps + 1),
            slice(training_steps, training_steps + testing_steps),
        ),
    }
    temporary_paths = []
    try:
        for split, (start_step, split_steps, date_indices, innovation_indices) in splits.items():
            destination = destinations[split]
            temporary = destination.with_suffix(".npz.tmp")
            temporary_paths.append(temporary)
            metadata = {
                "config": asdict(replace(config, n_steps=split_steps)),
                "split": split,
                "start_step": start_step,
                "n_steps": split_steps,
                "burn_in_steps": int(burn_in),
                "chunk_size": int(chunk_size),
                "path_id": path_id,
                "path_seed": path_seed,
            }
            log.info("Saving path %d %s split to %s", path_id, split, destination)
            archive_values = {
                "states": paths.states[0, date_indices],
                "index_spot": paths.index_spot[0, date_indices],
                "name_spot": paths.name_spot[0, :, date_indices],
                "index_iv": surfaces.index_iv[date_indices],
                "name_iv": surfaces.name_iv[date_indices],
                "gaussian_iid": paths.gaussian_iid[0, innovation_indices],
                "vg_clock_uniform": paths.vg_clock_uniform[0, innovation_indices],
                "times": np.arange(start_step, start_step + split_steps + 1, dtype=float) * config.dt,
                "taus": np.asarray(config.grid.taus, dtype=float),
                "moneyness": np.asarray(config.grid.moneyness, dtype=float),
                "metadata": json.dumps(metadata, default=_json_default),
            }
            if config.residual_dependence.distribution == "shared_nig":
                if paths.shared_nig_uniform is None:
                    msg = "shared_nig paths must contain inverse-Gaussian PIT uniforms."
                    raise ValueError(msg)
                archive_values["shared_nig_uniform"] = paths.shared_nig_uniform[0, innovation_indices]
            elif paths.shared_nig_uniform is not None:
                msg = "Gaussian paths must not contain shared-NIG PIT uniforms."
                raise ValueError(msg)
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, **archive_values)
        for split, temporary in zip(_SPLITS, temporary_paths, strict=True):
            temporary.replace(destinations[split])
    finally:
        for temporary in temporary_paths:
            temporary.unlink(missing_ok=True)


def _remove_stale_archives(
    existing: dict[str, set[Path]],
    destinations: dict[str, list[Path]],
) -> None:
    """Remove numbered archives outside a completed full dataset generation."""
    for split in _SPLITS:
        for stale in existing[split].difference(destinations[split]):
            stale.unlink()


def generate_dataset(
    output: Path,
    *,
    config: VGSIEngineConfig | None = None,
    training_steps: int | None = None,
    testing_steps: int | None = None,
    burn_in: int | None = None,
    chunk_size: int | None = None,
    overwrite: bool | None = None,
    seeds: list[int] | None = None,
    path_ids: list[int] | None = None,
) -> Path:
    """Write training and testing NPZ archives for each simulated path.

    Burn-in advances the parameter state before retained date zero; retained spots
    start at ``config.spot``. Returns are obtained from adjacent stored spot ratios.
    Spots and VAR(1) states evolve under P; each date's IV surface is priced under Q.
    Each path is simulated independently using its allocated seed, then split into
    contiguous training and testing histories that share their boundary date.
    Each archive is saved after its surfaces finish and loads with ``allow_pickle=False``.

    Args:
        output: Parent of the ``training`` and ``testing`` archive directories.
        config: Model and grid parameters; defaults to :func:`build_config`.
        training_steps: Retained training transitions; defaults to YAML.
        testing_steps: Retained testing transitions; defaults to YAML.
        burn_in: Discarded warm-up transitions; defaults to ``run.burn_in`` in YAML.
        chunk_size: Maximum pricing chunk rows; defaults to ``run.chunk_size`` in YAML.
        overwrite: Replace existing path archives; defaults to ``run.overwrite`` in YAML.
        seeds: Explicit per-path seeds; otherwise use consecutive seeds from config.seed.
        path_ids: Zero-based paths to generate; omitted means all paths.

    Returns:
        Resolved directory containing the path archives.
    """
    # Keep configuration inspection independent of simulation.
    from vol_risk.vol_sim.vgsi_market import VGSIMarketDataSim  # noqa: PLC0415
    from vol_risk.vol_sim.vgsi_surfaces import price_surface_batch  # noqa: PLC0415

    training_steps, testing_steps, burn_in, chunk_size, overwrite = _run_options(
        training_steps,
        testing_steps,
        burn_in,
        chunk_size,
        overwrite,
    )
    total_steps = training_steps + testing_steps
    if config is None:
        model = _read_config(CONFIG_PATH)["model"]
        model["n_steps"] = total_steps
        config = _engine_config(model)
        if seeds is None:
            seeds = list(_path_seeds(model["seed"], config.n_paths))
    if config.n_steps != total_steps:
        msg = f"config.n_steps must equal training_steps + testing_steps ({total_steps}); received {config.n_steps}."
        raise ValueError(msg)
    seed_values = config.seed if seeds is None else seeds
    if seed_values is None:
        msg = "config.seed must be a non-negative integer when seeds are not supplied."
        raise ValueError(msg)
    allocated_seeds = _path_seeds(seed_values, config.n_paths)
    selected = list(range(config.n_paths)) if path_ids is None else path_ids
    if (
        not selected
        or len(set(selected)) != len(selected)
        or any(isinstance(i, bool) or not isinstance(i, int) or not 0 <= i < config.n_paths for i in selected)
    ):
        msg = "path_ids must contain distinct integers in [0, n_paths)."
        raise ValueError(msg)
    output = Path(output).resolve()
    existing, destinations = _prepare_output(output, selected, overwrite=overwrite)

    jax.config.update("jax_enable_x64", val=True)
    log.info("Simulating %d paths, %d retained transitions, %d burn-in steps", config.n_paths, config.n_steps, burn_in)
    log.info(
        "Pricing IV surfaces in chunks of %d state rows with quadrature epsabs %.3g",
        chunk_size,
        config.fft.quad_epsabs,
    )
    n_dates = config.n_steps + 1
    with tqdm(total=len(selected) * n_dates, desc="Pricing IV surfaces", unit="state", miniters=1) as progress:
        for path_index, path_id in enumerate(selected):
            path_config = replace(config, n_paths=1, seed=allocated_seeds[path_id])
            paths = VGSIMarketDataSim(path_config).simulate(burn_in=burn_in, with_surfaces=False).paths
            progress.set_postfix(path=f"{path_id:03d}", refresh=False)
            states = paths.states[0]
            surfaces = price_surface_batch(config, states, chunk_size=chunk_size)
            diagnostics = surfaces.diagnostics
            if diagnostics is None:
                msg = "Freshly priced VGSI surfaces must include pricing diagnostics."
                raise RuntimeError(msg)
            log.info(
                "Path %d surface pricing: quadrature_calls=%d, quadrature_nodes=%d, unresolved_nan_nodes=%d",
                path_id,
                diagnostics.quadrature_calls,
                diagnostics.quadrature_nodes,
                diagnostics.unresolved_nodes,
            )
            progress.update(n_dates)
            _write_path_archives(
                config=config,
                paths=paths,
                surfaces=surfaces,
                destinations={split: destinations[split][path_index] for split in _SPLITS},
                path_id=path_id,
                path_seed=allocated_seeds[path_id],
                training_steps=training_steps,
                testing_steps=testing_steps,
                burn_in=burn_in,
                chunk_size=chunk_size,
            )
            del surfaces
    if path_ids is None:
        _remove_stale_archives(existing, destinations)
    log.info("Wrote %d paired training/testing path archives to %s", len(selected), output)
    return output


def main() -> None:
    """Generate and persist the dataset described by the adjacent configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", type=int, nargs="+", help="Zero-based path IDs to regenerate independently.")
    args = parser.parse_args()
    settings = _read_config(CONFIG_PATH)
    run = settings["run"]
    log_file = _resolve_log_file(run.get("file_log_path"))
    if isinstance(log_file, Path):
        configure_calibration_logging(
            log_file_name=log_file.name,
            path=log_file.parent,
            file_level=run["file_log_level"],
            stream_level=run["stream_log_level"],
        )
    else:
        configure_calibration_logging(
            log_file_name=log_file,
            file_level=run["file_log_level"],
            stream_level=run["stream_log_level"],
        )
    output_root = Path(run["output"])
    if not output_root.is_absolute():
        output_root = _REPOSITORY / output_root
    output = (output_root / run["run_id"]).resolve()
    path_ids = args.path
    if path_ids is None:
        path_ids = _resume_path_ids(
            CONFIG_PATH,
            output,
            n_paths=settings["model"]["n_paths"],
            overwrite=run["overwrite"],
        )
    output.mkdir(parents=True, exist_ok=True)
    _snapshot_config(CONFIG_PATH, output)
    if not path_ids:
        log.info("Dataset already contains all %d requested paths in %s", settings["model"]["n_paths"], output)
        return
    generate_dataset(
        output,
        config=build_config(config_path=CONFIG_PATH),
        training_steps=run["training_steps"],
        testing_steps=run["testing_steps"],
        burn_in=run["burn_in"],
        chunk_size=run["chunk_size"],
        overwrite=run["overwrite"],
        seeds=list(_path_seeds(settings["model"]["seed"], settings["model"]["n_paths"])),
        path_ids=path_ids,
    )


if __name__ == "__main__":
    main()
