"""Volatility-dynamics models and VGSI market simulation interfaces."""

from vol_risk.vol_sim.vgsi_archive import (
    VGSISplit,
    load_vgsi_market_archive,
    load_vgsi_market_data,
)
from vol_risk.vol_sim.vgsi_engine import StepInnovations
from vol_risk.vol_sim.vgsi_market import (
    ContinuationResult,
    MarketDataResult,
    MarketSnapshot,
    VGSIMarketDataSim,
    simulate_continuation,
    simulate_continuation_from_innovations,
)
from vol_risk.vol_sim.vgsi_shocks import ResidualDependenceConfig

__all__ = [
    "ContinuationResult",
    "MarketDataResult",
    "MarketSnapshot",
    "ResidualDependenceConfig",
    "StepInnovations",
    "VGSIMarketDataSim",
    "VGSISplit",
    "load_vgsi_market_archive",
    "load_vgsi_market_data",
    "simulate_continuation",
    "simulate_continuation_from_innovations",
]
