"""JULES-JAX: Differentiable Python/JAX core land surface physics engine ported from JULES vn8.3."""

import jax

from jules_jax import constants, model, radiation, snow, soil, surface, types, utils, vegetation
from jules_jax.model import (
    default_config,
    default_params,
    default_state,
    make_synthetic_forcing,
    simulate,
    step,
)
from jules_jax.types import (
    Diagnostics,
    Forcing,
    JulesConfig,
    JulesParams,
    JulesState,
    NvegParams,
    PFTParams,
    SnowParams,
    SoilParams,
    SurfaceParams,
)


def enable_x64(enabled: bool = True) -> None:
    """Enable (or disable) 64-bit floating-point precision in JAX."""
    jax.config.update("jax_enable_x64", enabled)


__all__ = [
    "constants",
    "model",
    "radiation",
    "snow",
    "soil",
    "surface",
    "types",
    "utils",
    "vegetation",
    "Diagnostics",
    "Forcing",
    "JulesConfig",
    "JulesParams",
    "JulesState",
    "NvegParams",
    "PFTParams",
    "SnowParams",
    "SoilParams",
    "SurfaceParams",
    "default_config",
    "default_params",
    "default_state",
    "enable_x64",
    "make_synthetic_forcing",
    "simulate",
    "step",
]
