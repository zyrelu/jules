"""Surface radiation, solar zenith angle, snow albedo, and land tile albedo.

Ported from JULES vn8.3:
- ``src/control/standalone/zenith_mod.F90``
- ``src/science/radiation/albsnow_jls_mod.F90``
- ``src/science/radiation/jules_land_albedo_jls_mod.F90``
- ``src/control/standalone/update/calc_downward_rad_mod.F90``
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from jules_jax.constants import (
    DTLAND,
    KLAND,
    PI,
    SBCON,
    TCLAND,
    TM,
)
from jules_jax.types import JulesConfig, JulesParams, SnowParams
from jules_jax.utils import safe_log, safe_pow, safe_sqrt

Array = jax.Array


def calc_cosz(
    lat_deg: Array,
    lon_deg: Array,
    day_of_year: Array,
    sec_of_day: Array,
) -> Array:
    """Compute cosine of the solar zenith angle (clipped to ``>= 0``).

    Args:
        lat_deg: Latitude in degrees north.
        lon_deg: Longitude in degrees east.
        day_of_year: Day of year (1..365).
        sec_of_day: UTC seconds since midnight (0..86400).

    Returns:
        Cosine of solar zenith angle in ``[0, 1]``.
    """
    lat = jnp.deg2rad(lat_deg)
    # Solar declination angle (Spencer / standard astronomical approximation)
    gamma = 2.0 * PI * (day_of_year - 1.0) / 365.0
    decl = (
        0.006918
        - 0.399912 * jnp.cos(gamma)
        + 0.070257 * jnp.sin(gamma)
        - 0.006758 * jnp.cos(2.0 * gamma)
        + 0.000907 * jnp.sin(2.0 * gamma)
    )
    # Local solar hour angle (0 at local solar noon)
    solar_hour = (sec_of_day / 3600.0) + (lon_deg / 15.0)
    hour_angle = jnp.deg2rad(15.0 * (solar_hour - 12.0))
    cosz = jnp.sin(lat) * jnp.sin(decl) + jnp.cos(lat) * jnp.cos(decl) * jnp.cos(hour_angle)
    return jnp.maximum(cosz, 0.0)


def albsnow(
    cosz: Array,
    rgrain_surft: Array,
    snowdepth_surft: Array,
    snow_params: SnowParams,
) -> Array:
    """Calculate 4-band spectral snow albedos following Marshall (1989) / JULES ``albsnow``.

    Bands along the last axis:
        0: Direct beam visible (VIS)
        1: Diffuse visible (VIS)
        2: Direct beam near-IR (NIR)
        3: Diffuse near-IR (NIR)

    Args:
        cosz: Scalar cosine of solar zenith angle.
        rgrain_surft: Surface snow grain radius (microns), shape ``(n_tiles,)``.
        snowdepth_surft: Snow depth on tiles (m), shape ``(n_tiles,)``.
        snow_params: Snow parameters PyTree.

    Returns:
        Snow spectral albedos of shape ``(n_tiles, 4)``.
    """
    r0 = snow_params.r0
    sqrt_r0 = safe_sqrt(r0)
    rgrain = jnp.clip(rgrain_surft, r0, snow_params.rmax)

    # Zenith effective grain size (albsnow_jls_mod.F90 line 90)
    zen_fac = jnp.maximum(1.0 + 0.77 * (cosz - 0.65), 0.1)
    reff = rgrain * (zen_fac * zen_fac)

    alb_vis_dir = snow_params.amax_vis - 0.002 * (safe_sqrt(reff) - sqrt_r0)
    alb_vis_dif = snow_params.amax_vis - 0.002 * (safe_sqrt(rgrain) - sqrt_r0)
    alb_nir_dir = snow_params.amax_nir - 0.09 * safe_log(reff / r0)
    alb_nir_dif = snow_params.amax_nir - 0.09 * safe_log(rgrain / r0)

    # Soot adjustment in visible bands (albsnow_jls_mod.F90 lines 105-119)
    sigma_vis = jnp.maximum(snow_params.soot * rgrain / 0.0017, 0.0)
    hi_vis = sigma_vis > 1.0
    pow_vis_hi = safe_pow(sigma_vis, 0.46, fill=1.0)
    pow_vis_lo = safe_pow(sigma_vis, 0.60, fill=0.0)

    alb_vis_dir = jnp.where(
        hi_vis,
        0.07 + 0.5 * (alb_vis_dir - 0.07) / pow_vis_hi,
        alb_vis_dir - 0.5 * (alb_vis_dir - 0.07) * pow_vis_lo,
    )
    alb_vis_dif = jnp.where(
        hi_vis,
        0.07 + 0.5 * (alb_vis_dif - 0.07) / pow_vis_hi,
        alb_vis_dif - 0.5 * (alb_vis_dif - 0.07) * pow_vis_lo,
    )

    # Soot adjustment in near-IR bands (albsnow_jls_mod.F90 lines 129-143)
    sigma_nir = jnp.maximum(snow_params.soot * rgrain / 0.004, 0.0)
    hi_nir = sigma_nir > 1.0
    pow_nir_hi = safe_pow(sigma_nir, 0.60, fill=1.0)
    pow_nir_lo = safe_pow(sigma_nir, 0.70, fill=0.0)

    alb_nir_dir = jnp.where(
        hi_nir,
        0.06 + 0.5 * (alb_nir_dir - 0.06) / pow_nir_hi,
        alb_nir_dir - 0.5 * (alb_nir_dir - 0.06) * pow_nir_lo,
    )
    alb_nir_dif = jnp.where(
        hi_nir,
        0.06 + 0.5 * (alb_nir_dif - 0.06) / pow_nir_hi,
        alb_nir_dif - 0.5 * (alb_nir_dif - 0.06) * pow_nir_lo,
    )

    alb = jnp.stack([alb_vis_dir, alb_vis_dif, alb_nir_dir, alb_nir_dif], axis=-1)
    alb = jnp.clip(alb, 0.05, 0.99)
    has_snow = snowdepth_surft[:, None] > 0.0
    return jnp.where(has_snow, alb, 0.0)


def land_albedo(
    cosz: Array,
    snowdepth_surft: Array,
    rgrain_surft: Array,
    tstar_surft: Array,
    diff_frac: Array,
    params: JulesParams,
    config: JulesConfig,
) -> tuple[Array, Array]:
    """Compute tile spectral albedos ``(n_tiles, 4)`` and broadband albedos ``(n_tiles,)``.

    Implements JULES land tile albedo blending snow-free canopy/non-veg albedos with
    snow-covered albedos using the snow masking factor ``1 - exp(-maskd * snowdepth)``
    (``jules_land_albedo_jls_mod.F90``).

    Args:
        cosz: Scalar cosine of solar zenith angle.
        snowdepth_surft: Snow depth per tile (m), shape ``(n_tiles,)``.
        rgrain_surft: Snow grain radius per tile (microns), shape ``(n_tiles,)``.
        tstar_surft: Surface temperature per tile (K), shape ``(n_tiles,)``.
        diff_frac: Diffuse fraction of downward shortwave radiation in ``[0, 1]``.
        params: Complete ``JulesParams`` PyTree.
        config: Static ``JulesConfig``.

    Returns:
        Tuple ``(alb_tile_4band, albedo_broadband)`` with shapes ``(n_tiles, 4)`` and ``(n_tiles,)``.
    """
    pft = params.pft
    nveg = params.nveg
    soil = params.soil
    snow = params.snow

    # 1. Snow-free tile albedos
    # PFT snow-free albedo: Beer-Lambert blend between bare soil and dense canopy
    f_can = 1.0 - jnp.exp(-pft.kext * pft.lai)
    albsnf_pft = (1.0 - f_can) * soil.albsoil + f_can * pft.albsnf_max

    # Non-veg snow-free albedo (negative albsnf means bare soil tile -> use soil.albsoil)
    albsnf_nvg = jnp.where(nveg.albsnf < 0.0, soil.albsoil, nveg.albsnf)
    albsnf_tile = jnp.concatenate([albsnf_pft, albsnf_nvg], axis=0)

    # Split snow-free albedo into VIS/NIR bands for spectral mode
    # PFT uses leaf reflectance alpar/alnir; non-veg uses broadband value across bands
    alb_vis_pft = (1.0 - f_can) * (0.65 * soil.albsoil) + f_can * pft.alpar
    alb_nir_pft = (1.0 - f_can) * (1.35 * soil.albsoil) + f_can * pft.alnir
    alb_vis_tile = jnp.concatenate([alb_vis_pft, albsnf_nvg], axis=0)
    alb_nir_tile = jnp.concatenate([alb_nir_pft, albsnf_nvg], axis=0)
    alb_sf_4 = jnp.stack([alb_vis_tile, alb_vis_tile, alb_nir_tile, alb_nir_tile], axis=-1)

    # 2. Snow-covered tile albedos
    # Snow cover masking fraction on each tile (HCTN 30 Eq. 5)
    f_snow = 1.0 - jnp.exp(-snow.maskd * jnp.maximum(snowdepth_surft, 0.0))

    if config.l_spec_albedo:
        # Spectral prognostic snow albedo (Marshall 1989)
        alb_snow_4 = albsnow(cosz, rgrain_surft, snowdepth_surft, snow)
        # Canopy shading reduces snow albedo on tall PFTs toward albsnc_max
        can_mask_pft = jnp.exp(-pft.kext * pft.lai)
        can_mask_nvg = jnp.ones((config.n_nvg,), dtype=albsnf_tile.dtype)
        can_mask = jnp.concatenate([can_mask_pft, can_mask_nvg], axis=0)[:, None]
        alb_sc_pft_base = pft.albsnc_max[:, None] * jnp.ones((1, 4))
        alb_sc_nvg_base = nveg.albsnc[:, None] * jnp.ones((1, 4))
        alb_sc_base = jnp.concatenate([alb_sc_pft_base, alb_sc_nvg_base], axis=0)
        alb_sc_4 = can_mask * alb_snow_4 + (1.0 - can_mask) * alb_sc_base
        alb_tile_4 = (1.0 - f_snow[:, None]) * alb_sf_4 + f_snow[:, None] * alb_sc_4
    else:
        # Diagnostic temperature-dependent all-band snow albedo (HCTN 30 Eq. 4)
        albsnc_pft = (1.0 - f_can) * pft.albsnc_min + f_can * pft.albsnc_max
        albsnc_cold = jnp.concatenate([albsnc_pft, nveg.albsnc], axis=0)
        # Temperature aging near melting point TM
        t_eff = jnp.clip(tstar_surft, TCLAND, TM)
        albsnc_t = albsnc_cold - KLAND * (t_eff - TCLAND) * (albsnc_cold - albsnf_tile) / DTLAND
        albsnc_t = jnp.clip(albsnc_t, albsnf_tile, albsnc_cold)
        alb_bb = (1.0 - f_snow) * albsnf_tile + f_snow * albsnc_t
        alb_tile_4 = jnp.repeat(alb_bb[:, None], 4, axis=-1)

    alb_tile_4 = jnp.clip(alb_tile_4, 0.02, 0.98)

    # Combine 4 spectral bands into broadband albedo (50% VIS, 50% NIR; direct vs diffuse)
    df = jnp.clip(diff_frac, 0.0, 1.0)
    wght = jnp.array([0.5 * (1.0 - df), 0.5 * df, 0.5 * (1.0 - df), 0.5 * df])
    albedo_bb = jnp.sum(alb_tile_4 * wght[None, :], axis=-1)
    return alb_tile_4, albedo_bb


def surface_radiation(
    sw_down: Array,
    lw_down: Array,
    albedo_surft: Array,
    emis_surft: Array,
    tstar_surft: Array,
) -> tuple[Array, Array, Array, Array]:
    """Compute tile net shortwave, net longwave, total net radiation, and incident PAR.

    Args:
        sw_down: Downward broadband shortwave radiation (W m-2).
        lw_down: Downward longwave radiation (W m-2).
        albedo_surft: Tile broadband albedos (-), shape ``(n_tiles,)``.
        emis_surft: Tile longwave emissivities (-), shape ``(n_tiles,)``.
        tstar_surft: Tile surface skin temperatures (K), shape ``(n_tiles,)``.

    Returns:
        Tuple ``(sw_net_surft, lw_net_surft, radnet_surft, ipar)`` where the first three
        have shape ``(n_tiles,)`` (W m-2) and ``ipar`` is scalar incident PAR (W m-2).
    """
    sw_down_pos = jnp.maximum(sw_down, 0.0)
    sw_net_surft = sw_down_pos * (1.0 - albedo_surft)
    lw_up_surft = emis_surft * SBCON * jnp.power(tstar_surft, 4.0)
    # Absorbed LW down minus emitted LW up (standard JULES greybody surface balance)
    lw_net_surft = emis_surft * lw_down - lw_up_surft
    radnet_surft = sw_net_surft + lw_net_surft
    # Incident PAR is 50% of downward shortwave in standalone JULES (calc_downward_rad_mod)
    ipar = 0.5 * sw_down_pos
    return sw_net_surft, lw_net_surft, radnet_surft, ipar
