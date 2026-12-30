"""Snowpack thermodynamics, compaction, grain aging, and mass/energy balance.

Ported from JULES vn8.3:
- ``src/science/snow/snowtherm_mod.F90``
- ``src/science/snow/compactsnow_mod.F90``
- ``src/science/snow/snowgrain_mod.F90``
- ``src/science/snow/snowpack_mod.F90``
- ``src/science/snow/snow_mod.F90``
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from jules_jax.constants import (
    G,
    HCAPI,
    HCAPW,
    LF,
    PI,
    RHO_ICE,
    RHO_WATER,
    RMOL,
    RSEC_PER_HOUR,
    SNOW_GGR,
    SNOW_LIQ_CAP_FRAC,
    TM,
)
from jules_jax.types import JulesConfig, SnowParams
from jules_jax.utils import safe_div, safe_pow, safe_sqrt, solve_tridiagonal

Array = jax.Array


def snowtherm(
    ds: Array,
    sice: Array,
    sliq: Array,
    i_snow_cond_parm: int = 0,
) -> tuple[Array, Array]:
    """Calculate areal heat capacity and thermal conductivity of snow layers (``snowtherm_mod.F90``).

    Args:
        ds: Snow layer thicknesses (m), shape ``(..., n_snow_layers)``.
        sice: Snow layer ice mass (kg m-2), shape ``(..., n_snow_layers)``.
        sliq: Snow layer liquid mass (kg m-2), shape ``(..., n_snow_layers)``.
        i_snow_cond_parm: 0 for Yen (1981), 1 for Calonne et al. (2011).

    Returns:
        Tuple ``(csnow, ksnow)``:
        - ``csnow``: Areal heat capacity (J K-1 m-2).
        - ``ksnow``: Thermal conductivity (W m-1 K-1).
    """
    csnow = sice * HCAPI + sliq * HCAPW
    active = ds > 1e-12
    rho_snow = jnp.where(active, safe_div(sice + sliq, ds, fill=0.0), 0.0)
    rho_snow = jnp.clip(rho_snow, 0.0, RHO_ICE)

    if i_snow_cond_parm == 0:
        # Yen (1981): k = 2.22 * (rho / rho_water)^1.88
        ksnow_val = 2.22 * safe_pow(rho_snow / RHO_WATER, 1.88)
    else:
        # Calonne et al. (2011)
        ksnow_val = 0.024 - 1.23e-4 * rho_snow + 2.5e-6 * rho_snow * rho_snow

    ksnow = jnp.where(active, jnp.maximum(ksnow_val, 0.024), 0.0)
    return csnow, ksnow


def compactsnow(
    sice: Array,
    sliq: Array,
    tsnow: Array,
    rho_snow: Array,
    snow_params: SnowParams,
    timestep: float,
    l_et_metamorph: bool = False,
) -> tuple[Array, Array]:
    """Mechanical overburden compaction and optional ET metamorphism (``compactsnow_mod.F90``).

    Args:
        sice: Ice content per layer (kg m-2), shape ``(..., n_snow_layers)``.
        sliq: Liquid water content per layer (kg m-2), shape ``(..., n_snow_layers)``.
        tsnow: Snow layer temperature (K), shape ``(..., n_snow_layers)``.
        rho_snow: Current layer density (kg m-3), shape ``(..., n_snow_layers)``.
        snow_params: ``SnowParams`` PyTree.
        timestep: Timestep length (s).
        l_et_metamorph: Whether to include equitemperature metamorphism.

    Returns:
        Tuple ``(rho_snow_new, ds_new)``.
    """
    layer_mass = jnp.maximum(sice + sliq, 0.0)
    # Overlying mass at the midpoint of each layer
    mass_over = jnp.cumsum(layer_mass, axis=-1) - 0.5 * layer_mass

    has_snow = layer_mass > 1e-12
    rho = jnp.where(has_snow, jnp.maximum(rho_snow, snow_params.rho_snow_fresh), snow_params.rho_snow_fresh)
    t_safe = jnp.clip(tsnow, 150.0, TM)

    # Overburden compaction (compactsnow_mod.F90 line 143)
    exp_arg = jnp.clip(14.643 - 4.0e3 / t_safe - 0.02 * rho, -50.0, 50.0)
    rho_new = rho + 0.5e-7 * rho * G * mass_over * timestep * jnp.exp(exp_arg)

    if l_et_metamorph:
        et_arg = jnp.clip(
            -snow_params.b_snow_et * (TM - t_safe)
            - snow_params.c_snow_et * jnp.maximum(0.0, rho_new - snow_params.rho_snow_et_crit),
            -50.0,
            50.0,
        )
        rho_new = rho_new + rho_new * timestep * snow_params.a_snow_et * jnp.exp(et_arg)

    rho_new = jnp.clip(rho_new, snow_params.rho_snow_fresh, RHO_ICE)
    ds_new = jnp.where(has_snow, layer_mass / rho_new, 0.0)
    rho_out = jnp.where(has_snow, rho_new, snow_params.rho_snow_fresh)
    return rho_out, ds_new


def snowgrain_step(
    rgrain: Array,
    snowfall: Array,
    snowmass: Array,
    t_snow: Array,
    snow_params: SnowParams,
    timestep: float,
    i_grain_growth_opt: int = 0,
) -> Array:
    """Update snow grain radius (microns) via Marshall (1989) or Taillandier (2007) (``snowgrain_mod.F90``)."""
    r0 = snow_params.r0
    rmax = snow_params.rmax
    rg = jnp.clip(rgrain, r0, rmax)
    t_safe = jnp.clip(t_snow, 150.0, 320.0)

    is_cold = t_safe < TM
    if i_grain_growth_opt == 0:
        # Marshall (1989)
        rate_cold = jnp.where(
            rg < 150.0,
            SNOW_GGR[1],
            SNOW_GGR[2] * jnp.exp(jnp.clip(-3.7e4 / (RMOL * t_safe), -80.0, 0.0)),
        )
    else:
        # Taillandier et al. (2007) ET growth
        ssa = 3.0 / (RHO_ICE * 1.0e-6 * rg)
        ssa_0 = 3.0 / (RHO_ICE * 1.0e-6 * r0)
        agrain = jnp.maximum(0.00760 * ssa_0 - 0.176 * (t_safe - TM - 2.96), 1e-4)
        bgrain = 0.0629 * ssa_0 - 1.50 * (t_safe - TM - 11.2)
        rate_cold = (
            (1.0e-6 / RSEC_PER_HOUR)
            * RHO_ICE
            * (2.0 * PI * agrain / 3.0)
            * (rg * rg * rg)
            * jnp.exp(jnp.clip((ssa - bgrain) / agrain, -50.0, 30.0))
        )

    rate = jnp.where(is_cold, rate_cold, SNOW_GGR[0])
    rg_grown = safe_sqrt(rg * rg + (rate / PI) * timestep)
    # Fresh snowfall lowers surface grain radius toward r0
    rg_new = rg_grown - (rg - r0) * (snowfall * timestep) / 2.5
    rg_new = jnp.clip(rg_new, r0, rmax)
    return jnp.where(snowmass > 1e-9, rg_new, r0)


def _single_tile_multilayer_snow(
    snow_mass: Array,
    sice: Array,
    sliq: Array,
    tsnow: Array,
    ds: Array,
    rho_snow: Array,
    rgrainl: Array,
    rgrain: Array,
    snowfall: Array,
    ei: Array,
    surf_melt: Array,
    surf_ht_flux: Array,
    tstar: Array,
    t_soil_top: Array,
    dz_soil_top: Array,
    hcons_top: Array,
    snow_params: SnowParams,
    config: JulesConfig,
) -> dict[str, Array]:
    """Update a single tile's multi-layer snowpack (vectorized across tiles with ``jax.vmap``)."""
    dt = config.timestep
    nsmax = config.n_snow_layers
    dz_cap = snow_params.dzsnow  # Target max layer thicknesses (nsmax,)

    # 1. Remove sublimation and surface melt sequentially from top layer downward
    mass_remove_tot = jnp.maximum((ei + surf_melt) * dt, 0.0)
    # Frost deposition when ei < 0 adds to snowfall
    frost_add = jnp.maximum(-ei * dt, 0.0)
    snow_add = jnp.maximum(snowfall * dt, 0.0) + frost_add

    def remove_step(rem, layer_ice):
        taken = jnp.minimum(rem, layer_ice)
        return rem - taken, layer_ice - taken

    rem_after_ice, sice_1 = jax.lax.scan(remove_step, mass_remove_tot, sice)
    # If surface melt/sublimation exceeds ice (e.g. liquid water), remove from sliq
    _, sliq_1 = jax.lax.scan(remove_step, rem_after_ice, sliq)

    # 2. Add new snowfall into top layer (index 0) with fresh snow density & temperature
    t_fresh = jnp.minimum(tstar, TM)
    sice_top_old = sice_1[0]
    sice_top_new = sice_top_old + snow_add
    vol_top_new = safe_div(sice_top_old + sliq_1[0], jnp.maximum(rho_snow[0], snow_params.rho_snow_fresh)) + (
        snow_add / snow_params.rho_snow_fresh
    )
    rho_top_new = jnp.where(
        sice_top_new + sliq_1[0] > 1e-12,
        jnp.clip(safe_div(sice_top_new + sliq_1[0], vol_top_new, fill=snow_params.rho_snow_fresh),
                 snow_params.rho_snow_fresh, RHO_ICE),
        snow_params.rho_snow_fresh,
    )
    # Enthalpy-weighted temperature of top layer after snowfall
    c_old = sice_top_old * HCAPI + sliq_1[0] * HCAPW
    c_add = snow_add * HCAPI
    t_top_new = safe_div(c_old * tsnow[0] + c_add * t_fresh, c_old + c_add, fill=t_fresh)

    sice_2 = sice_1.at[0].set(sice_top_new)
    rho_2 = rho_snow.at[0].set(rho_top_new)
    tsnow_2 = tsnow.at[0].set(t_top_new)
    ds_2 = jnp.where(sice_2 + sliq_1 > 1e-12, (sice_2 + sliq_1) / rho_2, 0.0)

    # Distribute overflowing top-layer snow into deeper layers if ds > dz_cap (simple conservative shift)
    def push_down_step(carry, idx):
        overflow_ice, overflow_liq, overflow_t, overflow_rho = carry
        ice_i = sice_2[idx] + overflow_ice
        liq_i = sliq_1[idx] + overflow_liq
        tot_i = ice_i + liq_i

        # Blend density & temperature conservatively
        vol_i = safe_div(sice_2[idx] + sliq_1[idx], jnp.maximum(rho_2[idx], snow_params.rho_snow_fresh)) + safe_div(
            overflow_ice + overflow_liq, jnp.maximum(overflow_rho, snow_params.rho_snow_fresh)
        )
        rho_i = jnp.where(
            tot_i > 1e-12,
            jnp.clip(safe_div(tot_i, vol_i, fill=snow_params.rho_snow_fresh),
                     snow_params.rho_snow_fresh, RHO_ICE),
            snow_params.rho_snow_fresh,
        )
        c_exist = sice_2[idx] * HCAPI + sliq_1[idx] * HCAPW
        c_over = overflow_ice * HCAPI + overflow_liq * HCAPW
        t_i = safe_div(c_exist * tsnow_2[idx] + c_over * overflow_t, c_exist + c_over, fill=tsnow_2[idx])

        ds_i = jnp.where(tot_i > 1e-12, tot_i / rho_i, 0.0)
        # Last layer holds all remaining snow without capping thickness
        is_last = idx == (nsmax - 1)
        excess_frac = jnp.where(
            is_last | (ds_i <= dz_cap[idx]),
            0.0,
            jnp.clip((ds_i - dz_cap[idx]) / jnp.maximum(ds_i, 1e-12), 0.0, 1.0),
        )
        keep_frac = 1.0 - excess_frac
        out_ice = ice_i * keep_frac
        out_liq = liq_i * keep_frac
        out_ds = ds_i * keep_frac
        return (ice_i * excess_frac, liq_i * excess_frac, t_i, rho_i), (out_ice, out_liq, t_i, rho_i, out_ds)

    _, (sice_3, sliq_3, tsnow_3, rho_3, ds_3) = jax.lax.scan(
        push_down_step,
        (
            jnp.asarray(0.0, dtype=sice.dtype),
            jnp.asarray(0.0, dtype=sice.dtype),
            t_fresh,
            snow_params.rho_snow_fresh,
        ),
        jnp.arange(nsmax),
    )

    # 3. Snow thermal properties and implicit heat conduction through snow layers
    total_snow_mass = jnp.sum(sice_3 + sliq_3)
    has_pack = total_snow_mass > 1e-6

    csnow, ksnow = snowtherm(ds_3, sice_3, sliq_3, i_snow_cond_parm=config.i_snow_cond_parm)
    # Effective heat capacity floor for inactive (zero-mass) layers so tridiagonal is well-conditioned
    active_l = (sice_3 + sliq_3) > 1e-12
    c_eff = jnp.where(active_l, jnp.maximum(csnow, 1.0), 1.0)

    # Conductances between adjacent snow layers
    if nsmax > 1:
        r_snow = jnp.where(active_l, ds_3 / jnp.maximum(ksnow, 0.024), 0.0)
        cond_int = jnp.where(
            active_l[:-1] & active_l[1:],
            safe_div(2.0, r_snow[:-1] + r_snow[1:], fill=0.0),
            0.0,
        )
    else:
        r_snow = jnp.where(active_l, ds_3 / jnp.maximum(ksnow, 0.024), 0.0)
        cond_int = jnp.zeros((0,), dtype=sice.dtype)

    # Basal conductance from bottom active snow layer to top soil layer
    r_soil_half = 0.5 * dz_soil_top / jnp.maximum(hcons_top, 0.05)
    # Identify deepest active layer (for simplicity, couple bottom-most active layer to soil)
    layer_idx = jnp.arange(nsmax)
    deepest_idx = jnp.max(jnp.where(active_l, layer_idx, 0))
    is_basal = (layer_idx == deepest_idx) & has_pack
    cond_basal = jnp.where(
        is_basal,
        safe_div(1.0, 0.5 * r_snow + r_soil_half, fill=0.0),
        0.0,
    )

    # Assemble tridiagonal system for implicit snow layer temperatures T_new
    # c_i * (T_i^{n+1} - T_i^n) / dt = G_top*delta_{i,0} + cond_{i-1}*(T_{i-1}-T_i) + cond_i*(T_{i+1}-T_i) - cond_basal_i*(T_i - T_soil_0)
    cond_up = jnp.concatenate([jnp.zeros((1,), dtype=sice.dtype), cond_int])
    cond_dn = jnp.concatenate([cond_int, jnp.zeros((1,), dtype=sice.dtype)])

    top_flux = jnp.zeros((nsmax,), dtype=sice.dtype).at[0].set(jnp.where(has_pack, surf_ht_flux, 0.0))

    a_tri = -(dt / c_eff) * cond_up
    c_tri = -(dt / c_eff) * cond_dn
    b_tri = 1.0 + (dt / c_eff) * (cond_up + cond_dn + cond_basal)
    d_tri = tsnow_3 + (dt / c_eff) * (top_flux + cond_basal * t_soil_top)

    tsnow_cond = solve_tridiagonal(a_tri, b_tri, c_tri, d_tri)
    tsnow_cond = jnp.where(active_l, tsnow_cond, t_fresh)

    # Heat flux leaving base of snowpack into top soil layer (W m-2)
    g_snow_to_soil = jnp.sum(cond_basal * (tsnow_cond - t_soil_top))
    surf_ht_flux_soil = jnp.where(has_pack, g_snow_to_soil, surf_ht_flux)

    # 4. Internal phase change (melting when T > TM; refreezing when T < TM and sliq > 0)
    melt_energy = jnp.where(active_l, jnp.maximum(tsnow_cond - TM, 0.0) * c_eff, 0.0)
    internal_melt = jnp.minimum(melt_energy / LF, sice_3)
    sice_4 = sice_3 - internal_melt
    sliq_4 = sliq_3 + internal_melt
    tsnow_4 = jnp.where(active_l, tsnow_cond - safe_div(internal_melt * LF, c_eff, fill=0.0), t_fresh)

    freeze_energy = jnp.where(active_l, jnp.maximum(TM - tsnow_4, 0.0) * c_eff, 0.0)
    refreeze = jnp.minimum(freeze_energy / LF, sliq_4)
    sice_5 = sice_4 + refreeze
    sliq_5 = sliq_4 - refreeze
    tsnow_5 = jnp.where(active_l, jnp.minimum(tsnow_4 + safe_div(refreeze * LF, c_eff, fill=0.0), TM), t_fresh)

    # 5. Liquid water percolation & drainage out of bottom of snowpack
    def perc_step(inflow_liq, idx):
        liq_tot = sliq_5[idx] + inflow_liq
        ice_i = sice_5[idx]
        ds_i = jnp.where(ice_i > 1e-12, ds_3[idx], 0.0)
        porosity = jnp.maximum(1.0 - safe_div(ice_i, RHO_ICE * ds_i, fill=1.0), 0.0)
        cap_i = jnp.where(ice_i > 1e-12, SNOW_LIQ_CAP_FRAC * RHO_WATER * ds_i * porosity, 0.0)
        kept = jnp.minimum(liq_tot, cap_i)
        drain = jnp.maximum(liq_tot - kept, 0.0)
        return drain, kept

    drain_mass, sliq_6 = jax.lax.scan(
        perc_step, jnp.asarray(0.0, dtype=sice.dtype), jnp.arange(nsmax)
    )
    drain_rate = drain_mass / dt

    # 6. Compaction & grain growth
    rho_final, ds_final = compactsnow(
        sice_5, sliq_6, tsnow_5, rho_3, snow_params, dt, l_et_metamorph=config.l_et_metamorph
    )
    snow_mass_final = jnp.sum(sice_5 + sliq_6)
    snow_depth_final = jnp.sum(ds_final)
    rho_grnd_final = jnp.where(
        snow_depth_final > 1e-9,
        jnp.clip(safe_div(snow_mass_final, snow_depth_final, fill=snow_params.rho_snow_const),
                 snow_params.rho_snow_fresh, RHO_ICE),
        snow_params.rho_snow_const,
    )

    rgrain_new = snowgrain_step(
        rgrain, snowfall, snow_mass_final, tsnow_5[0], snow_params, dt,
        i_grain_growth_opt=config.i_grain_growth_opt,
    )
    rgrainl_new = jax.vmap(
        lambda rg_l, t_l, m_l: snowgrain_step(
            rg_l, jnp.asarray(0.0, dtype=sice.dtype), m_l, t_l, snow_params, dt,
            i_grain_growth_opt=config.i_grain_growth_opt,
        )
    )(rgrainl, tsnow_5, sice_5)

    # Total melt water reaching soil surface = surface melt + internal snowpack meltwater drainage
    # Note: surface melt mass was already removed from snowpack above, so total liquid melt out is
    # surf_melt (capped by actual mass removed) + drain_rate
    total_melt_rate = surf_melt + drain_rate

    return {
        "snow_surft": snow_mass_final,
        "snowdepth_surft": snow_depth_final,
        "rho_snow_grnd_surft": rho_grnd_final,
        "rgrain_surft": rgrain_new,
        "sice_surft": sice_5,
        "sliq_surft": sliq_6,
        "tsnow_surft": tsnow_5,
        "ds_surft": ds_final,
        "rho_snow_surft": rho_final,
        "rgrainl_surft": rgrainl_new,
        "melt_total_surft": total_melt_rate,
        "surf_ht_flux_soil_surft": surf_ht_flux_soil,
    }


def snow_step(
    snow_surft: Array,
    snowdepth_surft: Array,
    rho_snow_grnd_surft: Array,
    rgrain_surft: Array,
    sice_surft: Array,
    sliq_surft: Array,
    tsnow_surft: Array,
    ds_surft: Array,
    rho_snow_surft: Array,
    rgrainl_surft: Array,
    snowfall: Array,
    ei_surft: Array,
    melt_surft: Array,
    surf_ht_flux_surft: Array,
    tstar_surft: Array,
    t_soil_top: Array,
    dz_soil_top: Array,
    hcons_top: Array,
    snow_params: SnowParams,
    config: JulesConfig,
) -> dict[str, Array]:
    """Advance snowpack on all tiles for one timestep (zero-layer or multi-layer)."""
    dt = config.timestep
    n_tiles = snow_surft.shape[0]
    snowfall_tile = jnp.broadcast_to(snowfall, (n_tiles,))

    if config.n_snow_layers == 0:
        # Zero-layer bulk snow model
        snow_new = jnp.maximum(
            snow_surft + (snowfall_tile - ei_surft - melt_surft) * dt,
            0.0,
        )
        rho_new = jnp.full_like(rho_snow_grnd_surft, snow_params.rho_snow_const)
        depth_new = snow_new / rho_new
        rgrain_new = snowgrain_step(
            rgrain_surft, snowfall_tile, snow_new, tstar_surft, snow_params, dt,
            i_grain_growth_opt=config.i_grain_growth_opt,
        )
        return {
            "snow_surft": snow_new,
            "snowdepth_surft": depth_new,
            "rho_snow_grnd_surft": rho_new,
            "rgrain_surft": rgrain_new,
            "sice_surft": sice_surft,
            "sliq_surft": sliq_surft,
            "tsnow_surft": tsnow_surft,
            "ds_surft": ds_surft,
            "rho_snow_surft": rho_snow_surft,
            "rgrainl_surft": rgrainl_surft,
            "melt_total_surft": melt_surft,
            "surf_ht_flux_soil_surft": surf_ht_flux_surft,
        }

    # Multi-layer snowpack vectorized across all tiles
    return jax.vmap(
        lambda sm, si, sl, ts, d, rh, rgl, rg, sf, ei, ml, shf, tst: _single_tile_multilayer_snow(
            sm, si, sl, ts, d, rh, rgl, rg, sf, ei, ml, shf, tst,
            t_soil_top, dz_soil_top, hcons_top, snow_params, config,
        )
    )(
        snow_surft,
        sice_surft,
        sliq_surft,
        tsnow_surft,
        ds_surft,
        rho_snow_surft,
        rgrainl_surft,
        rgrain_surft,
        snowfall_tile,
        ei_surft,
        melt_surft,
        surf_ht_flux_surft,
        tstar_surft,
    )
