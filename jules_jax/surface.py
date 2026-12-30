"""Surface boundary layer exchange, Monin-Obukhov stability, resistance, and energy balance.

Ported from JULES vn8.3:
- ``src/science/surface/calc_air_dens_jls_mod.F90``
- ``src/science/surface/sf_rib.F90``
- ``src/science/surface/phi_m_h.F90``
- ``src/science/surface/fcdch.F90``
- ``src/science/surface/sf_resist_jls.F90``
- ``src/science/surface/sf_flux_mod.F90``
- ``src/science/surface/sf_melt_jls.F90``
- ``src/science/surface/sf_evap_jls.F90``
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from jules_jax.constants import (
    BH_A,
    BH_B,
    BH_C_OVER_D,
    BH_D,
    CP,
    C_VIRTUAL,
    G,
    GRCP,
    LC,
    LF,
    MIN_USTAR,
    MIN_WIND,
    MO_BETA,
    R_DRY,
    RI_M,
    SBCON,
    TM,
    VKMAN,
)
from jules_jax.types import JulesConfig, JulesParams
from jules_jax.utils import dqsat_dt, qsat, safe_div, safe_log, safe_pow, safe_sqrt

Array = jax.Array


def calc_air_density(t_air: Array, q_air: Array, pstar: Array) -> Array:
    """Compute surface air density ``rhostar`` (kg m-3) from ideal gas law."""
    tv = t_air * (1.0 + C_VIRTUAL * q_air)
    return safe_div(pstar, R_DRY * tv, fill=1.2)


def tile_roughness(
    snowdepth_surft: Array,
    params: JulesParams,
) -> tuple[Array, Array]:
    """Compute momentum ``z0m`` and scalar ``z0h`` roughness lengths per tile (m)."""
    pft = params.pft
    nveg = params.nveg

    z0m_pft = jnp.maximum(pft.dz0v_dh * pft.canht, 1e-4)
    z0h_pft = jnp.maximum(pft.z0hm * z0m_pft, 1e-7)

    z0m_nvg = jnp.maximum(nveg.z0m, 1e-4)
    z0h_nvg = jnp.maximum(nveg.z0hm * z0m_nvg, 1e-7)

    z0m = jnp.concatenate([z0m_pft, z0m_nvg], axis=0)
    z0h = jnp.concatenate([z0h_pft, z0h_nvg], axis=0)

    # Smoothly adjust roughness length when snow buries low vegetation / bare ground
    z0_snow = 5.0e-4
    z0m_eff = jnp.maximum(z0m - 0.1 * snowdepth_surft, jnp.minimum(z0m, z0_snow))
    z0h_eff = z0h * safe_div(z0m_eff, z0m, fill=1.0)
    return z0m_eff, z0h_eff


def sf_rib(
    t_air: Array,
    q_air: Array,
    tstar: Array,
    qstar: Array,
    resft: Array,
    vshr: Array,
    z0m: Array,
    z0h: Array,
    z1_uv: Array,
    z1_tq: Array,
) -> tuple[Array, Array]:
    """Calculate bulk Richardson number ``rib`` and buoyancy jump ``db`` (``sf_rib.F90``).

    Args:
        t_air: Air temperature at ``z1_tq`` (K), scalar.
        q_air: Specific humidity at ``z1_tq`` (kg/kg), scalar.
        tstar: Tile surface skin temperature (K), shape ``(n_tiles,)``.
        qstar: Tile saturation specific humidity (kg/kg), shape ``(n_tiles,)``.
        resft: Total moisture resistance factor (-), shape ``(n_tiles,)``.
        vshr: Wind speed magnitude (m s-1), scalar.
        z0m: Momentum roughness length (m), shape ``(n_tiles,)``.
        z0h: Scalar roughness length (m), shape ``(n_tiles,)``.
        z1_uv: Reference height for wind (m), scalar.
        z1_tq: Reference height for temperature/humidity (m), scalar.

    Returns:
        Tuple ``(rib, db)``, each of shape ``(n_tiles,)``.
    """
    bt = 1.0 / jnp.maximum(t_air, 100.0)
    bq = C_VIRTUAL / (1.0 + C_VIRTUAL * q_air)
    dtemp = t_air - tstar + GRCP * (z1_tq + z0m - z0h)
    dq = q_air - qstar
    db = G * (bt * dtemp + bq * resft * dq)
    vshr_safe = jnp.maximum(vshr, MIN_WIND)
    rib = z1_uv * db / (vshr_safe * vshr_safe)
    rib = jnp.clip(rib, -100.0, RI_M)
    return rib, db


def phi_m_h(
    recip_l_mo: Array,
    z_uv: Array,
    z_tq: Array,
    z0m: Array,
    z0h: Array,
) -> tuple[Array, Array]:
    """Integrated Monin-Obukhov stability functions ``phi_m`` and ``phi_h`` (``phi_m_h.F90``).

    - Neutral / stable (``recip_l_mo >= 0``): Beljaars & Holtslag (1991).
    - Unstable (``recip_l_mo < 0``): Dyer-Hicks / Paulson formulation.

    Uses the double-where pattern to ensure completely finite gradients across stability regimes.
    """
    phi_mn = safe_log((z_uv + z0m) / z0m)
    phi_hn = safe_log((z_tq + z0m) / z0h)

    zeta_uv = (z_uv + z0m) * recip_l_mo
    zeta_tq = (z_tq + z0m) * recip_l_mo
    zeta_0m = z0m * recip_l_mo
    zeta_0h = z0h * recip_l_mo

    stable = recip_l_mo >= 0.0

    # --- Stable branch (Beljaars & Holtslag 1991) ---
    z_uv_s = jnp.where(stable, jnp.clip(zeta_uv, 0.0, 100.0), 0.0)
    z_tq_s = jnp.where(stable, jnp.clip(zeta_tq, 0.0, 100.0), 0.0)
    z_0m_s = jnp.where(stable, jnp.clip(zeta_0m, 0.0, 100.0), 0.0)
    z_0h_s = jnp.where(stable, jnp.clip(zeta_0h, 0.0, 100.0), 0.0)

    phi_m_stable = (
        phi_mn
        + BH_A * (z_uv_s - z_0m_s)
        + BH_B
        * (
            (z_uv_s - BH_C_OVER_D) * jnp.exp(-BH_D * z_uv_s)
            - (z_0m_s - BH_C_OVER_D) * jnp.exp(-BH_D * z_0m_s)
        )
    )
    fz1 = safe_sqrt(1.0 + (2.0 / 3.0) * BH_A * z_tq_s)
    fz0 = safe_sqrt(1.0 + (2.0 / 3.0) * BH_A * z_0h_s)
    phi_h_stable = (
        phi_hn
        + (fz1 * fz1 * fz1 - fz0 * fz0 * fz0)
        + BH_B
        * (
            (z_tq_s - BH_C_OVER_D) * jnp.exp(-BH_D * z_tq_s)
            - (z_0h_s - BH_C_OVER_D) * jnp.exp(-BH_D * z_0h_s)
        )
    )

    # --- Unstable branch (Dyer-Hicks / Paulson) ---
    z_uv_u = jnp.where(stable, 0.0, jnp.clip(zeta_uv, -100.0, 0.0))
    z_tq_u = jnp.where(stable, 0.0, jnp.clip(zeta_tq, -100.0, 0.0))
    z_0m_u = jnp.where(stable, 0.0, jnp.clip(zeta_0m, -100.0, 0.0))
    z_0h_u = jnp.where(stable, 0.0, jnp.clip(zeta_0h, -100.0, 0.0))

    x_uv_sq = safe_sqrt(1.0 - 16.0 * z_uv_u)
    x_0m_sq = safe_sqrt(1.0 - 16.0 * z_0m_u)
    x_uv = safe_sqrt(x_uv_sq)
    x_0m = safe_sqrt(x_0m_sq)

    phi_m_unstable = (
        phi_mn
        - 2.0 * safe_log((1.0 + x_uv) / (1.0 + x_0m))
        - safe_log((1.0 + x_uv_sq) / (1.0 + x_0m_sq))
        + 2.0 * (jnp.arctan(x_uv) - jnp.arctan(x_0m))
    )

    y_tq = safe_sqrt(1.0 - 16.0 * z_tq_u)
    y_0h = safe_sqrt(1.0 - 16.0 * z_0h_u)
    phi_h_unstable = phi_hn - 2.0 * safe_log((1.0 + y_tq) / (1.0 + y_0h))

    phi_m = jnp.maximum(jnp.where(stable, phi_m_stable, phi_m_unstable), 0.1)
    phi_h = jnp.maximum(jnp.where(stable, phi_h_stable, phi_h_unstable), 0.1)
    return phi_m, phi_h


def fcdch(
    db: Array,
    vshr: Array,
    z0m: Array,
    z0h: Array,
    z1_uv: Array,
    z1_tq: Array,
    zh: Array,
    n_its: int = 5,
) -> tuple[Array, Array, Array, Array]:
    """Iteratively solve Monin-Obukhov surface transfer coefficients (``fcdch.F90``).

    Args:
        db: Buoyancy difference between surface and level 1 (m s-2), shape ``(n_tiles,)``.
        vshr: Wind speed magnitude (m s-1), scalar.
        z0m: Momentum roughness length (m), shape ``(n_tiles,)``.
        z0h: Scalar roughness length (m), shape ``(n_tiles,)``.
        z1_uv: Reference height for wind (m).
        z1_tq: Reference height for temperature/humidity (m).
        zh: Boundary-layer depth (m).
        n_its: Fixed number of MO iterations (default 5, matching JULES ``n_its``).

    Returns:
        Tuple ``(cdv, chv, u_star, recip_l_mo)``, each of shape ``(n_tiles,)``:
        - ``cdv``: Momentum transfer coefficient times wind speed ``C_D * V`` (m s-1).
        - ``chv``: Heat/moisture transfer coefficient times wind speed ``C_H * V`` (m s-1).
        - ``u_star``: Friction velocity (m s-1).
        - ``recip_l_mo``: Reciprocal Monin-Obukhov length ``1 / L`` (m-1).
    """
    v_s_init = jnp.maximum(vshr, MIN_WIND) * jnp.ones_like(z0m)
    phi_mn = safe_log((z1_uv + z0m) / z0m)
    phi_hn = safe_log((z1_tq + z0m) / z0h)

    # Initial guess for 1 / L from neutral drag & bulk Richardson number
    cd_n = (VKMAN / phi_mn) ** 2
    ch_n = (VKMAN / phi_mn) * (VKMAN / phi_hn)
    rib_init = jnp.clip(z1_uv * db / (v_s_init * v_s_init), -100.0, RI_M)
    recip_l_init = jnp.clip(
        rib_init * safe_div(ch_n, cd_n * safe_sqrt(cd_n)) / jnp.maximum(z1_uv, 1.0),
        -10.0,
        10.0,
    )

    def mo_step(_, carry):
        recip_l_curr, v_s_curr = carry
        phi_m, phi_h = phi_m_h(recip_l_curr, z1_uv, z1_tq, z0m, z0h)
        u_star = jnp.maximum(VKMAN * v_s_curr / phi_m, MIN_USTAR)
        b_flux = -VKMAN * u_star * db / phi_h  # Surface buoyancy flux B_0 (m2 s-3)

        # Convective gustiness velocity scale under unstable conditions (b_flux > 0)
        w_star_cubed = jnp.maximum(b_flux * zh, 0.0)
        w_star = safe_pow(w_star_cubed, 1.0 / 3.0)
        v_s_next = safe_sqrt(vshr * vshr + (MO_BETA * w_star) ** 2)
        v_s_next = jnp.maximum(v_s_next, MIN_WIND)

        # Update 1/L = -kappa * B_0 / u_star^3 = kappa^2 * db / (phi_h * u_star^2)
        recip_l_next = -VKMAN * b_flux / (u_star * u_star * u_star)
        recip_l_next = jnp.clip(recip_l_next, -10.0, 10.0)
        return (recip_l_next, v_s_next)

    recip_l_mo, v_s = jax.lax.fori_loop(0, n_its, mo_step, (recip_l_init, v_s_init))

    phi_m, phi_h = phi_m_h(recip_l_mo, z1_uv, z1_tq, z0m, z0h)
    cd = (VKMAN / phi_m) ** 2
    ch = (VKMAN / phi_m) * (VKMAN / phi_h)
    cdv = cd * v_s
    chv = ch * v_s
    u_star = jnp.maximum(VKMAN * v_s / phi_m, MIN_USTAR)
    return cdv, chv, u_star, recip_l_mo


def sf_resist(
    canopy: Array,
    catch: Array,
    chv: Array,
    dq: Array,
    epdt: Array,
    gc: Array,
    snowdepth: Array,
    maskd: Array,
    is_lake: Array,
) -> tuple[Array, Array, Array, Array]:
    """Calculate surface moisture flux resistance factors (``sf_resist_jls.F90``).

    Args:
        canopy: Intercepted canopy water (kg m-2), shape ``(n_tiles,)``.
        catch: Canopy water capacity (kg m-2), shape ``(n_tiles,)``.
        chv: Aerodynamic transfer velocity ``C_H * V`` (m s-1), shape ``(n_tiles,)``.
        dq: Specific humidity jump ``q_air - qstar`` (kg/kg), shape ``(n_tiles,)``.
        epdt: Potential evaporation * timestep (kg m-2), shape ``(n_tiles,)``.
        gc: Surface/stomatal conductance (m s-1), shape ``(n_tiles,)``.
        snowdepth: Snow depth on tiles (m), shape ``(n_tiles,)``.
        maskd: Snow masking depth parameter (m-1), scalar.
        is_lake: Boolean mask for open-water lake tiles, shape ``(n_tiles,)``.

    Returns:
        Tuple ``(fracaero_t, fracaero_s, resfs, resft)``, each shape ``(n_tiles,)``.
    """
    evaporating = dq < 0.0
    f_snow = 1.0 - jnp.exp(-maskd * jnp.maximum(snowdepth, 0.0))

    # Wet canopy aerodynamic fraction (sf_resist_jls.F90 line 179)
    has_catch = catch > 0.0
    epdt_pos = jnp.maximum(epdt, 0.0)
    frac_can = jnp.where(
        has_catch,
        jnp.clip(safe_div(canopy, epdt_pos + catch, fill=0.0), 0.0, 1.0),
        0.0,
    )

    # Combine snow-covered and wet-canopy aerodynamic fractions
    fracaero_evap = 1.0 - (1.0 - f_snow) * (1.0 - frac_can)
    fracaero_evap = jnp.where(is_lake, 1.0, fracaero_evap)

    # Condensation (dq >= 0) faces only aerodynamic resistance (fracaero_t = 1)
    fracaero_t = jnp.where(evaporating, fracaero_evap, 1.0)
    fracaero_t = jnp.clip(fracaero_t, 0.0, 1.0)

    # Frozen/snow sublimation fraction
    fracaero_s = jnp.where(evaporating, f_snow, jnp.where(snowdepth > 0.0, f_snow, 0.0))
    fracaero_s = jnp.clip(fracaero_s, 0.0, fracaero_t)

    # Combined stomatal/soil & aerodynamic resistance factor for dry snow-free fraction
    resfs = safe_div(gc, gc + chv, fill=0.0)
    resfs = jnp.where(is_lake, 1.0, jnp.clip(resfs, 0.0, 1.0))

    resft = fracaero_t + (1.0 - fracaero_t) * resfs
    resft = jnp.clip(resft, 0.0, 1.0)
    return fracaero_t, fracaero_s, resfs, resft


def surface_energy_balance(
    radnet: Array,
    t_air: Array,
    q_air: Array,
    pstar: Array,
    tstar: Array,
    t_sub: Array,
    rhokh: Array,
    fracaero_t: Array,
    fracaero_s: Array,
    resft: Array,
    canhc: Array,
    vfrac: Array,
    emis_surft: Array,
    emis_soil: Array,
    ashtf: Array,
    z0m: Array,
    z0h: Array,
    z1_tq: Array,
    canopy: Array,
    snow_surft: Array,
    timestep: float,
) -> dict[str, Array]:
    """Solve the linearized implicit surface energy balance, snowmelt, and evap partitioning.

    Combines JULES ``sf_flux_mod.F90``, ``jules_land_sf_implicit``, ``sf_melt_jls.F90``,
    and ``sf_evap_jls.F90`` into a closed, energy-conserving differentiable update.

    Returns:
        Dictionary of updated tile variables and fluxes (all shape ``(n_tiles,)``):
        ``tstar_new``, ``dtstar``, ``h_sensible`` (W/m2), ``le_latent`` (W/m2),
        ``fqw`` (kg/m2/s), ``surf_ht_flux`` (W/m2), ``melt_surft`` (kg/m2/s),
        ``ecan_surft`` (kg/m2/s), ``esoil_surft`` (kg/m2/s), ``ei_surft`` (kg/m2/s),
        ``epot`` (kg/m2/s), ``radnet_new`` (W/m2), ``canopy_storage`` (W/m2).
    """
    qstar = qsat(tstar, pstar)
    alpha1 = dqsat_dt(tstar, pstar)

    # Effective latent heat (J kg-1), smoothly weighting condensation vs sublimation
    f_subl = jnp.clip(safe_div(fracaero_s, resft, fill=0.0), 0.0, 1.0)
    lh = LC + LF * f_subl

    # Explicit fluxes before dtstar update (sf_flux_mod.F90 lines 239-249)
    ftl_0 = rhokh * (tstar - t_air - GRCP * (z1_tq + z0m - z0h))
    epot_0 = rhokh * (qstar - q_air)
    fqw_0 = resft * epot_0

    # Canopy-to-soil turbulent & radiative coupling (sf_flux_mod.F90)
    rhokh_can = 0.0  # Radiative-only canopy-soil exchange in standard can_model <= 3
    rad_can_soil_coeff = vfrac * emis_soil * emis_surft * SBCON
    tstar3 = tstar * tstar * tstar

    surf_ht_flux_0 = (
        ((1.0 - vfrac) * ashtf + vfrac * rhokh_can) * (tstar - t_sub)
        + rad_can_soil_coeff * (tstar3 * tstar - jnp.power(t_sub, 4.0))
    )

    # Linearization coefficients for d(LW_up)/dT*, d(G)/dT*, and canopy storage
    dlw_dt = 4.0 * emis_surft * SBCON * tstar3
    dg_dt = (
        4.0 * rad_can_soil_coeff * tstar3
        + vfrac * rhokh_can
        + (1.0 - vfrac) * ashtf
    )
    can_dt = canhc / timestep
    ashtf_prime = dlw_dt + dg_dt + can_dt

    # Solve implicit SEB for dtstar (sf_flux_mod.F90 lines 257-260)
    seb_rhs = radnet - CP * ftl_0 - lh * fqw_0 - surf_ht_flux_0
    seb_denom = rhokh * (CP + lh * alpha1 * resft) + ashtf_prime
    dtstar = safe_div(seb_rhs, seb_denom, fill=0.0)
    # Guard against extreme unphysical jumps on ill-posed inputs
    dtstar = jnp.clip(dtstar, -50.0, 50.0)

    # Updated fluxes after implicit T* adjustment
    tstar_new = tstar + dtstar
    ftl = ftl_0 + rhokh * dtstar
    fqw = fqw_0 + resft * rhokh * alpha1 * dtstar
    epot = epot_0 + rhokh * alpha1 * dtstar
    surf_ht_flux = surf_ht_flux_0 + dg_dt * dtstar
    radnet_new = radnet - dlw_dt * dtstar
    canopy_storage = can_dt * dtstar

    # -----------------------------------------------------------------------
    # Surface snowmelt adjustment (sf_melt_jls.F90)
    # If snow is present and T* > TM, clamp T* toward TM and convert excess
    # energy into snowmelt while updating sensible/latent/ground fluxes.
    # -----------------------------------------------------------------------
    # Initial sublimation estimate
    ei_raw = jnp.where(fqw >= 0.0, f_subl * fqw, f_subl * fqw)
    ei_max = snow_surft / timestep
    ei_init = jnp.where(fqw >= 0.0, jnp.minimum(ei_raw, ei_max), ei_raw)
    snow_avail = jnp.maximum(snow_surft - ei_init * timestep, 0.0)

    can_melt = (snow_avail > 0.0) & (tstar_new > TM)
    # Excess energy rate if T* were cooled back to TM: seb_denom * (tstar_new - TM)
    excess_t = jnp.maximum(tstar_new - TM, 0.0)
    max_melt_rate = snow_avail / timestep
    melt_energy_rate = seb_denom * excess_t
    melt_rate_unclamped = melt_energy_rate / LF
    melt_surft = jnp.where(can_melt, jnp.minimum(melt_rate_unclamped, max_melt_rate), 0.0)

    # Cooling adjustment dtstar_melt <= 0 due to latent heat of fusion LF * melt_surft
    dtstar_melt = -safe_div(LF * melt_surft, seb_denom, fill=0.0)
    tstar_new = tstar_new + dtstar_melt
    dtstar_tot = dtstar + dtstar_melt
    ftl = ftl + rhokh * dtstar_melt
    fqw = fqw + resft * rhokh * alpha1 * dtstar_melt
    surf_ht_flux = surf_ht_flux + dg_dt * dtstar_melt
    radnet_new = radnet_new - dlw_dt * dtstar_melt
    canopy_storage = can_dt * dtstar_tot

    # -----------------------------------------------------------------------
    # Partition total moisture flux fqw into ei, ecan, esoil (sf_evap_jls.F90)
    # -----------------------------------------------------------------------
    # 1. Sublimation (ei) from lying snow (when fqw > 0, limited by remaining snow)
    ei_avail = jnp.maximum(snow_surft / timestep - melt_surft, 0.0)
    ei_surft = jnp.where(
        fqw >= 0.0,
        jnp.minimum(f_subl * fqw, ei_avail),
        jnp.where(snow_surft > 0.0, f_subl * fqw, 0.0),
    )

    # 2. Canopy evaporation (ecan) from intercepted water (limited by canopy / dt)
    f_can_aero = jnp.clip(safe_div(fracaero_t - fracaero_s, resft, fill=0.0), 0.0, 1.0)
    ecan_avail = jnp.maximum(canopy, 0.0) / timestep
    ecan_surft = jnp.where(
        fqw >= 0.0,
        jnp.minimum(f_can_aero * fqw, ecan_avail),
        fqw - ei_surft,  # Dew goes to canopy/surface
    )

    # 3. Remaining positive moisture flux comes from soil evaporation / transpiration
    esoil_surft = jnp.where(
        fqw >= 0.0,
        jnp.maximum(fqw - ei_surft - ecan_surft, 0.0),
        0.0,
    )

    h_sensible = CP * ftl
    le_latent = LC * (ecan_surft + esoil_surft) + (LC + LF) * ei_surft

    return {
        "tstar_new": tstar_new,
        "dtstar": dtstar_tot,
        "h_sensible": h_sensible,
        "le_latent": le_latent,
        "fqw": fqw,
        "surf_ht_flux": surf_ht_flux,
        "melt_surft": melt_surft,
        "ecan_surft": ecan_surft,
        "esoil_surft": esoil_surft,
        "ei_surft": ei_surft,
        "epot": epot,
        "radnet_new": radnet_new,
        "canopy_storage": canopy_storage,
    }
