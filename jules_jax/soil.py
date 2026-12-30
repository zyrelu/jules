"""Soil hydrology (Richards equation, canopy interception, runoff) and thermodynamics.

Ported from JULES vn8.3:
- ``src/science/soil/hyd_con_ch_mod.F90``
- ``src/science/soil/hyd_con_vg_jls_mod.F90``
- ``src/science/soil/darcy_ch_mod.F90``
- ``src/science/soil/darcy_vg_jls_mod.F90``
- ``src/science/soil/sieve_jls_mod.F90``
- ``src/science/soil/frunoff_jls_mod.F90``
- ``src/science/soil/soil_hyd_jls_mod.F90``
- ``src/science/soil/heat_con_jls_mod.F90``
- ``src/science/soil/soil_htc_jls_mod.F90``
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from jules_jax.constants import (
    DPSIDT,
    GAMMA_T,
    GAMMA_W,
    HCAIR,
    HCAPI,
    HCAPW,
    HCICE,
    HCWAT,
    LF,
    RHO_WATER,
    SNOW_HCON,
    ZERODEGC,
)
from jules_jax.types import JulesConfig, SoilParams
from jules_jax.utils import safe_div, safe_log, safe_pow, solve_tridiagonal

Array = jax.Array


# ---------------------------------------------------------------------------
# Hydraulic conductivity: Clapp-Hornberger & van Genuchten
# ---------------------------------------------------------------------------
def hyd_con_ch(b: Array, ks: Array, thetak: Array) -> tuple[Array, Array]:
    """Brooks-Corey / Clapp-Hornberger hydraulic conductivity (``hyd_con_ch_mod.F90``).

    Args:
        b: Brooks-Corey exponent (-).
        ks: Saturated hydraulic conductivity (kg m-2 s-1).
        thetak: Fractional saturation of unfrozen water (-).

    Returns:
        Tuple ``(k, dk_dthk)`` in kg m-2 s-1.
    """
    small = 1e-12
    in_range = (thetak >= small) & (thetak < 1.0)
    th_safe = jnp.where(in_range, thetak, 0.5)

    k_mid = ks * jnp.power(th_safe, 2.0 * b + 3.0)
    dk_mid = (2.0 * b + 3.0) * ks * jnp.power(th_safe, 2.0 * b + 2.0)

    k = jnp.where(thetak < small, 0.0, jnp.where(thetak >= 1.0, ks, k_mid))
    dk_dthk = jnp.where(in_range, dk_mid, 0.0)
    return k, dk_dthk


def hyd_con_vg(b: Array, ks: Array, thetak: Array) -> tuple[Array, Array]:
    """Mualem / van Genuchten hydraulic conductivity (``hyd_con_vg_jls_mod.F90``).

    Uses piecewise-linear continuation for ``thetak < 0.05`` and ``thetak > 0.95``,
    matching JULES exactly.

    Returns:
        Tuple ``(k, dk_dthk)`` in kg m-2 s-1.
    """
    l_wag = 0.5
    theta_min = 0.05
    theta_max = 0.95

    sdum = jnp.clip(thetak, theta_min, theta_max)
    bracket = 1.0 - jnp.power(sdum, b + 1.0)
    kred = ks * jnp.power(sdum, l_wag)
    inv_bp1 = 1.0 / (b + 1.0)
    term = 1.0 - jnp.power(bracket, inv_bp1)
    k_base = kred * term * term

    # Middle analytic derivative
    dbr_dthk = -(b + 1.0) * jnp.power(sdum, b)
    dk_mid = (
        l_wag * k_base / sdum
        - 2.0 * kred * inv_bp1 * term * jnp.power(bracket, -b * inv_bp1) * dbr_dthk
    )

    # Low piecewise linear (0 <= thetak < theta_min)
    dk_low = k_base / theta_min
    k_low = k_base + dk_low * (jnp.maximum(thetak, 0.0) - theta_min)

    # High piecewise linear (theta_max < thetak <= 1.0)
    dk_high = (ks - k_base) / (1.0 - theta_max)
    k_high = k_base + dk_high * (jnp.minimum(thetak, 1.0) - theta_max)

    k = jnp.where(thetak < theta_min, k_low, jnp.where(thetak > theta_max, k_high, k_base))
    dk = jnp.where(thetak < theta_min, dk_low, jnp.where(thetak > theta_max, dk_high, dk_mid))

    oob = (thetak > 1.0) | (thetak < 0.0)
    k = jnp.where(oob, jnp.clip(k, 0.0, ks), k)
    dk = jnp.where(oob, 0.0, dk)
    return k, dk


# ---------------------------------------------------------------------------
# Darcian inter-layer vertical water flux
# ---------------------------------------------------------------------------
def darcy_ch(
    dz1: Array,
    dz2: Array,
    b1: Array,
    b2: Array,
    ks: Array,
    sathh1: Array,
    sathh2: Array,
    sthu1: Array,
    sthu2: Array,
) -> tuple[Array, Array, Array]:
    """Darcian vertical water flux between adjacent soil layers (Clapp-Hornberger)."""
    def _psi_ch(theta, sathh, b):
        dry = theta <= 0.01
        th_s = jnp.where(dry, 0.01, theta)
        psi = sathh / jnp.power(th_s, b)
        dpsi = jnp.where(dry, 0.0, -b * psi / th_s)
        return psi, dpsi

    psi1, dpsi1 = _psi_ch(sthu1, sathh1, b1)
    psi2, dpsi2 = _psi_ch(sthu2, sathh2, b2)

    dz_sum = dz1 + dz2
    thetak = (dz2 * sthu1 + dz1 * sthu2) / dz_sum
    dthk_dth1 = dz2 / dz_sum
    dthk_dth2 = dz1 / dz_sum

    k, dk_dthk = hyd_con_ch(b1, ks, thetak)
    pd = 2.0 * (psi2 - psi1) / dz_sum + 1.0
    wflux = k * pd

    dwflux_1 = dk_dthk * dthk_dth1 * pd - 2.0 * k * dpsi1 / dz_sum
    dwflux_2 = dk_dthk * dthk_dth2 * pd + 2.0 * k * dpsi2 / dz_sum
    return wflux, dwflux_1, dwflux_2


def darcy_vg(
    dz1: Array,
    dz2: Array,
    b1: Array,
    b2: Array,
    ks: Array,
    sathh1: Array,
    sathh2: Array,
    sthu1: Array,
    sthu2: Array,
) -> tuple[Array, Array, Array]:
    """Darcian vertical water flux between adjacent soil layers (van Genuchten)."""
    theta_min = 0.05
    theta_max = 0.95

    def _psi_vg(theta, sathh, b):
        sdum = jnp.clip(theta, theta_min, theta_max)
        bracket = jnp.power(sdum, -b - 1.0) - 1.0
        psi_base = sathh * jnp.power(bracket, b / (b + 1.0))

        dbr_dth = (-b - 1.0) * jnp.power(sdum, -b - 2.0)
        dpsi_mid = (
            sathh * (b / (b + 1.0)) * jnp.power(bracket, -1.0 / (b + 1.0)) * dbr_dth
        )

        # High branch (theta > theta_max)
        dpsi_hi = -psi_base / (1.0 - theta_max)
        psi_hi = psi_base + dpsi_hi * (jnp.minimum(theta, 1.0) - theta_max)

        # Low branch (theta < theta_min)
        psi_lo = psi_base + dpsi_mid * (jnp.maximum(theta, 0.0) - theta_min)

        psi = jnp.where(theta > theta_max, psi_hi, jnp.where(theta < theta_min, psi_lo, psi_base))
        dpsi = jnp.where(theta > theta_max, dpsi_hi, dpsi_mid)

        oob = (theta > 1.0) | (theta < 0.0)
        psi = jnp.where(oob, jnp.maximum(psi, 0.0), psi)
        dpsi = jnp.where(oob, 0.0, dpsi)
        return psi, dpsi

    psi1, dpsi1 = _psi_vg(sthu1, sathh1, b1)
    psi2, dpsi2 = _psi_vg(sthu2, sathh2, b2)

    dz_sum = dz1 + dz2
    thetak = (dz2 * sthu1 + dz1 * sthu2) / dz_sum
    bk = (dz2 * b1 + dz1 * b2) / dz_sum
    dthk_dth1 = dz2 / dz_sum
    dthk_dth2 = dz1 / dz_sum

    k, dk_dthk = hyd_con_vg(bk, ks, thetak)
    pd = 2.0 * (psi2 - psi1) / dz_sum + 1.0
    wflux = k * pd

    dwflux_1 = dk_dthk * dthk_dth1 * pd - 2.0 * k * dpsi1 / dz_sum
    dwflux_2 = dk_dthk * dthk_dth2 * pd + 2.0 * k * dpsi2 / dz_sum
    return wflux, dwflux_1, dwflux_2


# ---------------------------------------------------------------------------
# Canopy interception (sieve) and surface runoff (frunoff)
# ---------------------------------------------------------------------------
def sieve(
    can_cpy: Array,
    can_wcnt: Array,
    rain: Array,
    area: Array,
    timestep: float,
) -> tuple[Array, Array]:
    """Calculate canopy water interception and throughfall (``sieve_jls_mod.F90``).

    Args:
        can_cpy: Canopy water capacity per tile (kg m-2), shape ``(n_tiles,)``.
        can_wcnt: Current canopy water content per tile (kg m-2), shape ``(n_tiles,)``.
        rain: Rainfall rate (kg m-2 s-1), scalar or shape ``(n_tiles,)``.
        area: Fractional precipitation area (1.0 for large-scale, ``confrac`` for convective).
        timestep: Timestep length (s).

    Returns:
        Tuple ``(can_wcnt_new, tfall)`` where ``tfall`` is throughfall rate (kg m-2 s-1).
    """
    smallp = 1e-12
    active = (can_cpy > 0.0) & (rain > smallp)
    rain_safe = jnp.where(active, rain, 1.0)
    cpy_safe = jnp.where(active, can_cpy, 1.0)

    exponent = jnp.clip(area * cpy_safe / (rain_safe * timestep), 0.0, 700.0)
    aexp = jnp.exp(-exponent)
    can_ratio = jnp.minimum(can_wcnt / cpy_safe, 1.0)
    tfall_active = rain_safe * ((1.0 - can_ratio) * aexp + can_ratio)

    tfall = jnp.where(active, tfall_active, rain)
    can_wcnt_new = jnp.maximum(can_wcnt + (rain - tfall) * timestep, 0.0)
    return can_wcnt_new, tfall


def frunoff(
    can_cpy: Array,
    can_wcnt: Array,
    infil: Array,
    rain: Array,
    area: Array,
    timestep: float,
) -> Array:
    """Calculate infiltration-excess surface runoff rate per tile (``frunoff_jls_mod.F90``).

    Args:
        can_cpy: Canopy water capacity per tile (kg m-2), shape ``(n_tiles,)``.
        can_wcnt: Canopy water content before ``sieve`` (kg m-2), shape ``(n_tiles,)``.
        infil: Tile maximum infiltration rate (kg m-2 s-1), shape ``(n_tiles,)``.
        rain: Water arrival rate (rain + snowmelt) (kg m-2 s-1), shape ``(n_tiles,)``.
        area: Fractional precipitation area (-).
        timestep: Timestep length (s).

    Returns:
        Surface runoff rate per tile (kg m-2 s-1), shape ``(n_tiles,)``.
    """
    smallp = 1e-12
    has_rain = rain > smallp
    rain_s = jnp.where(has_rain, rain, 1.0)

    # Branch A: infil * dt <= can_wcnt and can_cpy > 0
    branch_a = (infil * timestep <= can_wcnt) & (can_cpy > 0.0)
    cpy_s = jnp.where(can_cpy > 0.0, can_cpy, 1.0)
    wcnt_pos = can_wcnt > smallp
    wcnt_s = jnp.where(wcnt_pos, can_wcnt, 1.0)

    aexp = area * cpy_s / rain_s
    aexp1 = jnp.where(wcnt_pos, jnp.exp(-jnp.clip(aexp * infil / wcnt_s, 0.0, 700.0)), 0.0)
    aexp2 = jnp.exp(-jnp.clip(aexp / timestep, 0.0, 700.0))
    can_ratio = jnp.minimum(can_wcnt / cpy_s, 1.0)
    roff_a = rain_s * (can_ratio * aexp1 + (1.0 - can_ratio) * aexp2)

    # Branch B: infil * dt > can_wcnt or can_cpy <= 0
    cm = jnp.maximum((can_cpy - can_wcnt) / timestep, 0.0)
    aexp_b = jnp.exp(-jnp.clip(area * (infil + cm) / rain_s, 0.0, 700.0))
    roff_b = rain_s * aexp_b

    runoff = jnp.where(has_rain, jnp.where(branch_a, roff_a, roff_b), 0.0)
    return jnp.clip(runoff, 0.0, rain)


# ---------------------------------------------------------------------------
# Soil hydrology: 1D implicit Richards equation (soil_hyd_jls_mod.F90)
# ---------------------------------------------------------------------------
def soil_hyd(
    smcl: Array,
    sthu: Array,
    sthf: Array,
    fw: Array,
    ext: Array,
    soil: SoilParams,
    config: JulesConfig,
) -> dict[str, Array]:
    """Advance soil moisture one timestep via JULES implicit Richards equation.

    Matches ``soil_hyd_jls_mod.F90``: computes inter-layer Darcian fluxes and free
    drainage at the column base, solves the implicit tridiagonal system for ``dsthu``,
    and updates ``smcl`` and ``sthu`` while conserving water mass exactly.

    Args:
        smcl: Total soil moisture per layer (kg m-2), shape ``(n_soil_layers,)``.
        sthu: Unfrozen soil moisture fraction (-), shape ``(n_soil_layers,)``.
        sthf: Frozen soil moisture fraction (-), shape ``(n_soil_layers,)``.
        fw: Net infiltration rate at soil surface (kg m-2 s-1), scalar.
        ext: Root water extraction / soil evaporation rate per layer (kg m-2 s-1),
            shape ``(n_soil_layers,)``.
        soil: ``SoilParams`` PyTree.
        config: ``JulesConfig``.

    Returns:
        Dictionary with ``smcl``, ``sthu``, ``w_flux`` (shape ``n_soil_layers + 1``),
        ``sub_surf_roff`` (bottom drainage, kg m-2 s-1), and ``surf_roff_excess`` (kg m-2 s-1).
    """
    dt = config.timestep
    nshyd = config.n_soil_layers
    dz = soil.dz
    smclsat = RHO_WATER * dz * soil.sm_sat

    # Bottom free drainage boundary condition (layer nshyd -> deep)
    if config.l_vg_soil:
        w_bot, dw_bot_1 = hyd_con_vg(soil.b[-1], soil.satcon[-1], sthu[-1])
        darcy_fn = darcy_vg
    else:
        w_bot, dw_bot_1 = hyd_con_ch(soil.b[-1], soil.satcon[-1], sthu[-1])
        darcy_fn = darcy_ch

    # Inter-layer Darcian fluxes for interfaces 1 .. nshyd-1
    if nshyd > 1:
        w_int, dw_int_1, dw_int_2 = jax.vmap(darcy_fn)(
            dz[:-1],
            dz[1:],
            soil.b[:-1],
            soil.b[1:],
            soil.satcon[:-1],
            soil.sathh[:-1],
            soil.sathh[1:],
            sthu[:-1],
            sthu[1:],
        )
        w_flux_exp = jnp.concatenate([fw[None], w_int, w_bot[None]])
        dwflux_1 = jnp.concatenate([dw_int_1, dw_bot_1[None]])
        dwflux_2 = jnp.concatenate([dw_int_2, jnp.zeros((1,), dtype=smcl.dtype)])
    else:
        w_flux_exp = jnp.array([fw, w_bot])
        dwflux_1 = jnp.array([dw_bot_1])
        dwflux_2 = jnp.array([0.0])

    # Explicit moisture increments (kg m-2)
    dsmcl_exp = (w_flux_exp[:-1] - w_flux_exp[1:] - ext) * dt

    # Build tridiagonal matrix for implicit update dsthu (soil_hyd_jls_mod.F90 lines 322-340)
    gamcon = GAMMA_W * dt / smclsat
    if nshyd > 1:
        a = jnp.concatenate([jnp.zeros((1,), dtype=smcl.dtype), -gamcon[1:] * dwflux_1[:-1]])
        b_diag = jnp.concatenate([
            (1.0 + gamcon[0] * dwflux_1[0])[None],
            1.0 - gamcon[1:] * (dwflux_2[:-1] - dwflux_1[1:]),
        ])
        c = gamcon * dwflux_2
    else:
        a = jnp.zeros((1,), dtype=smcl.dtype)
        b_diag = 1.0 + gamcon * dwflux_1
        c = jnp.zeros((1,), dtype=smcl.dtype)

    d_rhs = dsmcl_exp / smclsat

    # Box limits: sthu_new >= 0 and smcl_new <= smclsat
    dsthumin = -sthu
    dsthumax = jnp.maximum(1.0 - smcl / smclsat, 0.0)

    dsthu = solve_tridiagonal(a, b_diag, c, d_rhs, x_min=dsthumin, x_max=dsthumax)
    dsmcl = dsthu * smclsat

    # Push any remaining supersaturation downward (l_soil_sat_down) or upward, conserving mass
    if config.l_soil_sat_down:
        def sat_down_step(carry_excess, idx):
            smcl_i = smcl[idx]
            dsmcl_i = dsmcl[idx] + carry_excess
            sat_i = smclsat[idx]
            frozen_i = sthf[idx] * sat_i
            new_smcl_i = smcl_i + dsmcl_i
            # Cap at saturation and floor at frozen moisture
            excess_hi = jnp.maximum(new_smcl_i - sat_i, 0.0)
            deficit_lo = jnp.maximum(frozen_i - new_smcl_i, 0.0)
            smcl_clamped = jnp.clip(new_smcl_i, frozen_i, sat_i)
            return excess_hi - deficit_lo, smcl_clamped

        excess_out, smcl_new = jax.lax.scan(
            sat_down_step, jnp.asarray(0.0, dtype=smcl.dtype), jnp.arange(nshyd)
        )
        surf_roff_excess = jnp.asarray(0.0, dtype=smcl.dtype)
    else:
        def sat_up_step(carry_excess, idx):
            smcl_i = smcl[idx]
            dsmcl_i = dsmcl[idx] + carry_excess
            sat_i = smclsat[idx]
            frozen_i = sthf[idx] * sat_i
            new_smcl_i = smcl_i + dsmcl_i
            excess_hi = jnp.maximum(new_smcl_i - sat_i, 0.0)
            deficit_lo = jnp.maximum(frozen_i - new_smcl_i, 0.0)
            smcl_clamped = jnp.clip(new_smcl_i, frozen_i, sat_i)
            return excess_hi - deficit_lo, smcl_clamped

        excess_top, smcl_rev = jax.lax.scan(
            sat_up_step,
            jnp.asarray(0.0, dtype=smcl.dtype),
            jnp.arange(nshyd - 1, -1, -1),
        )
        smcl_new = smcl_rev[::-1]
        surf_roff_excess = jnp.maximum(excess_top / dt, 0.0)
        excess_out = jnp.minimum(excess_top, 0.0)

    # Diagnose exact conservative vertical fluxes from storage changes
    dsmcl_final = smcl_new - smcl
    # Starting from top flux fw - surf_roff_excess, march down to get exact drainage
    w0 = fw - surf_roff_excess

    def flux_step(w_above, inputs):
        ext_i, dsmcl_i = inputs
        w_below = w_above - ext_i - dsmcl_i / dt
        return w_below, w_below

    _, w_below_all = jax.lax.scan(flux_step, w0, (ext, dsmcl_final))
    w_flux_new = jnp.concatenate([w0[None], w_below_all])
    sub_surf_roff = w_flux_new[-1]

    # Update unfrozen moisture fraction
    smclf = sthf * smclsat
    smclu_new = jnp.maximum(smcl_new - smclf, 0.0)
    sthu_new = smclu_new / smclsat

    return {
        "smcl": smcl_new,
        "sthu": sthu_new,
        "w_flux": w_flux_new,
        "sub_surf_roff": sub_surf_roff,
        "surf_roff_excess": surf_roff_excess,
    }


# ---------------------------------------------------------------------------
# Soil thermal conductivity (heat_con_jls_mod.F90)
# ---------------------------------------------------------------------------
def heat_con(
    hcon: Array,
    sthu: Array,
    sthf: Array,
    v_sat: Array,
    method: int = 2,
) -> Array:
    """Calculate soil thermal conductivity including liquid water and ice (W m-1 K-1).

    Supports all three JULES ``soilhc_method`` options verbatim from ``heat_con_jls_mod.F90``:
    - 1: Cox et al. (1999)
    - 2: Simplified Johansen (1975) / Dharssi (2008)
    - 3: Chadburn et al. (2015) (organic soils)
    """
    sth = jnp.maximum(sthu + sthf, 0.0)
    is_soil = v_sat > 0.0

    # Frozen & unfrozen fractions at saturation
    has_ice = sthf > 0.0
    thice = jnp.where(has_ice, v_sat * safe_div(sthf, sth, fill=0.0), 0.0)

    if method == 1:
        has_wat = sthu > 0.0
        thwat = jnp.where(has_wat, v_sat * safe_div(sthu, sth, fill=0.0), 0.0)
        hcsat = (
            hcon
            * jnp.power(HCWAT, thwat)
            * jnp.power(HCICE, thice)
            / jnp.power(HCAIR, v_sat)
        )
        hcons_soil = (hcsat - hcon) * sth + hcon
    elif method == 2:
        thwat = v_sat - thice
        hcsat_raw = 1.58 + 12.4 * (hcon - 0.25)
        hcsat_clamped = jnp.clip(hcsat_raw, 1.58, 2.20)
        hcsat = (
            hcsat_clamped
            * jnp.power(HCWAT, thwat)
            * jnp.power(HCICE, thice)
            / jnp.power(HCWAT, v_sat)
        )
        ke = jnp.where(sth <= 0.1, 0.0, 1.0 + jnp.log10(jnp.maximum(sth, 0.1)))
        hcons_soil = (hcsat - hcon) * ke + hcon
    else:
        # method == 3: Chadburn et al. (2015)
        thwat = v_sat - thice
        log_hcon = safe_log(hcon)
        hcsat_raw = safe_div(1.0 - 0.0134 * log_hcon, -0.745 - log_hcon, fill=1.0)
        hcsat_clamped = jnp.clip(hcsat_raw, 0.5, 2.20)
        hcsat = (
            hcsat_clamped
            * jnp.power(HCWAT, thwat)
            * jnp.power(HCICE, thice)
            / jnp.power(HCWAT, v_sat)
        )
        ke = jnp.where(sth <= 0.1, 0.0, 1.0 + jnp.log10(jnp.maximum(sth, 0.1)))
        hcons_soil = (hcsat - hcon) * ke + hcon

    return jnp.where(is_soil, hcons_soil, SNOW_HCON)


# ---------------------------------------------------------------------------
# Soil thermodynamics & freeze-thaw phase change (soil_htc_jls_mod.F90)
# ---------------------------------------------------------------------------
def soil_htc(
    t_soil: Array,
    smcl: Array,
    sthu: Array,
    sthf: Array,
    surf_ht_flux: Array,
    w_flux: Array,
    snowdepth_gb: Array,
    soil: SoilParams,
    config: JulesConfig,
) -> dict[str, Array]:
    """Update soil temperatures and frozen/unfrozen water contents (``soil_htc_jls_mod.F90``).

    Solves coupled 1D heat diffusion, heat advection by vertical water flux, and
    soil water freeze-thaw phase change using JULES's iterative implicit tridiagonal
    scheme with fixed ``config.soil_htc_n_its`` iterations (default 3).

    Args:
        t_soil: Soil temperatures (K), shape ``(n_soil_layers,)``.
        smcl: Total soil moisture per layer (kg m-2), shape ``(n_soil_layers,)``.
        sthu: Unfrozen soil moisture fraction (-), shape ``(n_soil_layers,)``.
        sthf: Frozen soil moisture fraction (-), shape ``(n_soil_layers,)``.
        surf_ht_flux: Net downward ground heat flux at soil surface (W m-2), scalar.
        w_flux: Vertical water fluxes at layer boundaries (kg m-2 s-1),
            shape ``(n_soil_layers + 1,)``.
        snowdepth_gb: Gridbox mean zero-layer snow depth for insulation (m), scalar.
        soil: ``SoilParams`` PyTree.
        config: ``JulesConfig``.

    Returns:
        Dictionary with updated ``t_soil``, ``sthu``, ``sthf``, and ``hcons_top``.
    """
    dt = config.timestep
    nshyd = config.n_soil_layers
    dz = soil.dz
    smclsat = RHO_WATER * dz * soil.sm_sat

    tsl_init = t_soil - ZERODEGC  # Temperatures in deg C
    smclf_init = smclsat * sthf
    smclu_init = jnp.maximum(smcl - smclf_init, 0.0)

    # Inter-layer thermal conductivities hc[0 .. nshyd-2]
    if nshyd > 1:
        dz_sum = dz[:-1] + dz[1:]
        smcfu_int = (dz[1:] * sthu[:-1] + dz[:-1] * sthu[1:]) / dz_sum
        smcff_int = (dz[1:] * sthf[:-1] + dz[:-1] * sthf[1:]) / dz_sum
        hc_int = heat_con(
            soil.hcon[:-1], smcfu_int, smcff_int, soil.sm_sat[:-1], method=config.soilhc_method
        )
    else:
        hc_int = jnp.zeros((0,), dtype=t_soil.dtype)

    hcons_top = heat_con(
        soil.hcon[0], sthu[0], sthf[0], soil.sm_sat[0], method=config.soilhc_method
    )

    # Snow insulation factor sifact on flux between layer 0 and layer 1 (zero-layer snow)
    if nshyd > 1 and config.n_snow_layers == 0:
        sn = jnp.maximum(snowdepth_gb, 0.0)
        sifact = jnp.where(
            sn <= 0.5 * dz[0],
            1.0 / (1.0 + 2.0 * sn / (dz[0] + dz[1])),
            (dz[0] + dz[1]) / (hc_int[0] * (2.0 * sn - dz[0]) / SNOW_HCON + 2.0 * dz[0] + dz[1]),
        )
        hc_eff = hc_int.at[0].multiply(sifact)
    else:
        hc_eff = hc_int

    # Explicit diffusive fluxes h_flux[0 .. nshyd] and their temperature derivatives
    if nshyd > 1:
        dz_sum = dz[:-1] + dz[1:]
        cond_int = 2.0 * hc_eff / dz_sum
        h_flux_int = -cond_int * (tsl_init[1:] - tsl_init[:-1])
        h_flux = jnp.concatenate([
            surf_ht_flux[None],
            h_flux_int,
            jnp.zeros((1,), dtype=t_soil.dtype),
        ])
        dhflux_1 = jnp.concatenate([
            jnp.zeros((1,), dtype=t_soil.dtype),
            cond_int,
            jnp.zeros((1,), dtype=t_soil.dtype),
        ])
        dhflux_2 = jnp.concatenate([
            jnp.zeros((1,), dtype=t_soil.dtype),
            -cond_int,
            jnp.zeros((1,), dtype=t_soil.dtype),
        ])
    else:
        h_flux = jnp.array([surf_ht_flux, 0.0])
        dhflux_1 = jnp.zeros((2,), dtype=t_soil.dtype)
        dhflux_2 = jnp.zeros((2,), dtype=t_soil.dtype)

    # Heat advection by vertical water flux (soil_htc_jls_mod.F90 lines 425-460)
    tsl0_in = tsl_init[0]
    if nshyd > 1:
        # Incoming water at surface assumed at tsl[0]
        hadv_0 = HCAPW * dz[0] * (
            w_flux[0] * (tsl0_in - tsl_init[0]) / dz[0]
            + w_flux[1] * (tsl_init[0] - tsl_init[1]) / (dz[0] + dz[1])
        )
        dhadv0_0 = jnp.asarray(0.0, dtype=t_soil.dtype)
        dhadv1_0 = HCAPW * dz[0] * (-w_flux[0] / dz[0] + w_flux[1] / (dz[0] + dz[1]))
        dhadv2_0 = -HCAPW * dz[0] * w_flux[1] / (dz[0] + dz[1])

        hadv_bot = HCAPW * dz[-1] * (
            w_flux[-2] * (tsl_init[-2] - tsl_init[-1]) / (dz[-1] + dz[-2])
        )
        dhadv0_bot = HCAPW * dz[-1] * w_flux[-2] / (dz[-1] + dz[-2])
        dhadv1_bot = -dhadv0_bot
        dhadv2_bot = jnp.asarray(0.0, dtype=t_soil.dtype)

        if nshyd > 2:
            w_above = w_flux[1:-2]
            w_below = w_flux[2:-1]
            dz_mid = dz[1:-1]
            dz_up = dz_mid + dz[:-2]
            dz_dn = dz_mid + dz[2:]
            hadv_mid = HCAPW * dz_mid * (
                w_above * (tsl_init[:-2] - tsl_init[1:-1]) / dz_up
                + w_below * (tsl_init[1:-1] - tsl_init[2:]) / dz_dn
            )
            dhadv0_mid = HCAPW * dz_mid * w_above / dz_up
            dhadv1_mid = HCAPW * dz_mid * (-w_above / dz_up + w_below / dz_dn)
            dhadv2_mid = -HCAPW * dz_mid * w_below / dz_dn

            hadv = jnp.concatenate([hadv_0[None], hadv_mid, hadv_bot[None]])
            dhadv0 = jnp.concatenate([dhadv0_0[None], dhadv0_mid, dhadv0_bot[None]])
            dhadv1 = jnp.concatenate([dhadv1_0[None], dhadv1_mid, dhadv1_bot[None]])
            dhadv2 = jnp.concatenate([dhadv2_0[None], dhadv2_mid, dhadv2_bot[None]])
        else:
            hadv = jnp.array([hadv_0, hadv_bot])
            dhadv0 = jnp.array([dhadv0_0, dhadv0_bot])
            dhadv1 = jnp.array([dhadv1_0, dhadv1_bot])
            dhadv2 = jnp.array([dhadv2_0, dhadv2_bot])
    else:
        hadv = jnp.zeros((1,), dtype=t_soil.dtype)
        dhadv0 = jnp.zeros((1,), dtype=t_soil.dtype)
        dhadv1 = jnp.zeros((1,), dtype=t_soil.dtype)
        dhadv2 = jnp.zeros((1,), dtype=t_soil.dtype)

    # Freezing-point depression T_max (deg C) above which all soil moisture is unfrozen
    has_water = (soil.sm_sat > 0.0) & (smcl > 1e-12)
    frac_sat = jnp.where(has_water, jnp.clip(smcl / smclsat, 1e-6, 1.0), 1.0)
    work1 = jnp.power(frac_sat, soil.b)
    tmax_raw = -soil.sathh / (DPSIDT * jnp.maximum(work1, 1e-12))
    tmax = jnp.where(has_water, jnp.maximum(tmax_raw, -ZERODEGC), -ZERODEGC)

    dhsl_init = dt * (h_flux[:-1] - h_flux[1:] + hadv)

    def htc_iter(_, carry):
        tsl, smclu, smclf, dhsl = carry
        tsl0 = tsl
        smclu0 = smclu
        smclf0 = smclf

        unfrozen = (tsl > tmax) | ((tsl >= tmax - 1e-12) & (dhsl >= 0.0))

        # Safe negative temperature for phase-change derivative d(theta_u)/dT
        neg_t = jnp.where(unfrozen, 1.0, jnp.maximum(-DPSIDT * tsl / soil.sathh, 1e-6))
        dthu_frozen = (
            DPSIDT
            * smclsat
            / (soil.b * soil.sathh * RHO_WATER * dz)
            * jnp.power(neg_t, -1.0 / soil.b - 1.0)
        )
        dthu = jnp.where(unfrozen, 0.0, dthu_frozen)

        dtslmin = jnp.where(unfrozen, tmax - tsl, -ZERODEGC - tsl)
        dtslmax = jnp.where(unfrozen, 1.0e4 - tsl, tmax - tsl)

        # Effective volumetric heat capacity including latent heat of phase change
        hcapt = (
            soil.hcap
            + (HCAPW - HCAPI) * smclu / dz
            + HCAPI * smcl / dz
            + RHO_WATER * dthu * ((HCAPW - HCAPI) * tsl + LF)
        )
        hcapt = jnp.maximum(hcapt, 1.0)

        gamcon = GAMMA_T * dt / (hcapt * dz)
        a_mat = -gamcon * (dhflux_1[:-1] + dhadv0)
        b_mat = 1.0 - gamcon * (dhflux_2[:-1] - dhflux_1[1:] + dhadv1)
        c_mat = gamcon * (dhflux_2[1:] + dhadv2)
        d_mat = dhsl / (hcapt * dz)

        dtsl = solve_tridiagonal(a_mat, b_mat, c_mat, d_mat, x_min=dtslmin, x_max=dtslmax)

        # Update implicit residual dhsl (soil_htc_jls_mod.F90 lines 608-624)
        if nshyd > 1:
            dtsl_prev = jnp.concatenate([jnp.zeros((1,), dtype=tsl.dtype), dtsl[:-1]])
            dtsl_next = jnp.concatenate([dtsl[1:], jnp.zeros((1,), dtype=tsl.dtype)])
        else:
            dtsl_prev = jnp.zeros_like(dtsl)
            dtsl_next = jnp.zeros_like(dtsl)

        dhsl_imp = dhsl - dz * hcapt * (
            a_mat * dtsl_prev + (b_mat - 1.0) * dtsl + c_mat * dtsl_next
        )

        tsl_new = tsl + dtsl

        # Diagnose unfrozen & frozen water contents at tsl_new
        is_above = tsl_new >= tmax
        neg_t_new = jnp.where(is_above, 1.0, jnp.maximum(-DPSIDT * tsl_new / soil.sathh, 1e-6))
        smclu_frz = smclsat * jnp.power(neg_t_new, -1.0 / soil.b)
        smclu_new = jnp.where(is_above, smcl, jnp.clip(smclu_frz, 0.0, smcl))
        smclf_new = smcl - smclu_new

        # Energy conservation residual for next iteration (soil_htc_jls_mod.F90 lines 665-668)
        dsmclf = smclf_new - smclf0
        dhsl_next = (
            dhsl_imp
            - (soil.hcap * dz + HCAPW * smclu0 + HCAPI * smclf0) * dtsl
            - dsmclf * ((HCAPI - HCAPW) * tsl0 - LF)
        )
        return (tsl_new, smclu_new, smclf_new, dhsl_next)

    tsl_final, smclu_final, smclf_final, _ = jax.lax.fori_loop(
        0, config.soil_htc_n_its, htc_iter, (tsl_init, smclu_init, smclf_init, dhsl_init)
    )

    t_soil_new = tsl_final + ZERODEGC
    sthu_new = safe_div(smclu_final, smclsat, fill=0.0)
    sthf_new = safe_div(smclf_final, smclsat, fill=0.0)

    return {
        "t_soil": t_soil_new,
        "sthu": sthu_new,
        "sthf": sthf_new,
        "hcons_top": hcons_top,
    }
