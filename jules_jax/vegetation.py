"""Vegetation physiology, photosynthesis, stomatal conductance, roots, and canopy heat capacity.

Ported from JULES vn8.3:
- ``src/science/surface/root_frac_jls_mod.F90``
- ``src/science/surface/smc_ext_jls_mod.F90``
- ``src/science/surface/cancap_jls.F90``
- ``src/science/surface/leaf_limits_mod.F90``
- ``src/science/surface/leaf_jls_mod.F90``
- ``src/science/surface/sf_stom_jls_mod.F90``
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from jules_jax.constants import (
    CCONU,
    CONPAR,
    EPCO2,
    EPO2,
    O2_MMR,
    RATIO_CO2_H2O,
    REPSILON,
    RMOL,
    ZERODEGC,
)
from jules_jax.types import JulesConfig, JulesParams
from jules_jax.utils import qsat, safe_div, safe_pow, safe_sqrt

Array = jax.Array


def root_frac(dz: Array, rootd: Array) -> Array:
    """Compute root fraction in each soil layer for every PFT (``root_frac_jls_mod.F90``).

    Uses the standard JULES exponential root profile (``fsmc_mod == 0``):
    ``f_root(p, k) = (exp(-z1_k / rootd_p) - exp(-z2_k / rootd_p)) / (1 - exp(-z_tot / rootd_p))``.

    Args:
        dz: Soil layer thicknesses (m), shape ``(n_soil_layers,)``.
        rootd: Exponential rooting depth per PFT (m), shape ``(n_pft,)``.

    Returns:
        Normalized root fraction matrix of shape ``(n_pft, n_soil_layers)``, rows sum to 1.
    """
    z2 = jnp.cumsum(dz)
    z1 = jnp.concatenate([jnp.zeros((1,), dtype=dz.dtype), z2[:-1]])
    ztot = z2[-1]

    rd = jnp.maximum(rootd[:, None], 1e-4)
    raw = jnp.exp(-z1[None, :] / rd) - jnp.exp(-z2[None, :] / rd)
    ftot = 1.0 - jnp.exp(-ztot / rd)
    return safe_div(raw, ftot, fill=1.0 / dz.shape[0])


def smc_ext(
    f_root: Array,
    sthu: Array,
    sm_sat: Array,
    sm_crit: Array,
    sm_wilt: Array,
) -> tuple[Array, Array]:
    """Compute soil moisture availability factor ``fsmc`` and layer extraction weights ``wt_ext``.

    Matches JULES ``smc_ext_jls_mod.F90`` (``fsmc_mod == 0``, ``fsmc_shape == 0``).

    Args:
        f_root: Root fraction matrix, shape ``(n_pft, n_soil_layers)``.
        sthu: Unfrozen soil moisture as fraction of saturation, shape ``(n_soil_layers,)``.
        sm_sat: Saturated volumetric soil moisture (m3/m3), shape ``(n_soil_layers,)``.
        sm_crit: Critical volumetric soil moisture (m3/m3), shape ``(n_soil_layers,)``.
        sm_wilt: Wilting volumetric soil moisture (m3/m3), shape ``(n_soil_layers,)``.

    Returns:
        Tuple ``(fsmc, wt_ext)`` where:
        - ``fsmc`` has shape ``(n_pft,)`` in ``[0, 1]``.
        - ``wt_ext`` has shape ``(n_pft, n_soil_layers)``, representing the fraction of
          transpiration extracted from each soil layer (rows sum to 1 when ``fsmc > 0``).
    """
    v_layer = sthu * sm_sat
    denom = jnp.maximum(sm_crit - sm_wilt, 1e-6)
    fsmc_l = jnp.clip((v_layer - sm_wilt) / denom, 0.0, 1.0)  # (n_soil_layers,)

    weighted = f_root * fsmc_l[None, :]  # (n_pft, n_soil_layers)
    fsmc = jnp.sum(weighted, axis=-1)  # (n_pft,)
    wt_ext = safe_div(weighted, fsmc[:, None], fill=0.0)
    return fsmc, wt_ext


def cancap(params: JulesParams, config: JulesConfig) -> tuple[Array, Array]:
    """Calculate canopy areal heat capacity ``canhc`` (J K-1 m-2) and cover fraction ``vfrac``.

    Matches JULES ``cancap_jls.F90`` for ``can_model`` in ``{1, 2, 3, 4}``.

    Returns:
        Tuple ``(canhc_pft, vfrac_pft)``, each of shape ``(n_pft,)``.
    """
    pft = params.pft
    surf = params.surface

    if config.can_model == 1:
        zeros = jnp.zeros_like(pft.lai)
        return zeros, zeros

    vfrac = 1.0 - jnp.exp(-pft.kext * pft.lai)

    if config.can_model == 2:
        return jnp.zeros_like(pft.lai), vfrac

    # can_model == 3 or 4: radiative canopy with thermal heat capacity
    lai_bal = safe_pow(
        (pft.a_ws * pft.eta_sl * pft.canht) / jnp.maximum(pft.a_wl, 1e-8),
        1.0 / jnp.maximum(pft.b_wl - 1.0, 1e-4),
    )
    leaf_c = pft.sigl * lai_bal
    wood_c = pft.a_wl * safe_pow(lai_bal, pft.b_wl)
    canhc = surf.hleaf * leaf_c + surf.hwood * wood_c
    return canhc, vfrac


def leaf_limits(
    c3: Array,
    alpha: Array,
    f0: Array,
    dqcrit: Array,
    g1_stomata: Array,
    fwe_c3: Array,
    fwe_c4: Array,
    acr: Array,
    ca: Array,
    ccp: Array,
    dq: Array,
    kc: Array,
    ko: Array,
    oa: Array,
    pstar: Array,
    vcmax: Array,
    stomata_model: str = "jacobs",
) -> tuple[Array, Array, Array, Array, Array]:
    """Compute internal CO2 ``ci`` and Collatz photosynthesis limits ``wcarb, wlite, wexpt``.

    Matches JULES ``leaf_limits_mod.F90``.

    Returns:
        Tuple ``(ci, wcarb, wlite, wexpt, is_open)`` of shape ``(n_pft,)``.
    """
    if stomata_model == "medlyn":
        vpd_factor = 1.0 / (REPSILON * 1.0e3)
        vpd_kpa = jnp.maximum(dq * pstar * vpd_factor, 1e-6)
        ci = ca * g1_stomata / (g1_stomata + safe_sqrt(vpd_kpa))
        dq_ok = jnp.ones_like(dq, dtype=bool)
    else:
        # Jacobs (1994) closure (leaf_limits_mod.F90 line 176)
        dq_frac = jnp.clip(1.0 - dq / jnp.maximum(dqcrit, 1e-6), 0.0, 1.0)
        ci = (ca - ccp) * f0 * dq_frac + ccp
        dq_ok = dq < dqcrit

    # C3 equations (Cox HCTN 24 Eqs. 54-56)
    wcarb_c3 = vcmax * (ci - ccp) / jnp.maximum(ci + kc * (1.0 + oa / ko), 1e-12)
    wlite_c3 = alpha * acr * (ci - ccp) / jnp.maximum(ci + 2.0 * ccp, 1e-12)
    wexpt_c3 = fwe_c3 * vcmax

    # C4 equations (Collatz 1991 / leaf_limits_mod.F90 lines 255-260)
    wcarb_c4 = vcmax
    wlite_c4 = alpha * acr
    wexpt_c4 = fwe_c4 * vcmax * ci / jnp.maximum(pstar, 1.0)

    is_c3 = c3 > 0.5
    wcarb = jnp.maximum(jnp.where(is_c3, wcarb_c3, wcarb_c4), 0.0)
    wlite = jnp.maximum(jnp.where(is_c3, wlite_c3, wlite_c4), 0.0)
    wexpt = jnp.maximum(jnp.where(is_c3, wexpt_c3, wexpt_c4), 0.0)

    is_open = dq_ok & (acr > 0.0)
    return ci, wcarb, wlite, wexpt, is_open


def leaf_photosynthesis(
    wcarb: Array,
    wlite: Array,
    wexpt: Array,
    rd: Array,
    fsmc: Array,
    ca: Array,
    ci: Array,
    tl: Array,
    glmin: Array,
    beta1: Array,
    beta2: Array,
    is_open: Array,
) -> tuple[Array, Array]:
    """Compute Collatz co-limited net leaf photosynthesis ``al`` and H2O conductance ``gl``.

    Matches JULES ``leaf_jls_mod.F90`` with NaN-safe square roots and divisions.

    Returns:
        Tuple ``(al, gl)``:
        - ``al``: Net leaf photosynthesis (mol CO2 m-2 s-1), shape ``(n_pft,)``.
        - ``gl``: Leaf conductance to H2O (m s-1), shape ``(n_pft,)``.
    """
    # Co-limitation 1: wcarb & wlite
    b2_1 = -(wcarb + wlite)
    b3_1 = wcarb * wlite
    disc1 = (b2_1 * b2_1) / (4.0 * beta1 * beta1) - b3_1 / beta1
    wp = -b2_1 / (2.0 * beta1) - safe_sqrt(disc1)

    # Co-limitation 2: wp & wexpt
    b2_2 = -(wp + wexpt)
    b3_2 = wp * wexpt
    disc2 = (b2_2 * b2_2) / (4.0 * beta2 * beta2) - b3_2 / beta2
    wl = -b2_2 / (2.0 * beta2) - safe_sqrt(disc2)

    al_open = (wl - rd) * fsmc
    conv = RMOL * tl
    glco2 = safe_div(al_open * conv, jnp.maximum(ca - ci, 1e-6))
    gl_open = RATIO_CO2_H2O * glco2

    # Stomata close if dark, water-stressed, negative net photosynthesis, or below glmin
    active = is_open & (fsmc > 0.0) & (al_open > 0.0) & (gl_open > glmin)
    al = jnp.where(active, al_open, -rd * fsmc)
    gl = jnp.where(active, gl_open, glmin)
    return al, gl


def sf_stom(
    fsmc: Array,
    ipar: Array,
    pstar: Array,
    q1: Array,
    ra: Array,
    tstar_pft: Array,
    params: JulesParams,
    config: JulesConfig,
) -> dict[str, Array]:
    """Calculate PFT canopy stomatal conductance ``gc`` and carbon fluxes (``sf_stom_jls_mod.F90``).

    Uses the JULES big-leaf canopy scaling (``can_rad_mod == 1``), Collatz C3/C4 leaf
    kinetics, and ``config.stom_n_its`` fixed iterations for canopy humidity deficit ``dqc``.

    Args:
        fsmc: Soil moisture availability factor per PFT, shape ``(n_pft,)``.
        ipar: Incident PAR (W m-2), scalar.
        pstar: Surface pressure (Pa), scalar.
        q1: Specific humidity at lowest atmospheric level (kg/kg), scalar.
        ra: Aerodynamic resistance per PFT (s m-1), shape ``(n_pft,)``.
        tstar_pft: PFT surface skin temperatures (K), shape ``(n_pft,)``.
        params: ``JulesParams`` PyTree.
        config: ``JulesConfig``.

    Returns:
        Dictionary with keys ``gc``, ``gpp``, ``npp``, ``resp_p``, ``resp_l``, ``resp_r``,
        ``resp_w`` (all shape ``(n_pft,)``).
    """
    pft = params.pft
    surf = params.surface

    qs = qsat(tstar_pft, pstar)
    dq_min = 1.0e-4 if config.stomata_model == "medlyn" else 0.0
    dq = jnp.maximum(qs - q1, dq_min)

    # Big-leaf PAR scaling factor (sf_stom_jls_mod.F90 line 752)
    fpar = (1.0 - jnp.exp(-pft.kpar * pft.lai)) / jnp.maximum(pft.kpar, 1e-6)
    apar = (1.0 - pft.omega) * ipar
    acr = apar / CONPAR

    # Partial pressures of CO2 and O2 (Pa)
    ca = (surf.co2_mmr / EPCO2) * pstar
    oa = (O2_MMR / EPO2) * pstar

    # Collatz temperature kinetics (sf_stom_jls_mod.F90 lines 860-874)
    tdegc = tstar_pft - ZERODEGC
    power = 0.1 * (tdegc - 25.0)
    denom_t = (1.0 + jnp.exp(0.3 * (tdegc - pft.tupp))) * (
        1.0 + jnp.exp(0.3 * (pft.tlow - tdegc))
    )
    qtenf = jnp.power(pft.q10_leaf, power)

    tau = 2600.0 * jnp.power(0.57, power)
    ccp = jnp.where(pft.c3 > 0.5, 0.5 * oa / tau, 0.0)
    kc = 30.0 * jnp.power(2.1, power)
    ko = 30000.0 * jnp.power(1.2, power)

    # Maximum carboxylation rate Vcmax & dark respiration Rd (mol CO2 m-2 s-1)
    vmax_25 = pft.neff * pft.nl0
    vcmax = vmax_25 * qtenf / denom_t
    rd = pft.fd * vcmax

    # Fixed-point iteration for canopy-level humidity deficit dqc (iter = 3 in JULES)
    gc_init = jnp.maximum(pft.glmin * fpar, 1e-6)

    def iter_step(_, gc_curr):
        # Canopy humidity deficit accounts for aerodynamic vs stomatal conductance
        dqc = dq * gc_curr / (gc_curr + safe_div(1.0, ra, fill=1e6))
        dqc = jnp.maximum(dqc, dq_min)
        ci, wcarb, wlite, wexpt, is_open = leaf_limits(
            c3=pft.c3,
            alpha=pft.alpha,
            f0=pft.f0,
            dqcrit=pft.dqcrit,
            g1_stomata=pft.g1_stomata,
            fwe_c3=surf.fwe_c3,
            fwe_c4=surf.fwe_c4,
            acr=acr,
            ca=ca,
            ccp=ccp,
            dq=dqc,
            kc=kc,
            ko=ko,
            oa=oa,
            pstar=pstar,
            vcmax=vcmax,
            stomata_model=config.stomata_model,
        )
        _, gl = leaf_photosynthesis(
            wcarb=wcarb,
            wlite=wlite,
            wexpt=wexpt,
            rd=rd,
            fsmc=fsmc,
            ca=ca,
            ci=ci,
            tl=tstar_pft,
            glmin=pft.glmin,
            beta1=surf.beta1,
            beta2=surf.beta2,
            is_open=is_open,
        )
        return jnp.maximum(gl * fpar, pft.glmin)

    gc = jax.lax.fori_loop(0, config.stom_n_its, iter_step, gc_init)

    # Final evaluation at converged gc
    dqc = jnp.maximum(dq * gc / (gc + safe_div(1.0, ra, fill=1e6)), dq_min)
    ci, wcarb, wlite, wexpt, is_open = leaf_limits(
        c3=pft.c3,
        alpha=pft.alpha,
        f0=pft.f0,
        dqcrit=pft.dqcrit,
        g1_stomata=pft.g1_stomata,
        fwe_c3=surf.fwe_c3,
        fwe_c4=surf.fwe_c4,
        acr=acr,
        ca=ca,
        ccp=ccp,
        dq=dqc,
        kc=kc,
        ko=ko,
        oa=oa,
        pstar=pstar,
        vcmax=vcmax,
        stomata_model=config.stomata_model,
    )
    al, gl = leaf_photosynthesis(
        wcarb=wcarb,
        wlite=wlite,
        wexpt=wexpt,
        rd=rd,
        fsmc=fsmc,
        ca=ca,
        ci=ci,
        tl=tstar_pft,
        glmin=pft.glmin,
        beta1=surf.beta1,
        beta2=surf.beta2,
        is_open=is_open,
    )
    gc = jnp.maximum(gl * fpar, pft.glmin)

    # Canopy carbon fluxes (kg C m-2 s-1), following Cox (2001) / sf_stom_jls_mod.F90
    anetc = al * fpar  # mol CO2 m-2 s-1
    rdc = rd * fpar  # mol CO2 m-2 s-1 (unscaled dark respiration)
    rdc_stressed = rdc * fsmc

    gpp = CCONU * (anetc + rdc_stressed)
    resp_l = CCONU * rdc_stressed

    # Root and stem maintenance respiration scaled by N pools relative to leaf N
    lai_bal = safe_pow(
        (pft.a_ws * pft.eta_sl * pft.canht) / jnp.maximum(pft.a_wl, 1e-8),
        1.0 / jnp.maximum(pft.b_wl - 1.0, 1e-4),
    )
    n_leaf = pft.nl0 * pft.sigl * pft.lai
    n_root = pft.nr_nl * pft.nl0 * pft.sigl * lai_bal
    n_stem = pft.ns_nl * pft.nl0 * pft.eta_sl * pft.canht * lai_bal

    resp_r = resp_l * safe_div(n_root, n_leaf, fill=0.0)
    resp_w = resp_l * safe_div(n_stem, n_leaf, fill=0.0)
    resp_pm = resp_l + resp_r + resp_w

    # Growth respiration = r_grow * max(gpp - resp_pm, 0)
    resp_pg = pft.r_grow * jnp.maximum(gpp - resp_pm, 0.0)
    resp_p = resp_pm + resp_pg
    npp = gpp - resp_p

    return {
        "gc": gc,
        "gpp": gpp,
        "npp": npp,
        "resp_p": resp_p,
        "resp_l": resp_l,
        "resp_r": resp_r,
        "resp_w": resp_w,
    }
