"""Coupled JULES-JAX standalone land-surface model driver.

Implements the exact 4-stage standalone JULES timestep sequence from
``src/control/standalone/standalone_control_mod.F90``:
1. Radiation (albedo, net SW/LW, PAR)
2. Surface explicit (roughness, Monin-Obukhov transfer, photosynthesis/stomatal conductance, resistance)
3. Surface implicit (linearized implicit surface energy balance, snowmelt, evap partitioning)
4. Extra (snowpack dynamics, canopy interception, surface runoff, soil Richards hydrology, soil thermodynamics)

Provides ``default_config``, ``default_params``, ``default_state``, ``step``,
``simulate`` (via ``jax.lax.scan``), and ``make_synthetic_forcing``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from jules_jax.constants import (
    BETA1_DEFAULT,
    BETA2_DEFAULT,
    FWE_C3_DEFAULT,
    FWE_C4_DEFAULT,
    HLEAF_DEFAULT,
    HWOOD_DEFAULT,
    MASKD,
    PI,
    R0_SNOW,
    RHO_SNOW_CONST,
    RHO_SNOW_FRESH,
    RHO_WATER,
    RMAX_SNOW,
    SNOW_HCON,
    TM,
)
from jules_jax.radiation import land_albedo, surface_radiation
from jules_jax.snow import snow_step, snowtherm
from jules_jax.soil import frunoff, heat_con, sieve, soil_htc, soil_hyd
from jules_jax.surface import (
    calc_air_density,
    fcdch,
    sf_resist,
    sf_rib,
    surface_energy_balance,
    tile_roughness,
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
from jules_jax.utils import qsat, safe_div
from jules_jax.vegetation import cancap, root_frac, sf_stom, smc_ext

Array = jax.Array


def default_config(**overrides) -> JulesConfig:
    """Return a default ``JulesConfig`` (5 PFTs, 4 non-veg tiles, 4 soil layers, 3 snow layers)."""
    return JulesConfig(**overrides)


def default_params(config: JulesConfig | None = None) -> JulesParams:
    """Create default ``JulesParams`` populated from official JULES vn8.3 GL4 parameters.

    Source: ``rose-stem/app/loobos_gl4/rose-app.conf``.
    """
    cfg = config or default_config()
    if cfg.n_pft != 5 or cfg.n_nvg != 4:
        raise ValueError("default_params() provides the standard 5-PFT + 4-non-veg JULES GL4 configuration.")

    pft = PFTParams(
        c3=jnp.array([1.0, 1.0, 1.0, 0.0, 1.0]),
        alpha=jnp.array([0.08, 0.08, 0.08, 0.04, 0.08]),
        f0=jnp.array([0.875, 0.875, 0.900, 0.800, 0.900]),
        dqcrit=jnp.array([0.090, 0.060, 0.100, 0.075, 0.100]),
        g1_stomata=jnp.array([3.5, 2.3, 4.0, 1.6, 3.5]),
        glmin=jnp.full((5,), 1.0e-6),
        neff=jnp.array([0.8e-3, 0.8e-3, 0.8e-3, 0.4e-3, 0.8e-3]),
        nl0=jnp.array([0.040, 0.030, 0.060, 0.030, 0.030]),
        fd=jnp.array([0.015, 0.015, 0.015, 0.025, 0.015]),
        q10_leaf=jnp.full((5,), 2.0),
        tlow=jnp.array([0.0, -5.0, 0.0, 13.0, 0.0]),
        tupp=jnp.array([36.0, 31.0, 36.0, 45.0, 36.0]),
        kpar=jnp.full((5,), 0.50),
        kext=jnp.full((5,), 0.50),
        omega=jnp.array([0.15, 0.15, 0.15, 0.17, 0.15]),
        alpar=jnp.array([0.10, 0.07, 0.10, 0.10, 0.10]),
        alnir=jnp.array([0.45, 0.35, 0.58, 0.58, 0.58]),
        albsnf_max=jnp.array([0.143, 0.088, 0.192, 0.159, 0.115]),
        albsnc_max=jnp.array([0.25, 0.25, 0.60, 0.60, 0.40]),
        albsnc_min=jnp.array([0.30, 0.30, 0.80, 0.80, 0.80]),
        emis=jnp.array([0.98, 0.99, 0.98, 0.98, 0.98]),
        rootd=jnp.array([3.0, 1.0, 0.5, 0.5, 0.5]),
        canht=jnp.array([19.01, 16.38, 0.79, 1.26, 1.00]),
        lai=jnp.array([5.0, 4.0, 2.0, 4.0, 1.0]),
        dz0v_dh=jnp.array([0.05, 0.05, 0.10, 0.10, 0.10]),
        z0hm=jnp.array([1.65, 1.65, 0.10, 0.10, 0.10]),
        catch0=jnp.full((5,), 0.50),
        dcatch_dlai=jnp.full((5,), 0.05),
        infil_f=jnp.array([4.0, 4.0, 2.0, 2.0, 2.0]),
        a_wl=jnp.array([0.65, 0.65, 0.005, 0.005, 0.10]),
        b_wl=jnp.full((5,), 1.667),
        a_ws=jnp.array([10.0, 10.0, 1.0, 1.0, 10.0]),
        eta_sl=jnp.full((5,), 0.01),
        sigl=jnp.array([0.0375, 0.1000, 0.0250, 0.0500, 0.0500]),
        r_grow=jnp.full((5,), 0.25),
        nr_nl=jnp.full((5,), 1.0),
        ns_nl=jnp.array([0.10, 0.10, 1.00, 1.00, 0.10]),
    )

    nveg = NvegParams(
        # [Urban, Lake, Bare soil, Land ice]
        albsnf=jnp.array([0.18, 0.06, -1.0, 0.75]),
        albsnc=jnp.array([0.40, 0.80, 0.80, 0.80]),
        emis=jnp.array([0.97, 0.985, 0.90, 0.99]),
        z0m=jnp.array([1.00, 1.0e-4, 1.0e-3, 5.0e-4]),
        z0hm=jnp.array([1.0e-7, 0.25, 0.02, 0.20]),
        catch=jnp.array([0.50, 0.0, 0.0, 0.0]),
        ch=jnp.array([2.80e5, 2.11e7, 0.0, 0.0]),
        vf=jnp.array([1.0, 1.0, 0.0, 0.0]),
        gs=jnp.array([0.0, 0.0, 1.0e-2, 1.0e6]),
        infil_f=jnp.array([0.10, 0.0, 0.50, 0.0]),
    )

    n_soil = cfg.n_soil_layers
    if n_soil == 4:
        dz = jnp.array([0.10, 0.25, 0.65, 2.00])
    else:
        dz = jnp.linspace(0.10, 1.50, n_soil)

    soil = SoilParams(
        dz=dz,
        b=jnp.full((n_soil,), 6.63),
        sathh=jnp.full((n_soil,), 0.04946),
        satcon=jnp.full((n_soil,), 0.004715),
        sm_sat=jnp.full((n_soil,), 0.45815),
        sm_crit=jnp.full((n_soil,), 0.242433),
        sm_wilt=jnp.full((n_soil,), 0.136328),
        hcap=jnp.full((n_soil,), 1185676.0),
        hcon=jnp.full((n_soil,), 0.226873),
        albsoil=jnp.asarray(0.11),
        emis_soil=jnp.asarray(0.90),
        confrac=jnp.asarray(0.30),
    )

    nsmax = max(cfg.n_snow_layers, 1)
    if cfg.n_snow_layers == 3:
        dzsnow = jnp.array([0.04, 0.12, 0.34])
    else:
        dzsnow = jnp.full((nsmax,), 0.15)

    snow = SnowParams(
        dzsnow=dzsnow,
        r0=jnp.asarray(R0_SNOW),
        rmax=jnp.asarray(RMAX_SNOW),
        amax_vis=jnp.asarray(0.98),
        amax_nir=jnp.asarray(0.70),
        rho_snow_const=jnp.asarray(RHO_SNOW_CONST),
        rho_snow_fresh=jnp.asarray(RHO_SNOW_FRESH),
        snow_hcon=jnp.asarray(SNOW_HCON),
        maskd=jnp.asarray(MASKD),
        a_snow_et=jnp.asarray(0.0),
        b_snow_et=jnp.asarray(0.0),
        c_snow_et=jnp.asarray(0.0),
        rho_snow_et_crit=jnp.asarray(150.0),
        soot=jnp.asarray(0.0),
    )

    # Default temperate mixed forest/grassland/bare soil tile fractions
    tile_frac = jnp.array([0.25, 0.25, 0.25, 0.05, 0.05, 0.02, 0.03, 0.10, 0.00])

    surface = SurfaceParams(
        beta1=jnp.asarray(BETA1_DEFAULT),
        beta2=jnp.asarray(BETA2_DEFAULT),
        fwe_c3=jnp.asarray(FWE_C3_DEFAULT),
        fwe_c4=jnp.asarray(FWE_C4_DEFAULT),
        hleaf=jnp.asarray(HLEAF_DEFAULT),
        hwood=jnp.asarray(HWOOD_DEFAULT),
        z1_uv=jnp.asarray(10.0),
        z1_tq=jnp.asarray(2.0),
        zh=jnp.asarray(1000.0),
        co2_mmr=jnp.asarray(6.1e-4),  # ~400 ppmv CO2
        tile_frac=tile_frac,
    )

    return JulesParams(pft=pft, nveg=nveg, soil=soil, snow=snow, surface=surface)


def default_state(
    params: JulesParams,
    config: JulesConfig | None = None,
    t_init: float = 285.0,
    sthu_init: float = 0.65,
    snow_init: float = 0.0,
) -> JulesState:
    """Create a physically consistent initial ``JulesState``."""
    cfg = config or default_config()
    n_tiles = cfg.n_tiles
    n_soil = cfg.n_soil_layers
    ns_dim = max(cfg.n_snow_layers, 1)

    tstar = jnp.full((n_tiles,), t_init)
    canopy = jnp.zeros((n_tiles,))
    snow_mass = jnp.full((n_tiles,), snow_init)
    rho_grnd = jnp.full((n_tiles,), params.snow.rho_snow_const)
    snowdepth = snow_mass / rho_grnd
    rgrain = jnp.full((n_tiles,), params.snow.r0)

    # Put any initial snow into layer 0
    sice = jnp.zeros((n_tiles, ns_dim)).at[:, 0].set(snow_mass)
    sliq = jnp.zeros((n_tiles, ns_dim))
    tsnow = jnp.full((n_tiles, ns_dim), jnp.minimum(t_init, TM))
    rho_snow = jnp.full((n_tiles, ns_dim), params.snow.rho_snow_const)
    ds = jnp.where(sice > 0.0, sice / rho_snow, 0.0)
    rgrainl = jnp.full((n_tiles, ns_dim), params.snow.r0)

    smclsat = RHO_WATER * params.soil.dz * params.soil.sm_sat
    sthu = jnp.full((n_soil,), sthu_init)
    sthf = jnp.zeros((n_soil,))
    smcl = (sthu + sthf) * smclsat
    t_soil = jnp.full((n_soil,), t_init)

    return JulesState(
        tstar_surft=tstar,
        canopy_surft=canopy,
        snow_surft=snow_mass,
        snowdepth_surft=snowdepth,
        rgrain_surft=rgrain,
        rho_snow_grnd_surft=rho_grnd,
        sice_surft=sice,
        sliq_surft=sliq,
        tsnow_surft=tsnow,
        ds_surft=ds,
        rho_snow_surft=rho_snow,
        rgrainl_surft=rgrainl,
        t_soil=t_soil,
        smcl=smcl,
        sthu=sthu,
        sthf=sthf,
    )


def step(
    state: JulesState,
    forcing: Forcing,
    params: JulesParams,
    config: JulesConfig,
) -> tuple[JulesState, Diagnostics]:
    """Advance the coupled JULES-JAX land surface model by one timestep.

    Compatible with ``jax.jit``, ``jax.vmap``, ``jax.grad``, and ``jax.lax.scan``.
    """
    dt = config.timestep
    n_pft = config.n_pft
    n_nvg = config.n_nvg
    tile_frac = params.surface.tile_frac
    pft = params.pft
    nveg = params.nveg
    soil = params.soil
    snow = params.snow
    surf = params.surface

    emis_surft = jnp.concatenate([pft.emis, nveg.emis], axis=0)
    catch_pft = pft.catch0 + pft.dcatch_dlai * pft.lai
    catch_surft = jnp.concatenate([catch_pft, nveg.catch], axis=0)
    infil_f_surft = jnp.concatenate([pft.infil_f, nveg.infil_f], axis=0)
    is_lake = jnp.zeros((config.n_tiles,), dtype=bool).at[n_pft + 1].set(True)

    # =======================================================================
    # STAGE 1: RADIATION (surf_couple_radiation + calc_downward_rad)
    # =======================================================================
    _, albedo_surft = land_albedo(
        cosz=forcing.cosz,
        snowdepth_surft=state.snowdepth_surft,
        rgrain_surft=state.rgrain_surft,
        tstar_surft=state.tstar_surft,
        diff_frac=forcing.diff_frac,
        params=params,
        config=config,
    )
    sw_net_surft, lw_net_surft, radnet_surft, ipar = surface_radiation(
        sw_down=forcing.sw_down,
        lw_down=forcing.lw_down,
        albedo_surft=albedo_surft,
        emis_surft=emis_surft,
        tstar_surft=state.tstar_surft,
    )

    # =======================================================================
    # STAGE 2: SURFACE EXPLICIT & PHYSIOLOGY (surf_couple_explicit)
    # =======================================================================
    rhostar = calc_air_density(forcing.t_air, forcing.q_air, forcing.pstar)
    vshr = jnp.sqrt(forcing.u_wind * forcing.u_wind + forcing.v_wind * forcing.v_wind + 1e-6)
    z0m, z0h = tile_roughness(state.snowdepth_surft, params)
    qstar = qsat(state.tstar_surft, forcing.pstar)
    dq_sfc = forcing.q_air - qstar

    # Soil thermal conductivity & subsurface heat coupling conductance ashtf
    hcons_top = heat_con(
        soil.hcon[0], state.sthu[0], state.sthf[0], soil.sm_sat[0], method=config.soilhc_method
    )
    if config.n_snow_layers > 0:
        _, ksnow_layers = snowtherm(
            state.ds_surft, state.sice_surft, state.sliq_surft,
            i_snow_cond_parm=config.i_snow_cond_parm,
        )
        has_snow_tile = state.snow_surft > 1e-6
        k_snow_top = jnp.maximum(ksnow_layers[:, 0], 0.024)
        ds_top = jnp.maximum(state.ds_surft[:, 0], 1e-4)
        ashtf_snow = 2.0 * k_snow_top / ds_top
        ashtf_bare = 2.0 * hcons_top / soil.dz[0]
        ashtf = jnp.where(has_snow_tile, ashtf_snow, ashtf_bare)
        t_sub = jnp.where(has_snow_tile, state.tsnow_surft[:, 0], state.t_soil[0])
    else:
        r_soil = 0.5 * soil.dz[0] / jnp.maximum(hcons_top, 0.05)
        r_snow = jnp.maximum(state.snowdepth_surft, 0.0) / jnp.maximum(snow.snow_hcon, 0.024)
        ashtf = 1.0 / (r_soil + r_snow)
        t_sub = jnp.full((config.n_tiles,), state.t_soil[0])

    # Canopy heat capacity and cover fraction
    canhc_pft, vfrac_pft = cancap(params, config)
    canhc_surft = jnp.concatenate([canhc_pft, nveg.ch], axis=0)
    vfrac_surft = jnp.concatenate([vfrac_pft, nveg.vf], axis=0)

    # First-pass Monin-Obukhov transfer (with resft = 1) to obtain aerodynamic resistance ra
    _, db_init = sf_rib(
        forcing.t_air, forcing.q_air, state.tstar_surft, qstar,
        jnp.ones_like(state.tstar_surft), vshr, z0m, z0h, surf.z1_uv, surf.z1_tq,
    )
    _, chv_init, _, _ = fcdch(
        db_init, vshr, z0m, z0h, surf.z1_uv, surf.z1_tq, surf.zh, n_its=config.mo_n_its,
    )
    ra_surft = safe_div(1.0, chv_init, fill=1e4)

    # Root water availability & photosynthesis / stomatal conductance on PFT tiles
    f_root = root_frac(soil.dz, pft.rootd)
    fsmc_pft, wt_ext_pft = smc_ext(f_root, state.sthu, soil.sm_sat, soil.sm_crit, soil.sm_wilt)

    stom = sf_stom(
        fsmc=fsmc_pft,
        ipar=ipar,
        pstar=forcing.pstar,
        q1=forcing.q_air,
        ra=ra_surft[:n_pft],
        tstar_pft=state.tstar_surft[:n_pft],
        params=params,
        config=config,
    )
    gc_pft = stom["gc"]

    # Bare soil conductance scales quadratically with top-layer available soil moisture (soil_evap)
    v_top = state.sthu[0] * soil.sm_sat[0]
    soil_beta = jnp.clip(
        safe_div(v_top - soil.sm_wilt[0], soil.sm_crit[0] - soil.sm_wilt[0], fill=0.0),
        0.0,
        1.0,
    )
    gs_nvg = nveg.gs.at[2].set(nveg.gs[2] * soil_beta * soil_beta)
    gc_surft = jnp.concatenate([gc_pft, gs_nvg], axis=0)

    # Surface resistance factors & second-pass Monin-Obukhov transfer
    epdt_init = rhostar * chv_init * jnp.maximum(qstar - forcing.q_air, 0.0) * dt
    fracaero_t, fracaero_s, _, resft = sf_resist(
        canopy=state.canopy_surft,
        catch=catch_surft,
        chv=chv_init,
        dq=dq_sfc,
        epdt=epdt_init,
        gc=gc_surft,
        snowdepth=state.snowdepth_surft,
        maskd=snow.maskd,
        is_lake=is_lake,
    )

    _, db = sf_rib(
        forcing.t_air, forcing.q_air, state.tstar_surft, qstar,
        resft, vshr, z0m, z0h, surf.z1_uv, surf.z1_tq,
    )
    cdv, chv, _, _ = fcdch(
        db, vshr, z0m, z0h, surf.z1_uv, surf.z1_tq, surf.zh, n_its=config.mo_n_its,
    )
    rhokh = rhostar * chv
    rhokm = rhostar * cdv

    # Update surface resistance with converged chv
    epdt = rhokh * jnp.maximum(qstar - forcing.q_air, 0.0) * dt
    fracaero_t, fracaero_s, _, resft = sf_resist(
        canopy=state.canopy_surft,
        catch=catch_surft,
        chv=chv,
        dq=dq_sfc,
        epdt=epdt,
        gc=gc_surft,
        snowdepth=state.snowdepth_surft,
        maskd=snow.maskd,
        is_lake=is_lake,
    )

    # =======================================================================
    # STAGE 3: SURFACE IMPLICIT ENERGY BALANCE (surf_couple_implicit)
    # =======================================================================
    seb = surface_energy_balance(
        radnet=radnet_surft,
        t_air=forcing.t_air,
        q_air=forcing.q_air,
        pstar=forcing.pstar,
        tstar=state.tstar_surft,
        t_sub=t_sub,
        rhokh=rhokh,
        fracaero_t=fracaero_t,
        fracaero_s=fracaero_s,
        resft=resft,
        canhc=canhc_surft,
        vfrac=vfrac_surft,
        emis_surft=emis_surft,
        emis_soil=soil.emis_soil,
        ashtf=ashtf,
        z0m=z0m,
        z0h=z0h,
        z1_tq=surf.z1_tq,
        canopy=state.canopy_surft,
        snow_surft=state.snow_surft,
        timestep=dt,
    )

    # =======================================================================
    # STAGE 4: SNOW, CANOPY HYDROLOGY, SOIL HYDROLOGY & THERMODYNAMICS
    # =======================================================================
    # 4a. Snowpack dynamics
    snow_out = snow_step(
        snow_surft=state.snow_surft,
        snowdepth_surft=state.snowdepth_surft,
        rho_snow_grnd_surft=state.rho_snow_grnd_surft,
        rgrain_surft=state.rgrain_surft,
        sice_surft=state.sice_surft,
        sliq_surft=state.sliq_surft,
        tsnow_surft=state.tsnow_surft,
        ds_surft=state.ds_surft,
        rho_snow_surft=state.rho_snow_surft,
        rgrainl_surft=state.rgrainl_surft,
        snowfall=forcing.snowfall,
        ei_surft=seb["ei_surft"],
        melt_surft=seb["melt_surft"],
        surf_ht_flux_surft=seb["surf_ht_flux"],
        tstar_surft=seb["tstar_new"],
        t_soil_top=state.t_soil[0],
        dz_soil_top=soil.dz[0],
        hcons_top=hcons_top,
        snow_params=snow,
        config=config,
    )

    # 4b. Canopy evaporation, interception (sieve), and surface runoff (frunoff)
    canopy_after_evap = jnp.clip(
        state.canopy_surft - seb["ecan_surft"] * dt,
        0.0,
        jnp.maximum(catch_surft, 0.0),
    )
    rain_pos = jnp.maximum(forcing.rain, 0.0)
    area_ls = jnp.asarray(1.0, dtype=rain_pos.dtype)

    canopy_new, tfall_surft = sieve(catch_surft, canopy_after_evap, rain_pos, area_ls, dt)
    infil_surft = infil_f_surft * soil.satcon[0]
    water_to_ground_surft = tfall_surft + snow_out["melt_total_surft"]
    surf_roff_rain_surft = frunoff(
        catch_surft, canopy_after_evap, infil_surft, rain_pos, area_ls, dt
    )
    # Snowmelt runoff if melt rate exceeds tile infiltration capacity
    surf_roff_melt_surft = jnp.maximum(snow_out["melt_total_surft"] - infil_surft, 0.0)
    surf_roff_surft = jnp.minimum(surf_roff_rain_surft + surf_roff_melt_surft, water_to_ground_surft)

    tfall_gb = jnp.sum(tile_frac * tfall_surft)
    melt_gb = jnp.sum(tile_frac * snow_out["melt_total_surft"])
    surf_roff_gb = jnp.sum(tile_frac * surf_roff_surft)
    fw = jnp.maximum(tfall_gb + melt_gb - surf_roff_gb, 0.0)

    # 4c. Soil moisture extraction per soil layer (kg m-2 s-1)
    # PFT transpiration distributed via wt_ext_pft; bare soil / non-veg evaporation from top layer
    ext_pft = jnp.sum(
        (tile_frac[:n_pft] * seb["esoil_surft"][:n_pft])[:, None] * wt_ext_pft,
        axis=0,
    )
    esoil_nvg_gb = jnp.sum(tile_frac[n_pft:] * seb["esoil_surft"][n_pft:])
    ext = ext_pft.at[0].add(esoil_nvg_gb)

    # 4d. Implicit Richards soil hydrology
    hyd_out = soil_hyd(
        smcl=state.smcl,
        sthu=state.sthu,
        sthf=state.sthf,
        fw=fw,
        ext=ext,
        soil=soil,
        config=config,
    )

    # 4e. Soil thermodynamics & freeze-thaw phase change
    surf_ht_flux_soil_gb = jnp.sum(tile_frac * snow_out["surf_ht_flux_soil_surft"])
    snowdepth_gb = jnp.sum(tile_frac * snow_out["snowdepth_surft"])

    htc_out = soil_htc(
        t_soil=state.t_soil,
        smcl=hyd_out["smcl"],
        sthu=hyd_out["sthu"],
        sthf=state.sthf,
        surf_ht_flux=surf_ht_flux_soil_gb,
        w_flux=hyd_out["w_flux"],
        snowdepth_gb=snowdepth_gb,
        soil=soil,
        config=config,
    )

    # =======================================================================
    # Assemble next prognostic state and gridbox diagnostics
    # =======================================================================
    next_state = JulesState(
        tstar_surft=seb["tstar_new"],
        canopy_surft=canopy_new,
        snow_surft=snow_out["snow_surft"],
        snowdepth_surft=snow_out["snowdepth_surft"],
        rgrain_surft=snow_out["rgrain_surft"],
        rho_snow_grnd_surft=snow_out["rho_snow_grnd_surft"],
        sice_surft=snow_out["sice_surft"],
        sliq_surft=snow_out["sliq_surft"],
        tsnow_surft=snow_out["tsnow_surft"],
        ds_surft=snow_out["ds_surft"],
        rho_snow_surft=snow_out["rho_snow_surft"],
        rgrainl_surft=snow_out["rgrainl_surft"],
        t_soil=htc_out["t_soil"],
        smcl=hyd_out["smcl"],
        sthu=htc_out["sthu"],
        sthf=htc_out["sthf"],
    )

    rhokm_gb = jnp.sum(tile_frac * rhokm)
    diags = Diagnostics(
        albedo_gb=jnp.sum(tile_frac * albedo_surft),
        sw_net_gb=jnp.sum(tile_frac * sw_net_surft),
        lw_net_gb=jnp.sum(tile_frac * (lw_net_surft - (radnet_surft - seb["radnet_new"]))),
        radnet_gb=jnp.sum(tile_frac * seb["radnet_new"]),
        ftl_gb=jnp.sum(tile_frac * seb["h_sensible"]),
        le_gb=jnp.sum(tile_frac * seb["le_latent"]),
        fqw_gb=jnp.sum(tile_frac * seb["fqw"]),
        surf_ht_flux_gb=jnp.sum(tile_frac * seb["surf_ht_flux"]),
        tstar_gb=jnp.sum(tile_frac * seb["tstar_new"]),
        gpp_gb=jnp.sum(tile_frac[:n_pft] * stom["gpp"]),
        npp_gb=jnp.sum(tile_frac[:n_pft] * stom["npp"]),
        resp_p_gb=jnp.sum(tile_frac[:n_pft] * stom["resp_p"]),
        gc_surft=gc_surft,
        fsmc_pft=fsmc_pft,
        ecan_gb=jnp.sum(tile_frac * seb["ecan_surft"]),
        esoil_gb=jnp.sum(tile_frac * seb["esoil_surft"]),
        ei_gb=jnp.sum(tile_frac * seb["ei_surft"]),
        melt_gb=melt_gb,
        throughfall_gb=tfall_gb,
        surf_roff_gb=surf_roff_gb + hyd_out["surf_roff_excess"],
        sub_surf_roff_gb=hyd_out["sub_surf_roff"],
        taux=rhokm_gb * forcing.u_wind,
        tauy=rhokm_gb * forcing.v_wind,
    )

    return next_state, diags


def simulate(
    init_state: JulesState,
    forcing_series: Forcing,
    params: JulesParams,
    config: JulesConfig,
) -> tuple[JulesState, Diagnostics]:
    """Run a multi-step simulation over a forcing time series via ``jax.lax.scan``.

    Args:
        init_state: Initial ``JulesState``.
        forcing_series: ``Forcing`` PyTree where each leaf has leading time dimension ``(T,)``.
        params: ``JulesParams`` PyTree.
        config: Static ``JulesConfig``.

    Returns:
        Tuple ``(final_state, diagnostics_trajectory)`` where every leaf of
        ``diagnostics_trajectory`` has leading dimension ``(T,)``.
    """
    def scan_body(carry_state, forcing_t):
        next_state, diag_t = step(carry_state, forcing_t, params, config)
        return next_state, diag_t

    return jax.lax.scan(scan_body, init_state, forcing_series)


def make_synthetic_forcing(
    n_steps: int,
    timestep: float = 1800.0,
    t_mean: float = 288.0,
    t_amp: float = 6.0,
    sw_peak: float = 650.0,
    rain_rate: float = 0.0,
    snow_rate: float = 0.0,
    rh: float = 0.65,
    wind_speed: float = 3.5,
) -> Forcing:
    """Generate a smooth synthetic diurnal meteorological forcing series of length ``n_steps``."""
    t_sec = jnp.arange(n_steps, dtype=jnp.float64 if jax.config.jax_enable_x64 else jnp.float32) * timestep
    phase = 2.0 * PI * (t_sec / 86400.0)
    # Solar elevation peaks at noon (phase = pi)
    cosz = jnp.maximum(-jnp.cos(phase), 0.0)
    sw_down = sw_peak * cosz
    # Air temperature lags solar noon by ~3 hours
    t_air = t_mean - t_amp * jnp.cos(phase - PI / 4.0)
    pstar = jnp.full((n_steps,), 101325.0)
    q_air = rh * qsat(t_air, pstar)
    lw_down = 0.78 * 5.67e-8 * jnp.power(t_air, 4.0)
    u_wind = jnp.full((n_steps,), wind_speed)
    v_wind = jnp.zeros((n_steps,))
    rain = jnp.full((n_steps,), rain_rate)
    snowfall = jnp.full((n_steps,), snow_rate)
    diff_frac = jnp.full((n_steps,), 0.25)

    return Forcing(
        sw_down=sw_down,
        lw_down=lw_down,
        t_air=t_air,
        q_air=q_air,
        pstar=pstar,
        u_wind=u_wind,
        v_wind=v_wind,
        rain=rain,
        snowfall=snowfall,
        cosz=cosz,
        diff_frac=diff_frac,
    )
