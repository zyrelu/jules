"""Tests for jules_jax.surface, jules_jax.soil, and jules_jax.snow."""

import jax
import jax.numpy as jnp
import numpy as np

from jules_jax.constants import LF, RHO_WATER, TM
from jules_jax.model import default_config, default_params, default_state
from jules_jax.snow import compactsnow, snow_step, snowgrain_step, snowtherm
from jules_jax.soil import (
    darcy_ch,
    darcy_vg,
    frunoff,
    heat_con,
    hyd_con_ch,
    hyd_con_vg,
    sieve,
    soil_htc,
    soil_hyd,
)
from jules_jax.surface import fcdch, phi_m_h, sf_rib, surface_energy_balance


def test_monin_obukhov_stability_and_gradients():
    z0m = jnp.array([0.5, 0.01])
    z0h = jnp.array([0.05, 0.001])
    z1_uv = jnp.asarray(10.0)
    z1_tq = jnp.asarray(2.0)

    # Unstable vs stable: unstable has smaller phi (stronger mixing) -> larger chv
    phi_m_u, phi_h_u = phi_m_h(jnp.array([-0.1, -0.1]), z1_uv, z1_tq, z0m, z0h)
    phi_m_s, phi_h_s = phi_m_h(jnp.array([0.1, 0.1]), z1_uv, z1_tq, z0m, z0h)
    assert jnp.all(phi_m_u < phi_m_s)
    assert jnp.all(phi_h_u < phi_h_s)

    _, chv_u, _, _ = fcdch(jnp.array([-0.2, -0.2]), jnp.asarray(3.0), z0m, z0h, z1_uv, z1_tq, jnp.asarray(1000.0))
    _, chv_s, _, _ = fcdch(jnp.array([0.2, 0.2]), jnp.asarray(3.0), z0m, z0h, z1_uv, z1_tq, jnp.asarray(1000.0))
    assert jnp.all(chv_u > chv_s)

    # Gradient w.r.t. db is finite across both stable and unstable regimes
    for db_val in [-0.3, 0.0, 0.3]:
        g = jax.grad(lambda d: jnp.sum(fcdch(d, jnp.asarray(3.0), z0m, z0h, z1_uv, z1_tq, jnp.asarray(1000.0))[1]))(
            jnp.array([db_val, db_val])
        )
        assert jnp.all(jnp.isfinite(g))


def test_surface_energy_balance_closure_and_snowmelt():
    n = 3
    dt = 1800.0
    tstar = jnp.full((n,), 285.0)
    seb = surface_energy_balance(
        radnet=jnp.full((n,), 300.0),
        t_air=jnp.asarray(284.0),
        q_air=jnp.asarray(0.006),
        pstar=jnp.asarray(101325.0),
        tstar=tstar,
        t_sub=jnp.full((n,), 283.0),
        rhokh=jnp.full((n,), 0.03),
        fracaero_t=jnp.full((n,), 0.2),
        fracaero_s=jnp.zeros((n,)),
        resft=jnp.full((n,), 0.5),
        canhc=jnp.full((n,), 2.0e4),
        vfrac=jnp.full((n,), 0.6),
        emis_surft=jnp.full((n,), 0.98),
        emis_soil=jnp.asarray(0.90),
        ashtf=jnp.full((n,), 15.0),
        z0m=jnp.full((n,), 0.1),
        z0h=jnp.full((n,), 0.01),
        z1_tq=jnp.asarray(2.0),
        canopy=jnp.full((n,), 0.5),
        snow_surft=jnp.zeros((n,)),
        timestep=dt,
    )
    # Exact energy closure: Rnet_new = H + LE + G + C*dT*/dt + Lf*melt
    residual = seb["radnet_new"] - (
        seb["h_sensible"] + seb["le_latent"] + seb["surf_ht_flux"] + seb["canopy_storage"] + LF * seb["melt_surft"]
    )
    np.testing.assert_allclose(residual, 0.0, atol=1e-8)

    # With snow present and strong positive radiation, snow melts and T* stays near TM
    seb_snow = surface_energy_balance(
        radnet=jnp.full((n,), 250.0),
        t_air=jnp.asarray(276.0),
        q_air=jnp.asarray(0.004),
        pstar=jnp.asarray(101325.0),
        tstar=jnp.full((n,), TM),
        t_sub=jnp.full((n,), 272.0),
        rhokh=jnp.full((n,), 0.02),
        fracaero_t=jnp.ones((n,)),
        fracaero_s=jnp.ones((n,)),
        resft=jnp.ones((n,)),
        canhc=jnp.zeros((n,)),
        vfrac=jnp.zeros((n,)),
        emis_surft=jnp.full((n,), 0.98),
        emis_soil=jnp.asarray(0.90),
        ashtf=jnp.full((n,), 5.0),
        z0m=jnp.full((n,), 0.001),
        z0h=jnp.full((n,), 0.0001),
        z1_tq=jnp.asarray(2.0),
        canopy=jnp.zeros((n,)),
        snow_surft=jnp.full((n,), 50.0),
        timestep=dt,
    )
    assert jnp.all(seb_snow["melt_surft"] > 0.0)
    np.testing.assert_allclose(seb_snow["tstar_new"], TM, atol=1e-6)


def test_soil_hyd_ch_and_vg_mass_conservation():
    for l_vg in [False, True]:
        cfg = default_config(l_vg_soil=l_vg)
        params = default_params(cfg)
        smclsat = RHO_WATER * params.soil.dz * params.soil.sm_sat
        sthu = jnp.array([0.8, 0.6, 0.5, 0.5])
        sthf = jnp.zeros((4,))
        smcl = sthu * smclsat
        fw = jnp.asarray(2e-4)  # kg/m2/s infiltration
        ext = jnp.array([2e-5, 2e-5, 1e-5, 0.0])

        out = soil_hyd(smcl, sthu, sthf, fw, ext, params.soil, cfg)
        # Exact water balance: d(sum(smcl)) = (fw - surf_roff_excess - sub_surf_roff - sum(ext)) * dt
        d_storage = jnp.sum(out["smcl"] - smcl)
        net_flux = (fw - out["surf_roff_excess"] - out["sub_surf_roff"] - jnp.sum(ext)) * cfg.timestep
        np.testing.assert_allclose(d_storage, net_flux, atol=1e-10)
        assert jnp.all((out["sthu"] >= 0.0) & (out["sthu"] <= 1.0 + 1e-12))

    # Also verify hyd_con & darcy derivatives match autodiff
    b, ks, th = jnp.asarray(6.63), jnp.asarray(0.005), jnp.asarray(0.6)
    _, dk_ch = hyd_con_ch(b, ks, th)
    np.testing.assert_allclose(dk_ch, jax.grad(lambda s: hyd_con_ch(b, ks, s)[0])(th), rtol=1e-6)

    _, dk_vg = hyd_con_vg(b, ks, th)
    np.testing.assert_allclose(dk_vg, jax.grad(lambda s: hyd_con_vg(b, ks, s)[0])(th), rtol=1e-6)

    _, dw1, dw2 = darcy_ch(
        jnp.asarray(0.1), jnp.asarray(0.25), b, b, ks, jnp.asarray(0.05), jnp.asarray(0.05),
        jnp.asarray(0.7), jnp.asarray(0.5),
    )
    ad1 = jax.grad(lambda s1: darcy_ch(jnp.asarray(0.1), jnp.asarray(0.25), b, b, ks, jnp.asarray(0.05), jnp.asarray(0.05), s1, jnp.asarray(0.5))[0])(jnp.asarray(0.7))
    ad2 = jax.grad(lambda s2: darcy_ch(jnp.asarray(0.1), jnp.asarray(0.25), b, b, ks, jnp.asarray(0.05), jnp.asarray(0.05), jnp.asarray(0.7), s2)[0])(jnp.asarray(0.5))
    np.testing.assert_allclose(dw1, ad1, rtol=1e-6)
    np.testing.assert_allclose(dw2, ad2, rtol=1e-6)


def test_sieve_and_frunoff_water_balance():
    can_cpy = jnp.array([0.8, 0.0, 0.5])
    can_wcnt = jnp.array([0.2, 0.0, 0.5])
    rain = jnp.asarray(1e-3)
    dt = 1800.0
    can_new, tfall = sieve(can_cpy, can_wcnt, rain, jnp.asarray(1.0), dt)
    # Conservation: can_new - can_wcnt == (rain - tfall) * dt
    np.testing.assert_allclose(can_new - can_wcnt, (rain - tfall) * dt, atol=1e-12)
    # Zero canopy capacity -> all rain becomes throughfall
    np.testing.assert_allclose(tfall[1], rain, atol=1e-12)

    roff = frunoff(can_cpy, can_wcnt, jnp.array([1e-4, 1e-4, 1e-4]), jnp.full((3,), rain), jnp.asarray(1.0), dt)
    assert jnp.all((roff >= 0.0) & (roff <= rain))


def test_soil_heat_con_and_freeze_thaw():
    cfg = default_config()
    params = default_params(cfg)
    for method in [1, 2, 3]:
        hc_dry = heat_con(params.soil.hcon, jnp.zeros((4,)), jnp.zeros((4,)), params.soil.sm_sat, method=method)
        hc_wet = heat_con(params.soil.hcon, jnp.full((4,), 0.8), jnp.zeros((4,)), params.soil.sm_sat, method=method)
        hc_frz = heat_con(params.soil.hcon, jnp.zeros((4,)), jnp.full((4,), 0.8), params.soil.sm_sat, method=method)
        # Ice conducts better than liquid water, which conducts better than dry soil
        assert jnp.all(hc_frz > hc_wet)
        assert jnp.all(hc_wet > hc_dry)

    # Strong surface cooling from equilibrium unfrozen state induces cooling & soil freezing
    smclsat = RHO_WATER * params.soil.dz * params.soil.sm_sat
    sthu = jnp.full((4,), 0.6)
    sthf = jnp.zeros((4,))
    smcl = sthu * smclsat
    t_soil = jnp.full((4,), TM + 0.05)
    w_flux = jnp.zeros((5,))

    out = soil_htc(t_soil, smcl, sthu, sthf, jnp.asarray(-150.0), w_flux, jnp.asarray(0.0), params.soil, cfg)
    assert out["t_soil"][0] < t_soil[0]
    assert out["sthf"][0] > 0.0
    np.testing.assert_allclose((out["sthu"] + out["sthf"]) * smclsat, smcl, rtol=1e-10)


def test_snowpack_thermodynamics_compaction_and_mass_balance():
    cfg = default_config(n_snow_layers=3)
    params = default_params(cfg)
    state = default_state(params, cfg, t_init=268.0, snow_init=40.0)

    # Thermal conductivity (Yen81 vs Calonne11)
    c0, k0 = snowtherm(state.ds_surft, state.sice_surft, state.sliq_surft, i_snow_cond_parm=0)
    c1, k1 = snowtherm(state.ds_surft, state.sice_surft, state.sliq_surft, i_snow_cond_parm=1)
    assert jnp.all(c0[:, 0] > 0.0)
    assert jnp.all(k0[:, 0] > 0.02) and jnp.all(k1[:, 0] > 0.02)

    # Compaction increases snow density under overburden
    rho_new, ds_new = compactsnow(
        state.sice_surft, state.sliq_surft, state.tsnow_surft, state.rho_snow_surft,
        params.snow, cfg.timestep,
    )
    assert jnp.all(rho_new[:, 0] >= state.rho_snow_surft[:, 0])
    np.testing.assert_allclose(rho_new[:, 0] * ds_new[:, 0], state.sice_surft[:, 0], rtol=1e-10)

    # Grain radius grows without snowfall
    rg_new = snowgrain_step(
        jnp.asarray(100.0), jnp.asarray(0.0), jnp.asarray(40.0), jnp.asarray(270.0),
        params.snow, cfg.timestep,
    )
    assert float(rg_new) > 100.0

    # Full multi-layer snow_step mass conservation
    snowfall = jnp.asarray(1e-4)
    ei = jnp.full((cfg.n_tiles,), 1e-6)
    melt = jnp.zeros((cfg.n_tiles,))
    out = snow_step(
        state.snow_surft, state.snowdepth_surft, state.rho_snow_grnd_surft,
        state.rgrain_surft, state.sice_surft, state.sliq_surft, state.tsnow_surft,
        state.ds_surft, state.rho_snow_surft, state.rgrainl_surft,
        snowfall, ei, melt, jnp.full((cfg.n_tiles,), -10.0),
        state.tstar_surft, state.t_soil[0], params.soil.dz[0], jnp.asarray(1.0),
        params.snow, cfg,
    )
    expected_mass = state.snow_surft + (snowfall - ei - out["melt_total_surft"]) * cfg.timestep
    np.testing.assert_allclose(out["snow_surft"], expected_mass, atol=1e-10)
