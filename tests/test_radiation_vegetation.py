"""Tests for jules_jax.radiation and jules_jax.vegetation."""

import jax
import jax.numpy as jnp
import numpy as np

from jules_jax.model import default_config, default_params
from jules_jax.radiation import albsnow, calc_cosz, land_albedo, surface_radiation
from jules_jax.vegetation import cancap, root_frac, sf_stom, smc_ext


def test_zenith_angle_bounds_and_noon_peak():
    cosz_noon = calc_cosz(jnp.asarray(51.5), jnp.asarray(0.0), jnp.asarray(172.0), jnp.asarray(43200.0))
    cosz_midnight = calc_cosz(jnp.asarray(51.5), jnp.asarray(0.0), jnp.asarray(172.0), jnp.asarray(0.0))
    assert 0.8 < float(cosz_noon) < 1.0
    assert float(cosz_midnight) == 0.0


def test_snow_albedo_aging_and_soot_darkening():
    cfg = default_config()
    params = default_params(cfg)
    snowdepth = jnp.full((cfg.n_tiles,), 0.5)
    cosz = jnp.asarray(0.6)

    alb_fresh = albsnow(cosz, jnp.full((cfg.n_tiles,), 50.0), snowdepth, params.snow)
    alb_aged = albsnow(cosz, jnp.full((cfg.n_tiles,), 500.0), snowdepth, params.snow)
    # Larger grain size darkens snow, especially in NIR
    assert jnp.all(alb_fresh > alb_aged)
    assert jnp.all((alb_fresh >= 0.05) & (alb_fresh <= 0.99))

    # Soot darkens snow albedo
    snow_sooty = params.snow.__class__(**{**params.snow.__dict__, "soot": jnp.asarray(1e-5)})
    alb_sooty = albsnow(cosz, jnp.full((cfg.n_tiles,), 100.0), snowdepth, snow_sooty)
    alb_clean = albsnow(cosz, jnp.full((cfg.n_tiles,), 100.0), snowdepth, params.snow)
    assert jnp.all(alb_sooty < alb_clean)

    # Gradient w.r.t. snow grain size is finite and negative
    g_rg = jax.grad(lambda rg: jnp.sum(albsnow(cosz, rg, snowdepth, params.snow)))(
        jnp.full((cfg.n_tiles,), 150.0)
    )
    assert jnp.all(jnp.isfinite(g_rg))
    assert jnp.all(g_rg < 0.0)


def test_land_albedo_and_surface_radiation():
    cfg = default_config(l_spec_albedo=True)
    params = default_params(cfg)
    tstar = jnp.full((cfg.n_tiles,), 285.0)
    rgrain = jnp.full((cfg.n_tiles,), 50.0)

    _, alb_bare = land_albedo(jnp.asarray(0.7), jnp.zeros((cfg.n_tiles,)), rgrain, tstar, jnp.asarray(0.2), params, cfg)
    _, alb_snow = land_albedo(jnp.asarray(0.7), jnp.full((cfg.n_tiles,), 0.4), rgrain, tstar, jnp.asarray(0.2), params, cfg)
    assert jnp.all(alb_snow > alb_bare)

    emis = jnp.concatenate([params.pft.emis, params.nveg.emis])
    sw_net, lw_net, radnet, ipar = surface_radiation(
        jnp.asarray(600.0), jnp.asarray(320.0), alb_bare, emis, tstar
    )
    np.testing.assert_allclose(radnet, sw_net + lw_net, atol=1e-12)
    np.testing.assert_allclose(ipar, 300.0, atol=1e-12)


def test_root_frac_and_smc_ext():
    cfg = default_config()
    params = default_params(cfg)
    f_root = root_frac(params.soil.dz, params.pft.rootd)
    assert f_root.shape == (cfg.n_pft, cfg.n_soil_layers)
    np.testing.assert_allclose(jnp.sum(f_root, axis=-1), jnp.ones((cfg.n_pft,)), atol=1e-12)
    # Deeper roots (broadleaf, 3m) have more root mass in bottom layer than grass (0.5m)
    assert f_root[0, -1] > f_root[2, -1]

    # Wet soil -> fsmc == 1; dry soil below wilting -> fsmc == 0
    fsmc_wet, wt_wet = smc_ext(f_root, jnp.full((4,), 0.9), params.soil.sm_sat, params.soil.sm_crit, params.soil.sm_wilt)
    np.testing.assert_allclose(fsmc_wet, jnp.ones((5,)), atol=1e-12)
    np.testing.assert_allclose(jnp.sum(wt_wet, axis=-1), jnp.ones((5,)), atol=1e-12)

    fsmc_dry, _ = smc_ext(f_root, jnp.full((4,), 0.1), params.soil.sm_sat, params.soil.sm_crit, params.soil.sm_wilt)
    np.testing.assert_allclose(fsmc_dry, jnp.zeros((5,)), atol=1e-12)


def test_photosynthesis_collatz_c3_c4_and_gradients():
    cfg = default_config()
    params = default_params(cfg)
    fsmc = jnp.ones((5,))
    ra = jnp.full((5,), 50.0)
    tstar = jnp.full((5,), 295.0)
    pstar = jnp.asarray(101325.0)
    q1 = jnp.asarray(0.010)

    # Daylight: positive GPP, open stomata (gc > glmin)
    out_day = sf_stom(fsmc, jnp.asarray(300.0), pstar, q1, ra, tstar, params, cfg)
    assert jnp.all(out_day["gpp"] > 0.0)
    assert jnp.all(out_day["gc"] > params.pft.glmin)

    # Nighttime (ipar = 0): GPP == 0, stomata closed (gc == max(glmin * fpar, glmin))
    out_night = sf_stom(fsmc, jnp.asarray(0.0), pstar, q1, ra, tstar, params, cfg)
    fpar = (1.0 - jnp.exp(-params.pft.kpar * params.pft.lai)) / params.pft.kpar
    expected_gc_night = jnp.maximum(params.pft.glmin * fpar, params.pft.glmin)
    np.testing.assert_allclose(out_night["gpp"], 0.0, atol=1e-12)
    np.testing.assert_allclose(out_night["gc"], expected_gc_night, rtol=1e-6)

    # Water stress reduces GPP and stomatal conductance
    out_stressed = sf_stom(jnp.full((5,), 0.3), jnp.asarray(300.0), pstar, q1, ra, tstar, params, cfg)
    assert jnp.all(out_stressed["gpp"] < out_day["gpp"])
    assert jnp.all(out_stressed["gc"] < out_day["gc"])

    # Differentiability w.r.t. PAR and LAI
    g_ipar = jax.grad(lambda par: jnp.sum(sf_stom(fsmc, par, pstar, q1, ra, tstar, params, cfg)["gpp"]))(
        jnp.asarray(150.0)
    )
    assert jnp.isfinite(g_ipar) and float(g_ipar) > 0.0

    # Canopy heat capacity check
    canhc, vfrac = cancap(params, cfg)
    assert jnp.all(canhc > 0.0)
    assert jnp.all((vfrac > 0.0) & (vfrac < 1.0))
