"""End-to-end integration tests for the coupled JULES-JAX model: JIT, vmap, grad, and physics."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from jules_jax.model import (
    default_config,
    default_params,
    default_state,
    make_synthetic_forcing,
    simulate,
    step,
)


def test_diurnal_simulation_jit_and_physical_behavior():
    cfg = default_config(n_snow_layers=3, l_vg_soil=False)
    params = default_params(cfg)
    init_state = default_state(params, cfg, t_init=285.0, sthu_init=0.65, snow_init=0.0)
    forcing = make_synthetic_forcing(n_steps=48, timestep=cfg.timestep, rain_rate=1e-5)

    sim_jit = jax.jit(lambda st, f, p: simulate(st, f, p, cfg))
    final_state, diags = sim_jit(init_state, forcing, params)

    # All diagnostics and final state leaves must be finite
    for leaf in jax.tree_util.tree_leaves(final_state):
        assert jnp.all(jnp.isfinite(leaf))
    for leaf in jax.tree_util.tree_leaves(diags):
        assert jnp.all(jnp.isfinite(leaf))

    # Diurnal cycle: noon skin temp > night skin temp, noon GPP > 0, night GPP == 0
    assert float(jnp.max(diags.tstar_gb)) > float(jnp.min(diags.tstar_gb)) + 2.0
    assert float(diags.gpp_gb[24]) > 0.0
    np.testing.assert_allclose(diags.gpp_gb[0], 0.0, atol=1e-12)
    assert jnp.all((diags.albedo_gb > 0.05) & (diags.albedo_gb < 0.95))


def test_snow_accumulation_and_melt_simulation():
    cfg = default_config(n_snow_layers=3)
    params = default_params(cfg)
    init_state = default_state(params, cfg, t_init=270.0, sthu_init=0.6, snow_init=20.0)
    forcing = make_synthetic_forcing(
        n_steps=24, timestep=cfg.timestep, t_mean=269.0, t_amp=3.0, sw_peak=250.0, snow_rate=2e-4
    )
    final_state, diags = jax.jit(lambda st, f, p: simulate(st, f, p, cfg))(init_state, forcing, params)
    # Snow accumulates in freezing conditions with snowfall
    assert jnp.all(final_state.snow_surft > init_state.snow_surft)
    assert jnp.all(jnp.isfinite(diags.tstar_gb))


def test_zero_layer_snow_and_van_genuchten_config():
    cfg = default_config(n_snow_layers=0, l_vg_soil=True, l_spec_albedo=False, stomata_model="medlyn")
    params = default_params(cfg)
    init_state = default_state(params, cfg, t_init=282.0, sthu_init=0.55, snow_init=5.0)
    forcing = make_synthetic_forcing(n_steps=24, timestep=cfg.timestep, rain_rate=5e-5)

    final_state, diags = jax.jit(lambda st, f, p: simulate(st, f, p, cfg))(init_state, forcing, params)
    for leaf in jax.tree_util.tree_leaves(final_state):
        assert jnp.all(jnp.isfinite(leaf))
    for leaf in jax.tree_util.tree_leaves(diags):
        assert jnp.all(jnp.isfinite(leaf))


def test_vmap_over_spatial_gridpoints():
    cfg = default_config()
    params = default_params(cfg)
    batch_size = 8

    # Create a batch of states with varying initial temperatures & soil moistures
    t_inits = jnp.linspace(276.0, 296.0, batch_size)
    sthu_inits = jnp.linspace(0.35, 0.85, batch_size)
    init_states = jax.vmap(lambda t, s: default_state(params, cfg, t_init=t, sthu_init=s))(
        t_inits, sthu_inits
    )
    forcing = make_synthetic_forcing(n_steps=12, timestep=cfg.timestep)

    batched_sim = jax.jit(jax.vmap(lambda st: simulate(st, forcing, params, cfg)))
    final_states, diags = batched_sim(init_states)

    assert final_states.t_soil.shape == (batch_size, cfg.n_soil_layers)
    assert diags.gpp_gb.shape == (batch_size, 12)
    assert jnp.all(jnp.isfinite(diags.tstar_gb))
    # Wetter, warmer points have higher total GPP than drier, cooler points
    assert float(jnp.sum(diags.gpp_gb[-1])) > float(jnp.sum(diags.gpp_gb[0]))


def test_end_to_end_gradients_match_finite_differences():
    """Verify reverse-mode jax.grad through multi-step lax.scan matches central finite differences."""
    cfg = default_config(n_snow_layers=3)
    base_params = default_params(cfg)
    init_state = default_state(base_params, cfg, t_init=286.0, sthu_init=0.65, snow_init=0.0)
    forcing = make_synthetic_forcing(n_steps=16, timestep=cfg.timestep, sw_peak=600.0, rain_rate=2e-5)

    def loss_fn(albsoil, lai_scale, satcon_scale):
        p = replace(
            base_params,
            soil=replace(
                base_params.soil,
                albsoil=albsoil,
                satcon=base_params.soil.satcon * satcon_scale,
            ),
            pft=replace(
                base_params.pft,
                lai=base_params.pft.lai * lai_scale,
            ),
        )
        final_st, diags = simulate(init_state, forcing, p, cfg)
        # Composite objective spanning radiation, carbon, energy, and soil water
        return (
            jnp.mean(diags.tstar_gb)
            + 1e6 * jnp.mean(diags.gpp_gb)
            + 1e-2 * jnp.sum(final_st.smcl)
        )

    x0 = (jnp.asarray(0.15), jnp.asarray(1.0), jnp.asarray(1.0))
    val, grads = jax.jit(jax.value_and_grad(loss_fn, argnums=(0, 1, 2)))(*x0)
    assert jnp.isfinite(val)

    eps = 1e-6
    for idx, g_ad in enumerate(grads):
        assert jnp.isfinite(g_ad), f"Non-finite gradient for arg {idx}"
        x_plus = list(x0)
        x_minus = list(x0)
        x_plus[idx] = x0[idx] + eps
        x_minus[idx] = x0[idx] - eps
        g_fd = (loss_fn(*x_plus) - loss_fn(*x_minus)) / (2.0 * eps)
        np.testing.assert_allclose(g_ad, g_fd, rtol=1e-4, atol=1e-6)


def test_full_parameter_pytree_grad_is_finite():
    """Verify jax.grad with respect to the entire JulesParams PyTree has zero NaNs."""
    cfg = default_config(n_snow_layers=3)
    params = default_params(cfg)
    init_state = default_state(params, cfg, t_init=284.0, sthu_init=0.60, snow_init=10.0)
    forcing = make_synthetic_forcing(n_steps=8, timestep=cfg.timestep, rain_rate=1e-4, snow_rate=1e-5)

    def objective(p):
        st, diags = simulate(init_state, forcing, p, cfg)
        return jnp.mean(diags.tstar_gb) + jnp.mean(diags.le_gb) + 1e5 * jnp.mean(diags.gpp_gb) + jnp.mean(st.t_soil)

    param_grads = jax.jit(jax.grad(objective))(params)
    for path, leaf in jax.tree_util.tree_leaves_with_path(param_grads):
        assert jnp.all(jnp.isfinite(leaf)), f"NaN/Inf gradient at {path}"
