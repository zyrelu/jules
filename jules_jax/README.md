# JULES-JAX

`jules_jax` is a differentiable Python/JAX implementation of the core standalone land-surface physics engine ported from **JULES vn8.3** (Joint UK Land Environment Simulator). The original Fortran source code in `src/` is preserved verbatim as a reference.

## Features

- **End-to-end differentiable**: Compatible with `jax.jit`, `jax.vmap`, `jax.grad`, `jax.value_and_grad`, and `jax.lax.scan`, with `float64` support and NaN-safe math primitives (`safe_sqrt`, `safe_div`, `safe_pow`, `safe_log`).
- **PyTree architecture**: Typed immutable PyTree dataclasses (`JulesConfig`, `JulesParams`, `JulesState`, `Forcing`, `Diagnostics`) initialized with official JULES vn8.3 GL4 parameters (5 PFTs, 4 non-veg tiles, 4 soil layers, 0 or multi-layer snowpack).
- **Core physics modules** mapped directly to JULES vn8.3 Fortran sources:

| JAX Module | Ported JULES vn8.3 Fortran Modules |
|---|---|
| `jules_jax/constants.py` | `planet_constants_mod_jls`, `water_constants_mod_jls`, `csigma_mod`, `ccarbon_mod`, `c_rmol_mod`, `jules_surface_mod`, `jules_soil_mod`, `jules_snow_mod` |
| `jules_jax/utils.py` | `qsat_mod` (WMO Goff-Gratch + Gill `fsubw`), `gauss_jls_mod` (differentiable Thomas tridiagonal solver) |
| `jules_jax/radiation.py` | `zenith_mod`, `albsnow_jls_mod` (Marshall 1989 + soot), `jules_land_albedo_jls_mod`, `calc_downward_rad_mod` |
| `jules_jax/vegetation.py` | `root_frac_jls_mod`, `smc_ext_jls_mod`, `cancap_jls`, `leaf_limits_mod` (Jacobs & Medlyn), `leaf_jls_mod` (Collatz C3/C4), `sf_stom_jls_mod` |
| `jules_jax/surface.py` | `calc_air_dens_jls_mod`, `sf_rib`, `phi_m_h` (Beljaars-Holtslag & Dyer-Hicks), `fcdch`, `sf_resist_jls`, `sf_flux_mod`, `sf_melt_jls`, `sf_evap_jls` |
| `jules_jax/soil.py` | `hyd_con_ch_mod`, `hyd_con_vg_jls_mod`, `darcy_ch_mod`, `darcy_vg_jls_mod`, `sieve_jls_mod`, `frunoff_jls_mod`, `soil_hyd_jls_mod`, `heat_con_jls_mod` (methods 1–3), `soil_htc_jls_mod` |
| `jules_jax/snow.py` | `snowtherm_mod` (Yen 1981 & Calonne 2011), `compactsnow_mod`, `snowgrain_mod` (Marshall 1989 & Taillandier 2007), `snowpack_mod`, `snow_mod` |
| `jules_jax/model.py` | `standalone_control_mod` (4-stage timestepping loop + `lax.scan` driver) |

## Quickstart

```python
import jax
import jax.numpy as jnp
import jules_jax as jj

jj.enable_x64(True)

cfg = jj.default_config(n_snow_layers=3, l_vg_soil=False)
params = jj.default_params(cfg)
state0 = jj.default_state(params, cfg, t_init=285.0, sthu_init=0.65)
forcing = jj.make_synthetic_forcing(n_steps=48, timestep=cfg.timestep)

# 1. JIT-compiled multi-step simulation via lax.scan
run_sim = jax.jit(lambda st, f, p: jj.simulate(st, f, p, cfg))
final_state, diags = run_sim(state0, forcing, params)

# 2. Batch across gridpoints / ensembles via vmap
batch_states = jax.vmap(lambda t: jj.default_state(params, cfg, t_init=t))(
    jnp.linspace(278.0, 294.0, 8)
)
batch_final, batch_diags = jax.jit(jax.vmap(lambda st: jj.simulate(st, forcing, params, cfg)))(
    batch_states
)

# 3. Differentiate through the entire simulation w.r.t. all model parameters
def loss_fn(p):
    st, d = jj.simulate(state0, forcing, p, cfg)
    return jnp.mean(d.tstar_gb) + 1e5 * jnp.mean(d.gpp_gb)

grads = jax.jit(jax.grad(loss_fn))(params)
```

## Running Tests

```bash
PYTHONPATH=. pytest -v
```
