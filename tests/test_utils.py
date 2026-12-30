"""Tests for jules_jax.utils (safe math primitives, qsat, tridiagonal solver)."""

import jax
import jax.numpy as jnp
import numpy as np

from jules_jax.constants import TM
from jules_jax.utils import (
    dqsat_dt,
    qsat,
    qsat_wat,
    safe_div,
    safe_log,
    safe_pow,
    safe_sqrt,
    solve_tridiagonal,
)


def test_safe_primitives_have_finite_gradients_at_singularities():
    for x in [0.0, -1.0, 1e-40, 2.5]:
        x_arr = jnp.asarray(x)
        assert jnp.isfinite(jax.grad(safe_sqrt)(x_arr))
        assert jnp.isfinite(jax.grad(safe_log)(x_arr))
        assert jnp.isfinite(jax.grad(lambda v: safe_pow(v, 0.5))(x_arr))
        assert jnp.isfinite(jax.grad(lambda v: safe_div(1.0, v))(x_arr))


def test_qsat_physical_benchmarks_and_monotonicity():
    p = jnp.asarray(101325.0)
    # At 0 deg C and 101325 Pa, saturation vapour pressure ~611 Pa -> qsat ~0.00378 kg/kg
    q0 = qsat(jnp.asarray(TM), p)
    np.testing.assert_allclose(q0, 0.00378, rtol=0.015)

    # At 20 deg C and 101325 Pa, es ~2338 Pa -> qsat ~0.0145 kg/kg
    q20 = qsat(jnp.asarray(TM + 20.0), p)
    np.testing.assert_allclose(q20, 0.01455, rtol=0.015)

    # Below 0 deg C, saturation over ice (qsat) < saturation over supercooled water (qsat_wat)
    t_cold = jnp.asarray(TM - 15.0)
    assert qsat(t_cold, p) < qsat_wat(t_cold, p)

    # Strictly monotonically increasing with temperature
    temps = jnp.linspace(230.0, 320.0, 50)
    qs = qsat(temps, jnp.full_like(temps, p))
    assert jnp.all(jnp.diff(qs) > 0.0)


def test_dqsat_dt_matches_finite_differences():
    p = jnp.asarray(100000.0)
    t = jnp.array([255.0, 270.0, 285.0, 300.0])
    dq_ad = dqsat_dt(t, jnp.full_like(t, p))
    eps = 1e-5
    dq_fd = (qsat(t + eps, p) - qsat(t - eps, p)) / (2.0 * eps)
    np.testing.assert_allclose(dq_ad, dq_fd, rtol=1e-6)


def test_tridiagonal_solver_exact_and_differentiable():
    a = jnp.array([0.0, -0.3, -0.4, -0.2])
    b = jnp.array([2.0, 2.5, 3.0, 1.8])
    c = jnp.array([-0.5, -0.2, -0.6, 0.0])
    d = jnp.array([1.0, 2.0, -1.5, 0.7])

    x = solve_tridiagonal(a, b, c, d)
    mat = jnp.diag(b) + jnp.diag(a[1:], k=-1) + jnp.diag(c[:-1], k=1)
    x_ref = jnp.linalg.solve(mat, d)
    np.testing.assert_allclose(x, x_ref, atol=1e-12)

    # Verify gradient w.r.t. RHS d matches matrix inverse transpose
    grad_d = jax.grad(lambda rhs: jnp.sum(solve_tridiagonal(a, b, c, rhs) ** 2))(d)
    grad_ref = jax.grad(lambda rhs: jnp.sum(jnp.linalg.solve(mat, rhs) ** 2))(d)
    np.testing.assert_allclose(grad_d, grad_ref, atol=1e-11)
