"""Differentiable numerical utilities and thermodynamic functions for JULES-JAX.

Implements:
- NaN-safe math primitives (``safe_sqrt``, ``safe_div``, ``safe_pow``, ``safe_log``)
  using the double-where pattern so reverse-mode ``jax.grad`` never produces ``0 * inf = NaN``.
- Smooth WMO Goff-Gratch saturation vapour pressure & specific humidity (``qsat``,
  ``qsat_wat``, ``dqsat_dt``) matching JULES ``qsat_mod.F90`` + Gill (1982) air enhancement
  factor ``fsubw``.
- Differentiable tridiagonal linear solver (Thomas algorithm via ``jax.lax.scan``)
  with optional JULES-style box limits (matching ``gauss_jls_mod.F90``).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from jules_jax.constants import (
    ONE_MINUS_EPSILON,
    REPSILON,
    TM,
)

Array = jax.Array


# ---------------------------------------------------------------------------
# NaN-safe differentiable primitives (double-where pattern)
# ---------------------------------------------------------------------------
def safe_sqrt(x: Array, eps: float = 1e-30) -> Array:
    """Differentiable ``sqrt(max(x, 0))`` with finite gradient at ``x <= 0``."""
    pos = x > eps
    safe_x = jnp.where(pos, x, 1.0)
    return jnp.where(pos, jnp.sqrt(safe_x), 0.0)


def safe_div(num: Array, den: Array, eps: float = 1e-30, fill: float = 0.0) -> Array:
    """Differentiable division returning ``fill`` when ``|den| <= eps``."""
    valid = jnp.abs(den) > eps
    safe_den = jnp.where(valid, den, 1.0)
    return jnp.where(valid, num / safe_den, fill)


def safe_pow(base: Array, exp: Array, eps: float = 1e-30, fill: float = 0.0) -> Array:
    """Differentiable power ``base ** exp`` safe at ``base <= eps``."""
    valid = base > eps
    safe_base = jnp.where(valid, base, 1.0)
    return jnp.where(valid, jnp.power(safe_base, exp), fill)


def safe_log(x: Array, eps: float = 1e-30) -> Array:
    """Differentiable ``log(max(x, eps))`` with finite gradient everywhere."""
    return jnp.log(jnp.maximum(x, eps))


# ---------------------------------------------------------------------------
# Saturation vapour pressure & specific humidity (qsat_mod.F90)
# ---------------------------------------------------------------------------
def _es_water_goff_gratch(t: Array) -> Array:
    """WMO Goff-Gratch saturation vapour pressure over liquid water (Pa).

    Matches the WMO / Landolt-Bornstein (1987, p. 35) formula used to construct
    ``es_wat`` in JULES ``src/science/surface/qsat_data_mod.F90`` to ~1e-5 accuracy.
    """
    t_clamped = jnp.clip(t, 183.15, 373.15)
    t1 = 273.16  # Triple point of water (K)
    log10_e = (
        10.79574 * (1.0 - t1 / t_clamped)
        - 5.02800 * jnp.log10(t_clamped / t1)
        + 1.50475e-4 * (1.0 - jnp.power(10.0, -8.2969 * (t_clamped / t1 - 1.0)))
        + 0.42873e-3 * (jnp.power(10.0, 4.76955 * (1.0 - t1 / t_clamped)) - 1.0)
        + 0.78614
    )
    # Convert hPa -> Pa
    return jnp.power(10.0, log10_e) * 100.0


def _es_ice_goff_gratch(t: Array) -> Array:
    """WMO Goff-Gratch saturation vapour pressure over ice (Pa).

    Matches the WMO / Landolt-Bornstein (1987, p. 35) formula used to construct
    ``es`` below 0 deg C in JULES ``src/science/surface/qsat_data_mod.F90``.
    """
    t_clamped = jnp.clip(t, 173.15, 273.16)
    t1 = 273.16  # Triple point of water (K)
    ratio = t1 / t_clamped
    log10_e = (
        -9.09685 * (ratio - 1.0)
        - 3.56654 * jnp.log10(ratio)
        + 0.87682 * (1.0 - t_clamped / t1)
        + 0.78614
    )
    return jnp.power(10.0, log10_e) * 100.0


def _fsubw(t: Array, p: Array) -> Array:
    """Gill (1982) Eq. A4.7 enhancement factor for moist air (from qsat_mod.F90)."""
    dt = t - TM
    return 1.0 + 1.0e-8 * p * (4.5 + 6.0e-4 * dt * dt)


def qsat_wat(t: Array, p: Array) -> Array:
    """Saturation specific humidity over liquid water (kg/kg), matching JULES ``qsat_wat``.

    Args:
        t: Temperature (K).
        p: Pressure (Pa).

    Returns:
        Saturation specific humidity (kg H2O / kg moist air).
    """
    es = _es_water_goff_gratch(t) * _fsubw(t, p)
    denom = jnp.maximum(p, es) - ONE_MINUS_EPSILON * es
    return (REPSILON * es) / denom


def qsat(t: Array, p: Array) -> Array:
    """Saturation specific humidity over water (T > TM) and ice (T <= TM) (kg/kg).

    Matches JULES ``qsat_mod.F90::qsat`` using Landolt-Bornstein (1987) WMO
    Goff-Gratch vapour pressures and Gill (1982) enhancement factor ``fsubw``.
    """
    es_w = _es_water_goff_gratch(t)
    es_i = _es_ice_goff_gratch(t)
    es_pure = jnp.where(t > TM, es_w, es_i)
    es = es_pure * _fsubw(t, p)
    denom = jnp.maximum(p, es) - ONE_MINUS_EPSILON * es
    return (REPSILON * es) / denom


def dqsat_dt(t: Array, p: Array) -> Array:
    """Exact derivative ``d(qsat)/dT`` (kg kg-1 K-1) via JAX autodiff (vectorized)."""
    t_arr, p_arr = jnp.broadcast_arrays(jnp.asarray(t), jnp.asarray(p))
    flat_t = t_arr.reshape(-1)
    flat_p = p_arr.reshape(-1)
    grad_fn = jax.vmap(jax.grad(qsat, argnums=0))
    return grad_fn(flat_t, flat_p).reshape(t_arr.shape)


# ---------------------------------------------------------------------------
# Differentiable tridiagonal solver (Thomas algorithm, matching gauss_jls_mod.F90)
# ---------------------------------------------------------------------------
def solve_tridiagonal(
    a: Array,
    b: Array,
    c: Array,
    d: Array,
    x_min: Array | None = None,
    x_max: Array | None = None,
) -> Array:
    """Solve a 1D tridiagonal linear system ``a_i x_{i-1} + b_i x_i + c_i x_{i+1} = d_i``.

    Fully compatible with ``jax.jit``, ``jax.vmap``, and ``jax.grad`` via
    ``jax.lax.scan`` (forward elimination + backward substitution).

    Args:
        a: Sub-diagonal of shape ``(N,)`` (``a[0]`` ignored).
        b: Main diagonal of shape ``(N,)``.
        c: Super-diagonal of shape ``(N,)`` (``c[-1]`` ignored).
        d: Right-hand side of shape ``(N,)``.
        x_min: Optional lower bound of shape ``(N,)`` applied during back-substitution.
        x_max: Optional upper bound of shape ``(N,)`` applied during back-substitution.

    Returns:
        Solution vector ``x`` of shape ``(N,)``.
    """
    n = b.shape[0]
    if n == 1:
        x0 = safe_div(d[0], b[0])
        if x_min is not None:
            x0 = jnp.maximum(x0, x_min[0])
        if x_max is not None:
            x0 = jnp.minimum(x0, x_max[0])
        return jnp.array([x0])

    # Forward sweep: eliminate sub-diagonal a
    b0 = b[0]
    c0_prime = safe_div(c[0], b0)
    d0_prime = safe_div(d[0], b0)

    def fwd_step(carry, inputs):
        c_prev, d_prev = carry
        ai, bi, ci, di = inputs
        denom = bi - ai * c_prev
        c_curr = safe_div(ci, denom)
        d_curr = safe_div(di - ai * d_prev, denom)
        return (c_curr, d_curr), (c_curr, d_curr)

    _, (c_rest, d_rest) = jax.lax.scan(
        fwd_step,
        (c0_prime, d0_prime),
        (a[1:], b[1:], c[1:], d[1:]),
    )

    c_prime = jnp.concatenate([c0_prime[None], c_rest])
    d_prime = jnp.concatenate([d0_prime[None], d_rest])

    # Backward substitution
    xn = d_prime[-1]
    if x_min is not None:
        xn = jnp.maximum(xn, x_min[-1])
    if x_max is not None:
        xn = jnp.minimum(xn, x_max[-1])

    has_min = x_min is not None
    has_max = x_max is not None
    xmin_rev = x_min[:-1][::-1] if has_min else jnp.zeros(n - 1, dtype=d.dtype)
    xmax_rev = x_max[:-1][::-1] if has_max else jnp.zeros(n - 1, dtype=d.dtype)

    def bwd_step(x_next, inputs):
        cp_i, dp_i, lo_i, hi_i = inputs
        x_i = dp_i - cp_i * x_next
        if has_min:
            x_i = jnp.maximum(x_i, lo_i)
        if has_max:
            x_i = jnp.minimum(x_i, hi_i)
        return x_i, x_i

    _, x_rev = jax.lax.scan(
        bwd_step,
        xn,
        (c_prime[:-1][::-1], d_prime[:-1][::-1], xmin_rev, xmax_rev),
    )

    return jnp.concatenate([x_rev[::-1], xn[None]])
