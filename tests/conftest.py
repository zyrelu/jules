"""Pytest configuration enabling float64 precision in JAX for all tests."""

import jax

jax.config.update("jax_enable_x64", True)
