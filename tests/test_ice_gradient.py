"""Reverse-mode gradient of the ice routine wrt air temperature stays finite
in open water (Hi = Hs = 0, Tair > 0) -- the case that made every at_factor
gradient NaN after ice-off (fixed 2026-12-17).

    python tests/test_ice_gradient.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import numpy as np  # noqa: E402
import jax  # noqa: E402
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

import jax_lakeModel_functions as J  # noqa: E402


def _ice(Tair, ice, Hi, Hs, u0=8.0):
    n = 10
    u = jnp.full(n, u0)
    area = jnp.linspace(1e6, 1e5, n + 1)
    out = J.ice_module(u, 3600.0, 0.5, area, Tair, 0.5, 10.0, 300.0, 300.0, 4.0, 101325.0, 80.0, 0.0,
                       1.0, ice, 0.8, 4.0, 250.0, Hi, Hs, 0.0, 0.97)
    return jnp.sum(out[0]) + out[1] + out[2]


def test_open_water_gradient_finite():
    for Tair in (5.0, 0.5, -2.0):
        g = jax.grad(_ice)(Tair, False, 0.0, 0.0)
        assert np.isfinite(float(g)), (Tair, g)
    g_ice = jax.grad(_ice)(-5.0, True, 0.4, 0.05, u0=1.0)
    assert np.isfinite(float(g_ice)) and float(g_ice) != 0.0
    print("OK  d(ice_module)/d(Tair) finite in open water (Tair 5, 0.5, -2 degC) and under ice")


if __name__ == "__main__":
    test_open_water_gradient_finite()
    print("OK: ice gradient")
