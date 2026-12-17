"""Tests for the 2026-12-16 changes: volumetric NPP
(independent of layer thickness), NPP light with sw_factor, and the O2
Schmidt number from surface water temperature. Run: python tests/test_npp_gas.py"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np  # noqa: E402
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from jax import lax  # noqa: E402

import jax_lakeModel_functions as J  # noqa: E402


def _total_npp(dx, depth_max=10.0, kd=0.6, Jsw=500.0):
    n = int(round(depth_max / dx))
    depth = (np.arange(n) + 0.5) * dx
    area = 1e6 * (1 - depth / 12.0)
    vol = area * dx
    H = 0.9 * Jsw * np.exp(-kd * depth)
    u = np.full(n, 20.0)
    npp = J.compute_npp(jnp.asarray(u), jnp.asarray(vol), jnp.asarray(H), 30.0, 1.08,
                        P_max=3e-6, alpha_P=0.06)
    return float(jnp.sum(npp))


def test_npp_independent_of_layer_thickness():
    t = {dx: _total_npp(dx) for dx in (1.0, 0.5, 0.25, 0.1)}
    ref = t[0.1]
    for dx, v in t.items():
        assert abs(v / ref - 1) < 0.03, (dx, v / ref)
    print("OK  whole-lake NPP vs layer thickness (relative to dx = 0.1 m): "
          + ", ".join(f"dx {dx:g} m {v / ref:.3f}" for dx, v in t.items()))


def test_schmidt_uses_water_temperature():
    n = 10
    area = jnp.linspace(1e6, 1e5, n + 1); vol = J.layer_mean_area(area) * 0.5   # interface areas
    o2 = vol * 8.0
    base = dict(area=area, volume=vol, dt=3600.0, altitude=100.0, ice=False, Pa=101325.0, Uw=5.0,
                theta_sod=1.08, f_sod=0.0, d_thick=1e-3)
    def flux(Tw, Ta):
        u = jnp.full(n, Tw)
        return float(J.oxygen_boundary_step(u, o2, Tair=Ta, **base)[1])
    assert flux(15.0, 0.0) == flux(15.0, 25.0)            # air temperature no longer matters
    k_cold = float(J.k600_to_kgas_o2(1.0, 5.0)); k_warm = float(J.k600_to_kgas_o2(1.0, 25.0))
    assert k_warm > k_cold                                 # lower Schmidt number in warm water
    print(f"OK  O2 gas transfer independent of air temperature; k_O2/k600 at 5/25 degC water {k_cold:.3f}/{k_warm:.3f}")


def test_sw_factor_scales_npp_light():
    import windows as W
    S = W.build_setup(os.path.join(ROOT, "Ravn"), record_end="1989-06-20", load_obs=False)
    i0 = 24 * 160 + 12                                     # a June noon
    Fs = {k: jnp.asarray(v[:i0]) for k, v in S["forcing"].items()}
    s0, _ = jax.jit(lambda s: lax.scan(lambda s, f: (J.full_step(s, f, S["geom"], S["params"])[0], None), s, Fs))(S["s0"])
    f = {k: jnp.asarray(v[i0]) for k, v in S["forcing"].items()}
    npp = {sw: float(jnp.sum(J.full_step(s0, f, S["geom"], dict(S["params"], sw_factor=sw))[1]["npp"])) for sw in (1.0, 0.5)}
    assert npp[0.5] < npp[1.0] and npp[1.0] > 0
    print(f"OK  NPP light uses sw_factor: noon NPP with sw_factor 0.5 / 1.0 = {npp[0.5] / npp[1.0]:.3f}")


if __name__ == "__main__":
    test_npp_independent_of_layer_thickness()
    test_schmidt_uses_water_temperature()
    test_sw_factor_scales_npp_light()
    print("OK: NPP and gas exchange")
