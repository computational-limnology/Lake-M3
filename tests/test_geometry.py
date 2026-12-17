"""Layer geometry (2026-12-16): interface areas for
fluxes and lakebed contact, trapezoid layer volumes for storage.

    python tests/test_geometry.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import jax  # noqa: E402
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

import jax_lakeModel_functions as J  # noqa: E402

DT = 3600.0


def _lake(name):
    rc = pd.read_csv(os.path.join(ROOT, name, "run_config.csv"), header=None, index_col=0)[1]
    lc = pd.read_csv(os.path.join(ROOT, name, "lake_config.csv"), header=None, index_col=0)[1]
    hyps = os.path.join(ROOT, name, rc["hypso_ini_file"].strip())
    dx, nx = float(rc["dx"]), int(rc["nx"])
    return hyps, dx, nx, float(lc["outflow_depth"])


def test_layers_from_hypsography():
    for name in ("Ravn", "Mendota"):
        hyps, dx, nx, z_out = _lake(name)
        area, depth, vol, hw, af = J.hypsography_layers(hyps, dx, nx, outflow_depth=z_out)
        h = pd.read_csv(hyps)
        A_true = np.interp(np.arange(nx + 1) * dx, h.Depth_meter, h.Area_meterSquared)
        assert af.shape == (nx + 1,) and np.allclose(af, A_true)               # no artificial bottom
        assert np.allclose(vol, 0.5 * (af[:-1] + af[1:]) * dx)                 # trapezoid
        assert np.allclose(area * dx, vol) and np.allclose(depth, (np.arange(nx) + 0.5) * dx)
        assert np.isclose(hw.sum(), 1.0)
        A_sed = np.asarray(J.sediment_contact_area(jnp.asarray(af)))
        assert np.all(A_sed >= 0) and np.isclose(A_sed.sum(), af[0])             # lakebed = surface area
        print(f"OK  {name}: surface {af[0]:.4g} m2, bottom interface {af[-1]:.4g} m2, "
              f"volume {vol.sum():.4g} m3, lakebed contact sums to the surface area")


def test_grid_below_hypsography_raises():
    hyps, dx, nx, _ = _lake("Mendota")
    try:
        J.hypsography_layers(hyps, dx, nx + 4)
    except ValueError:
        print("OK  grid deeper than the hypsography is refused")
        return
    raise AssertionError("no error for a grid below the hypsography")


def test_diffusion_conserves_volume_weighted_mass():
    hyps, dx, nx, _ = _lake("Ravn")
    _, _, vol, _, af = J.hypsography_layers(hyps, dx, nx)
    rng = np.random.default_rng(0)
    kz = jnp.asarray(10 ** rng.uniform(-7, -3, nx))
    u = jnp.asarray(rng.uniform(4, 22, nx)); c = jnp.asarray(rng.uniform(0, 12, nx))
    u1, o1, d1, l1 = J.diffusion_step_wq(u, c, c, c, kz, jnp.asarray(af), dx, DT)
    for x0, x1 in ((u, u1), (c, o1)):
        m0, m1 = float(jnp.sum(x0 * vol)), float(jnp.sum(x1 * vol))
        assert abs(m1 / m0 - 1) < 1e-13, m1 / m0 - 1
    # the old pairing (layer-centre areas for storage, A_top volumes for mass) did not
    A_old = 0.5 * (af[:-1] + af[1:])
    print(f"OK  diffusion conserves sum(V C) to 1e-13 (layer mean area = V/dx: "
          f"{np.allclose(A_old * dx, vol)})")


def test_deposition_follows_lakebed_contact():
    hyps, dx, nx, _ = _lake("Ravn")
    _, _, vol, _, af = J.hypsography_layers(hyps, dx, nx)
    vol, af = jnp.asarray(vol), jnp.asarray(af)
    kz = jnp.full(nx, 1e-6)
    P = vol * 0.5
    r, l, dr, dl = J.poc_settling_step(P, P, kz, 0.7 / 86400, 0.07 / 86400, dx, DT, vol, area_face=af)
    A_sed = np.asarray(J.sediment_contact_area(af))
    for old, new, dep in ((P, r, dr), (P, l, dl)):
        assert np.isclose(float(jnp.sum(old - new)), float(jnp.sum(dep)), rtol=1e-10)   # mass closes
        assert np.all(np.asarray(dep)[A_sed == 0] == 0)                                   # none without lakebed
    n0 = int(np.sum(A_sed == 0))
    print(f"OK  deposition closes the POC balance and lands only where layers touch the lakebed "
          f"({n0} layers without lakebed contact)")


if __name__ == "__main__":
    test_layers_from_hypsography()
    test_grid_below_hypsography_raises()
    test_diffusion_conserves_volume_weighted_mass()
    test_deposition_follows_lakebed_contact()
    print("OK: geometry")
