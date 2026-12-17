"""Tests for the depth-based surface-layer weight of the richardson_seiche
closure (params sbl_from_mld / sbl_width_cells; closure_surface_weight).
Run: python tests/test_sbl_from_mld.py"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jax import lax  # noqa: E402

import windows as W  # noqa: E402
import jax_lakeModel_functions as J  # noqa: E402

S = None


def _setup(days=10, start_day=180):
    global S
    if S is None:
        S = W.build_setup(os.path.join(ROOT, "Ravn"), record_end="1989-08-31", load_obs=False)
        assert S["params"]["diffusion_method"] == "richardson_seiche"
    i0 = 24 * start_day
    p0 = dict(S["params"], sbl_from_mld=0.0)
    Fs = {k: jnp.asarray(v[:i0]) for k, v in S["forcing"].items()}
    s0, _ = jax.jit(lambda s: lax.scan(lambda s, f: (J.full_step(s, f, S["geom"], p0)[0], None), s, Fs))(S["s0"])
    F = {k: jnp.asarray(v[i0:i0 + 24 * days]) for k, v in S["forcing"].items()}
    return s0, F


def _params(flag, cells=0.5):
    return dict(S["params"], sbl_from_mld=float(flag), sbl_width_cells=float(cells))


def _run(s0, F, p, keys=("kz_process", "mix_mld", "ri_process")):
    def step(s, f):
        ns, d = J.full_step(s, f, S["geom"], p)
        return ns, dict({k: d[k] for k in keys}, u=ns["u"])
    return jax.jit(lambda s: lax.scan(step, s, F))(s0)[1]


def test_off_is_bit_identical():
    """sbl_from_mld = 0 reproduces the original density-threshold weight exactly."""
    s0, F = _setup()
    ref = _run(s0, F, _params(0))
    orig = J.closure_surface_weight
    J.closure_surface_weight = lambda rho, depth, dx, drho, width, *a, **k: J.surface_layer_weight(rho, drho, width)
    try:
        old = _run(s0, F, _params(0))
    finally:
        J.closure_surface_weight = orig
    for k in ("u", "kz_process"):
        assert np.array_equal(np.asarray(ref[k]), np.asarray(old[k])), k
    print("OK  sbl_from_mld = 0 bit-identical to the density-threshold weight")


def test_h_equals_entrainment_mld():
    """The closure's h (first stable step of the post-entrainment density) is
    mixing_step's mixed-layer depth in every step."""
    s0, F = _setup()
    orig = J.compute_eddy_diffusivity

    def wrapped(method, rho, depth, *a, **k):
        kz, ri = orig(method, rho, depth, *a, **k)
        dx = depth[1] - depth[0]
        return kz, J.stable_layer_top_depth(rho, depth, dx) * jnp.ones_like(ri)
    J.compute_eddy_diffusivity = wrapped
    try:
        d = _run(s0, F, _params(1))
    finally:
        J.compute_eddy_diffusivity = orig
    h = np.asarray(d["ri_process"])[:, 0]
    mld = np.asarray(d["mix_mld"])
    assert np.allclose(h, mld, rtol=0, atol=1e-12), np.abs(h - mld).max()
    print(f"OK  closure h == mix_mld in all {len(h)} steps (mean {h.mean():.2f} m)")


def test_on_acts_finite_and_differentiable():
    s0, F = _setup()
    r0 = _run(s0, F, _params(0))
    r1 = _run(s0, F, _params(1))
    u0, u1 = np.asarray(r0["u"]), np.asarray(r1["u"])
    assert np.all(np.isfinite(u1)) and np.all(np.isfinite(np.asarray(r1["kz_process"])))
    assert not np.array_equal(u0, u1)
    s0b, Fb = _setup(days=3)
    depth = np.asarray(S["geom"]["depth"])
    sel = jnp.asarray((depth >= 3) & (depth < 10))

    def f_of(kmax, cells):
        p = _params(1)
        p["k_max"] = kmax
        p["sbl_width_cells"] = cells

        def step(s, f):
            return J.full_step(s, f, S["geom"], p)[0], None
        s, _ = lax.scan(step, s0b, Fb)
        return jnp.sum(jnp.where(sel, s["u"], 0.0)) / jnp.sum(sel)

    g = jax.jit(jax.grad(f_of, argnums=(0, 1)))(S["params"]["k_max"], 0.5)
    g = [float(x) for x in g]
    assert all(np.isfinite(g)), g
    print(f"OK  on: runs finite, differs from off (max |dT| {np.abs(u1 - u0).max():.3f} degC over 10 d); "
          f"grad T(3-10 m) wrt k_max {g[0]:+.3e}, wrt sbl_width_cells {g[1]:+.3e}")


if __name__ == "__main__":
    test_off_is_bit_identical()
    test_h_equals_entrainment_mld()
    test_on_acts_finite_and_differentiable()
    print("OK: depth-based surface-layer weight")
