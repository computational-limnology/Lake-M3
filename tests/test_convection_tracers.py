"""Tests for convection_step mixing O2/DOC/POC with temperature (2026-12-14). Run: python tests/test_convection_tracers.py"""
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


def _profile():
    rng = np.random.default_rng(3)
    nx = 40
    u = np.linspace(3.0, 6.0, nx) + rng.normal(0, 0.4, nx)        # around 4 degC: many unstable steps
    vol = np.linspace(8e5, 3e4, nx)
    return jnp.asarray(u), jnp.asarray(vol), rng


def test_tracers_follow_temperature_merges():
    u, vol, rng = _profile()
    u_only = J.convection_step(u, vol)
    u2, (t_u, t_c, t_r) = J.convection_step(u, vol, tracers=(u, jnp.full_like(u, 2.5), jnp.asarray(rng.uniform(0, 9, u.shape[0]))))
    assert np.array_equal(np.asarray(u_only), np.asarray(u2))           # temperature unchanged by the new argument
    assert np.array_equal(np.asarray(t_u), np.asarray(u2))              # a tracer equal to T gets exactly T's merges
    assert np.allclose(np.asarray(t_c), 2.5, rtol=0, atol=1e-13)        # uniform tracer stays uniform
    c0 = rng.uniform(0, 9, u.shape[0])
    _, (c1,) = J.convection_step(u, vol, tracers=(jnp.asarray(c0),))
    assert np.isclose(float(jnp.sum(c1 * vol)), float(np.sum(c0 * np.asarray(vol))), rtol=1e-13)   # mass conserved
    assert not np.allclose(np.asarray(c1), c0)                          # and it does mix
    rho = np.asarray(J.calc_dens(u2))
    assert np.all(np.diff(rho) > -1e-3)
    print("OK  tracers get the same volume-weighted merges as temperature; mass conserved; T unchanged")


def test_full_step_o2_budget_closes():
    import windows as W
    S = W.build_setup(os.path.join(ROOT, "Ravn"), record_end="1989-12-31", load_obs=False)
    i0 = 24 * 300                                        # late October: overturn, convection active
    Fs = {k: jnp.asarray(v[:i0]) for k, v in S["forcing"].items()}
    s0, _ = jax.jit(lambda s: lax.scan(lambda s, f: (J.full_step(s, f, S["geom"], S["params"])[0], None), s, Fs))(S["s0"])
    F = {k: jnp.asarray(v[i0:i0 + 24 * 30]) for k, v in S["forcing"].items()}
    keys = ("o2_atm", "o2_sod", "o2_mix", "o2_diff", "o2_sedc", "o2_conv", "o2_bio")

    def step(s, f):
        ns, d = J.full_step(s, f, S["geom"], S["params"])
        return ns, (ns["o2"] - s["o2"], sum(d[k] for k in keys), jnp.abs(d["o2_conv"]).sum(), jnp.abs(d["conv_dT"]).max())
    _, (do2, terms, conv, cdt) = jax.jit(lambda s: lax.scan(step, s, F))(s0)
    do2, terms = np.asarray(do2), np.asarray(terms)
    assert np.allclose(do2, terms, rtol=1e-9, atol=1e-6 * np.abs(do2).max())
    assert float(np.asarray(conv).sum()) > 0 and float(np.asarray(cdt).max()) > 0
    print(f"OK  O2 budget closes with o2_conv (30 days from day 300; convection moved "
          f"{float(np.asarray(conv).sum()) / 1e3:.1f} kg O2 in {int((np.asarray(cdt) > 1e-9).sum())} active hours)")


if __name__ == "__main__":
    test_tracers_follow_temperature_merges()
    test_full_step_o2_budget_closes()
    print("OK: convection of tracers")
