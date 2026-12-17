"""Tests for the sediment organic carbon pool (sediment_carbon_step) and the
bottom-layer reactions in prodcons_step.
Run: python tests/test_sediment_carbon.py"""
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

DT = 3600.0
K_M, K_B, THETA, KH = 0.01 / 86400, 0.001 / 86400, 1.11, 0.5


def _geom(n=30):
    area = jnp.linspace(1.7e6, 2e4, n + 1)          # interface areas (nx+1)
    return area, J.layer_mean_area(area) * 0.5


def test_unit_balances():
    area, vol = _geom()
    n = vol.shape[0]
    rng = np.random.default_rng(0)
    S = jnp.asarray(rng.uniform(5, 50, n)); dep = jnp.asarray(rng.uniform(0, 2e3, n))
    o2 = vol * jnp.asarray(rng.uniform(0, 12, n)).at[3].set(0.0).at[4].set(0.01)
    u = jnp.asarray(rng.uniform(4, 22, n))
    S1, o2n, d = J.sediment_carbon_step(S, dep, o2, u, vol, area, DT, K_M, K_B, THETA, KH)
    A = J.sediment_contact_area(area)
    lhs = S * A + dep; rhs = S1 * A + d["sed_min"] + d["sed_burial"]
    assert np.allclose(np.asarray(lhs), np.asarray(rhs), rtol=1e-12)                       # carbon closes
    assert np.allclose(np.asarray(o2n - o2), -32 / 12 * np.asarray(d["sed_min"]), rtol=1e-12)  # O2 = 32/12 C
    assert float(d["sed_min"][3]) == 0.0                                                 # no O2 -> no mineralization
    assert np.all(np.asarray(o2n) >= (1 - J._SEDC_O2_CAP) * np.asarray(o2) - 1e-9)        # cap holds
    # warmer -> faster
    _, _, dw = J.sediment_carbon_step(S, dep, vol * 8.0, jnp.full(n, 20.0), vol, area, DT, K_M, K_B, THETA, KH)
    _, _, dc = J.sediment_carbon_step(S, dep, vol * 8.0, jnp.full(n, 5.0), vol, area, DT, K_M, K_B, THETA, KH)
    assert np.all(np.asarray(dw["sed_min"]) > np.asarray(dc["sed_min"]))
    print("OK  carbon and O2 balances close; no mineralization without O2; O2 cap; temperature dependence")


def test_steady_state():
    area, vol = _geom(10)
    A = J.sediment_contact_area(area)
    dep_areal = 37.0 / (365 * 24)                         # g C m-2 per hour (Ravn mean)
    dep = dep_areal * A
    o2 = vol * 10.0; u = jnp.full(10, 8.0)
    step = jax.jit(lambda S: J.sediment_carbon_step(S, dep, o2, u, vol, area, DT, K_M, K_B, THETA, KH)[0])
    S = jnp.zeros(10)
    S = lax.fori_loop(0, 24 * 365 * 8, lambda i, s: step(s), S)
    k_m = K_M * THETA ** (8 - 20) * 10 / (KH + 10)
    S_ss = dep_areal / DT / (k_m + K_B)
    assert np.allclose(np.asarray(S), S_ss, rtol=2e-3), (float(S[0]), S_ss)
    print(f"OK  steady state S = dep/(k_m + k_b) = {S_ss:.1f} g C m-2 at 8 degC, 10 mg/L O2 "
          f"(burial efficiency {K_B / (k_m + K_B):.0%})")


def test_full_step_budgets_and_bottom_layer():
    import windows as W
    S0 = W.build_setup(os.path.join(ROOT, "Ravn"), record_end="1989-12-31", load_obs=False)
    assert "sedc" in S0["s0"] and list(S0["s0"].keys())[-1] == "sedc"
    i0 = 24 * 180
    Fs = {k: jnp.asarray(v[:i0]) for k, v in S0["forcing"].items()}
    run = jax.jit(lambda s, F: lax.scan(lambda s, f: (J.full_step(s, f, S0["geom"], S0["params"])[0], None), s, F))
    s0, _ = run(S0["s0"], Fs)
    F = {k: jnp.asarray(v[i0:i0 + 24 * 30]) for k, v in S0["forcing"].items()}
    A = J.sediment_contact_area(S0["geom"]["area_face"])
    o2keys = ("o2_atm", "o2_sod", "o2_mix", "o2_diff", "o2_sedc", "o2_conv", "o2_bio")

    def step(s, f):
        ns, d = J.full_step(s, f, S0["geom"], S0["params"])
        return ns, (ns["o2"] - s["o2"], sum(d[k] for k in o2keys),
                    jnp.sum(d["dep_pocr"] + d["dep_pocl"]), jnp.sum(d["sed_min"]), jnp.sum(d["sed_burial"]),
                    d["o2_bio"][-1], d["o2_sedc"])
    s1, (do2, terms, dep, mn, bur, bio_bot, o2s) = jax.jit(lambda s: lax.scan(step, s, F))(s0)
    do2, terms = np.asarray(do2), np.asarray(terms)
    assert np.allclose(do2, terms, rtol=1e-9, atol=1e-6 * np.abs(do2).max())
    dS = float(jnp.sum((s1["sedc"] - s0["sedc"]) * A))
    assert np.isclose(float(dep.sum()), dS + float(mn.sum()) + float(bur.sum()), rtol=1e-9)
    assert np.any(np.asarray(bio_bot) != 0.0)
    print(f"OK  full_step: O2 budget closes with o2_sedc; 30 summer days: deposited {float(dep.sum())/1e6:.2f} t C, "
          f"mineralized {float(mn.sum())/1e6:.2f}, buried {float(bur.sum())/1e6:.3f}, pool change {dS/1e6:+.2f}; "
          f"pool O2 demand {-float(np.asarray(o2s).sum())/1e6:.2f} t O2; bottom layer now reacts")


if __name__ == "__main__":
    test_unit_balances()
    test_steady_state()
    test_full_step_budgets_and_bottom_layer()
    print("OK: sediment organic carbon")
