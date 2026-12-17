"""Tests for the POC settling scheme (Dhamotharan et al. 1981 / MyLake
tridiag_HAD_v11). Run: python tests/test_poc_settling.py"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np  # noqa: E402
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

import jax_lakeModel_functions as J  # noqa: E402

DX, DT = 0.5, 3600.0


def _matlab_spdiags(B, d, n):
    """MATLAB spdiags(B, d, n, n) for a square matrix: A(i, j) = B(j, k), j - i = d(k)."""
    A = np.zeros((n, n))
    for k, dk in enumerate(d):
        for j in range(n):
            i = j - dk
            if 0 <= i < n:
                A[i, j] = B[j, k]
    return A


def _mylake_matrix(kz, U):
    """MyLake v12 tridiag_HAD_v11 (az/cz/bz lines and Fi = spdiags(Gi,-1:1,Nz,Nz)'),
    with this model's face Peclet number U*dx/K_face."""
    n = len(kz)
    theta = U * DT / DX
    Pe = U * DX / (0.5 * (kz[:-1] + kz[1:]))
    az = np.r_[0.0, theta * (1 + 1 / (np.exp(Pe) - 1))]      # coefficient for i-1
    cz = np.r_[theta / (np.exp(Pe) - 1), 0.0]                # coefficient for i+1
    bz = 1 + az + cz
    bz[0] = 1 + theta + cz[0]
    bz[-1] = 1 + az[-1]
    Gi = np.column_stack([-cz, bz, -az])
    return _matlab_spdiags(Gi, [-1, 0, 1], n).T


def test_matches_mylake():
    rng = np.random.default_rng(0)
    n = 40
    kz = 10 ** rng.uniform(-7, -4, n)
    C = rng.uniform(0, 2, n)
    for U in (0.07 / 86400, 0.7 / 86400, 5 / 86400):
        ref = np.linalg.solve(_mylake_matrix(kz, U), C)
        new, _ = J.settle_concentration(jnp.asarray(C), jnp.asarray(kz), U, DX, DT)
        assert np.allclose(np.asarray(new), ref, rtol=1e-11, atol=1e-14), U
    print("OK  settle_concentration == MyLake tridiag_HAD_v11 (with its transpose) for 3 settling speeds")


def test_downward_and_bed_sink():
    n = 64
    kz = jnp.full(n, 1e-6)
    U = 0.7 / 86400
    C = jnp.zeros(n).at[30].set(1.0)
    step = jax.jit(lambda c: J.settle_concentration(c, kz, U, DX, DT)[0])
    for _ in range(240):
        C = step(C)
    C = np.asarray(C)
    com = (np.arange(n) * C).sum() / C.sum()
    assert 43 < com < 45, com          # 0.7 m/d * 10 d = 7 m = 14 cells down
    C = jnp.ones(n)
    for _ in range(24 * 30):
        C = step(C)
    C = np.asarray(C)
    assert C[0] < 1e-6 and C.sum() < 0.4 * n  # surface clears, mass leaves at the bed
    print(f"OK  pulse moves down (centre of mass cell {com:.1f} after 10 d, from 30); uniform profile drains through the bed")


def test_mass_closure_with_hypsography():
    rng = np.random.default_rng(1)
    n = 64
    area = np.linspace(1.7e6, 2e4, n)
    vol = area * DX
    kz = jnp.asarray(10 ** rng.uniform(-7, -4, n))
    pr, pl = jnp.asarray(rng.uniform(0, 1, n) * vol), jnp.asarray(rng.uniform(0, 1, n) * vol)
    r, l, dr, dl = J.poc_settling_step(pr, pl, kz, 0.7 / 86400, 0.07 / 86400, DX, DT, jnp.asarray(vol))
    for old, new, dep in ((pr, r, dr), (pl, l, dl)):
        lost = float(jnp.sum(old) - jnp.sum(new))
        assert np.isclose(lost, float(jnp.sum(dep)), rtol=1e-10), (lost, float(jnp.sum(dep)))
        assert np.all(np.isfinite(np.asarray(new)))
    print(f"OK  deposition closes the mass balance exactly (refractory {float(jnp.sum(dr)):.3e} g, "
          f"labile {float(jnp.sum(dl)):.3e} g per step)")


def test_gradient_finite():
    n = 32
    vol = jnp.linspace(8e5, 4e4, n)
    kz = jnp.full(n, 1e-6)
    P = vol * 0.5

    def f(w):
        r, l, dr, dl = J.poc_settling_step(P, P, kz, w, w, DX, DT, vol)
        return jnp.sum(dr) + jnp.sum(r[-5:])
    g = float(jax.grad(f)(0.5 / 86400))
    assert np.isfinite(g) and g > 0
    print(f"OK  gradient of deposition wrt settling speed finite and positive ({g:.3e})")


if __name__ == "__main__":
    test_matches_mylake()
    test_downward_and_bed_sink()
    test_mass_closure_with_hypsography()
    test_gradient_finite()
    print("OK: POC settling")
