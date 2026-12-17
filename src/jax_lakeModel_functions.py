"""
JAX port of the Lake-M3 vertical 1D lake model.

SCOPE: this module ports the full chain of modules `run_wq_model()`
actually invokes (per timestep, in order):

    dynamic kd_light (from DOC/POC) -> OC river loading
      -> heating_module -> ice_module -> boundary_module_oxygen (O2 only)
      -> eddy_diffusivity_hendersonSellers
      -> diffusion_module_dAdK_v2 (temperature + O2 + DOCr + DOCl)
      -> advection_diffusion_module_mylake (POCr/POCl settling)
      -> mixing_module_minlake_RL (temperature + all 5 WQ tracers)
      -> convection_module (temperature only)
      -> prodcons_module_woDOCL (production/consumption reactions)
      -> hydrologic outflow (DOCr/DOCl/POCr/POCl only)

Phase 1 (temperature only: `temperature_step`/`run_temperature_model`) and
Phase 2 (full water quality: `full_step`/`run_full_model`) both live here;
Phase 1 is kept as-is (with its `kd_light` held constant) since it's a
useful, faster, already-validated standalone engine when WQ state isn't
needed. Everything is written in pure JAX (no in-place mutation, no
Python-level branching on traced values) so a whole multi-year
simulation can be `jax.jit`-compiled and differentiated end-to-end with
`jax.grad` / `jax.vjp`.

Known, documented simplifications relative to the numpy reference:

1. Iterative/while-loop constructs in the original code (the bulk
   sensible/latent heat Monin-Obukhov stability iteration, the wind
   mixing search loop, the convective-overturn bubble merge) do not have
   a statically-known number of iterations, which JAX's reverse-mode
   autodiff cannot differentiate through (`lax.while_loop` only supports
   forward-mode AD). Each is replaced with a fixed number of iterations
   (`lax.fori_loop`/`lax.scan`, unrolled at trace time) that is generous
   enough to reach the same fixed point in all realistic conditions.
   These bounds are exposed as keyword arguments so they can be
   tightened (for speed) or loosened (for extreme forcing) and are
   documented at each call site below.
2. `ice_module`'s `supercooled` state is threaded through the original
   code but never actually read back anywhere -- it is dropped from the
   JAX state here with no effect on results.
3. Several dead parameters/branches in the numpy reference that have no
   effect on any returned value (confirmed by reading, not assumed) are
   dropped here rather than faithfully-but-pointlessly reproduced:
   `boundary_module_oxygen`'s and `prodcons_module_woDOCL`'s `H`/`albedo`
   diagnostic recomputation (`prodcons_step` computes its own `H`,
   matching the formula, from the ice state), `da_dz`/`dv_da`/`sed_flux`/
   `do_consumption_old` in the O2 boundary flux (superseded by
   `sed_oxygen_loss` before being used), `IP`/`IP_m`/`growth`/`temp` in
   the production-consumption reaction (computed but never read), and
   `sw_to_par`'s and `LIGHTUSEBYPHOTOS`'s caller-supplied values (the
   reference silently shadows both with hardcoded constants inside
   `solve_mprk`).
4. `prodcons_module_woDOCL`'s reaction step loops `for dep in range(0,
   nx-1)` in the reference -- the bottom layer (`nx-1`) is never reached
   by the reaction step. This is very likely an off-by-one bug. It was
   reproduced here until 2026-12-14; `prodcons_step` now reacts in every
   layer including the bottom one.
5. `eddy_diffusivity_hendersonSellers` is called with a hardcoded
   latitude (43.100948) rather than the lake's configured latitude, in
   every `diffusion_method` branch of `run_wq_model` (line 4572) --
   reproduced here rather than "fixed" to the real latitude.
6. `eddy_diffusivity_hendersonSellers`'s Richardson-number term divides
   by `exp(-2*k_star*depth)`, which underflows to an exact float64 zero
   for deep/weakly-mixed columns (routine here: Ravn reaches 30+ m and
   winter winds push `k_star` into the tens). The *value* is unaffected
   (`Ri` legitimately saturates at +inf, which correctly drives `kz` to
   ~0), but the *gradient* is not: differentiating a ratio through an
   exact-zero denominator is a `0 * inf = NaN`, and this genuinely
   reproduced (not hypothetical -- see below) as a NaN partway through a
   `jax.grad` over a multi-month Ravn run. Fixed by clamping the decay
   exponent (`min(k_star*depth, 30)`) so the denominator stays a tiny
   but finite double; this changes `kz` by far less than float64
   noise at the depths/timesteps where it triggers, so it is a
   gradient-safety fix, not a value change.
7. `mixing_step`'s wind-mixing energy input, `KE0`, takes
   `sqrt(max(tau**3 / calc_dens(u[0]), 0.0))` where `tau` is the wind
   stress. On a genuinely calm hour (`Uw == 0.0` exactly -- routine in
   real hourly meteorology, not a corner case), `tau**3` is exactly 0,
   so the `sqrt` argument is exactly 0. The value is fine (no wind -> no
   mixing energy), but `sqrt`'s local derivative at exactly 0 is
   infinite, and `inf * 0 = NaN` regardless of the upstream derivative
   also being zero -- the same pattern as item 6, this time found via a
   NaN gradient at a real calm-wind Ravn timestep (~step 7961 of the
   2020-01-01 run). Fixed the same way: floor the `sqrt` argument at
   `1e-30` instead of `0.0` (changes `KE0` by ~1e-15 in the affected
   case -- physically negligible).

VALIDATION NOTES (see the project's validation scripts/conversation for
full detail): every function in this module (`calc_dens`,
`eddy_diffusivity_hendersonSellers`, `heating_module`, `ice_module`,
`diffusion_step(_wq)`, `mixing_step`, `convection_step`,
`oxygen_boundary_step`, `poc_settling_step`, `prodcons_step`,
`do_sat_calc`/`k_vachon`/`k600_to_kgas_o2`) matches its numpy counterpart
to floating-point precision (1e-8 to 1e-15) when tested in isolation
with identical inputs, and a single full `full_step` matches the
reference's per-iteration state to ~1e-8 given identical starting state.
Over a multi-day *coupled* run, however, the trajectories diverge by a
few percent (temperature/O2/DOC) to a few tens of percent (POC) of the
reference's typical magnitude. Tracing this down (see `mixing_step`'s
`zb` search) shows the cause: `mixing_step` picks the shallowest unstable
interface via `jnp.argmax` on a boolean mask, and in a weakly-stratified
water column (as this Ravn winter case mostly is) many interfaces sit
within floating-point noise of each other, so which one gets selected as
`zb` is genuinely sensitive to summation order -- `jnp.sum` (XLA) and
`np.sum` (numpy) need not accumulate in the same order, even though both
are equally valid floating-point reductions of the same formula. Since a
full-water-column redistribution happens whenever `zb` changes, tiny
(~1e-7) upstream differences occasionally cascade into a materially
different mixed profile within a handful of steps -- and the reference
model shows the same step-to-step volatility in its own `thermo_dep`
diagnostic, confirming this is a property of the physics (a hard,
discontinuous branch decision) rather than a discrepancy between the two
implementations. `jax.grad` remains well-defined and finite through this
-- `argmax`/`jnp.where` branch selection just contributes zero gradient
at the selection itself, which is the standard, expected subgradient
behavior for this kind of discrete decision.

Gradient horizon, revised: an earlier version of this module documented
a NaN gradient appearing somewhere between ~7500-8000 hourly steps into
a continuous `jax.grad` over the real Ravn forcing, and attributed it to
"accumulated sensitivity through chaotic mixing-branch flips" as an
inherent, unfixable property of the physics. Chasing it down properly
(prompted by needing a real fix rather than a workaround) found this
was wrong: the NaN at that specific horizon was item 7 above (a calm
wind hour), a concrete, fixable bug, not chaos-driven blowup. With items
6 and 7 both fixed, isolated ~2000-step windows spot-checked across the
*entire* multi-year Ravn record (steps 0, ~6000-8000, ~15000, ~28000,
~40000) all give finite gradients. That said, this is a spot-check, not
an exhaustive proof for every possible timestep/parameter combination --
there is no guarantee a third such singularity doesn't exist somewhere
unexplored. For that reason, `calibrate_M3_jax.py` still differentiates
via fixed-size chunked/truncated backpropagation through time (see its
module docstring) rather than one continuous multi-year `jax.grad`: it
costs nothing when gradients would have been fine anyway, and it caps
the blast radius (and the memory) if a future, undiscovered edge case
does turn up.

Everything below uses `jax.numpy` and is safe to `jax.jit` /
`jax.vmap` / `jax.grad`.
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax import lax

# ---------------------------------------------------------------------------
# Basic physics: density, radiation, bulk fluxes
# ---------------------------------------------------------------------------


def calc_dens(wtemp):
    """Water density from temperature (deg C). Vectorized, matches
    `calc_dens` in processBased_lakeModel_functions.py line 29."""
    wtemp = jnp.asarray(wtemp)
    return (
        999.842594
        + 6.793952e-2 * wtemp
        - 9.095290e-3 * wtemp ** 2
        + 1.001685e-4 * wtemp ** 3
        - 1.120083e-6 * wtemp ** 4
        + 6.536336e-9 * wtemp ** 5
    )


def longwave(cc, sigma, Tair, ea, emissivity, Jlw):
    """Incoming longwave radiation. Matches `longwave()` line 664."""
    Tair_k = Tair + 273.15
    p = 1.33 * ea / Tair_k
    Ea = 1.24 * (1 + 0.17 * cc ** 2) * p ** (1 / 7)
    return emissivity * Ea * sigma * Tair_k ** 4


def backscattering(emissivity, sigma, Twater, eps):
    """Outgoing longwave (backscattering). Matches `backscattering()` line 671."""
    Twater_k = Twater + 273.15
    return -1.0 * (eps * sigma * Twater_k ** 4)


def _psim(zeta):
    """Stability function for momentum, vectorized over `zeta`.
    Matches `PSIM()` line 680, rewritten as a `jnp.where` cascade so it
    is safe to trace/differentiate (no Python `if` on traced values).

    NOTE: every branch is fed a *clamped* copy of `zeta` so that its
    formula stays well-defined (no negative base to a fractional power,
    no division by exactly zero) even when that branch is not the one
    selected by the outer `jnp.where`. This matters because `jnp.where`'s
    gradient multiplies each branch's local Jacobian by 0/1 *after*
    computing it -- `0 * nan == nan`, so an unselected branch that is
    merely finite-valued but has a NaN/Inf local derivative would still
    poison the overall gradient."""
    zeta_neg = jnp.minimum(zeta, 0.0)  # keeps 1 - 16*zeta_neg >= 1, always a safe base
    X = (1 - 16 * zeta_neg) ** 0.25
    unstable = 2 * jnp.log((1 + X) / 2) + jnp.log((1 + X * X) / 2) - 2 * jnp.arctan(X) + jnp.pi / 2
    stable_far = jnp.log(jnp.abs(zeta) + 1e-12) - 0.76 * zeta - 12.093
    stable_mid = 0.5 / (zeta * zeta + 1e-12) - 4.25 / (zeta + 1e-12) - 7.0 * jnp.log(jnp.abs(zeta) + 1e-12) - 0.852
    stable_near = -5 * zeta
    stable = jnp.where(zeta > 10.0, stable_far, jnp.where(zeta > 0.5, stable_mid, stable_near))
    return jnp.where(zeta < 0.0, unstable, jnp.where(zeta > 0.0, stable, 0.0))


def _psite(zeta):
    """Stability function for sensible/latent heat. Matches `PSITE()` line 698.
    See the note in `_psim` about clamping every branch's input."""
    zeta_neg = jnp.minimum(zeta, 0.0)
    X = (1 - 16 * zeta_neg) ** 0.25
    unstable = 2 * jnp.log((1 + X * X) / 2)
    stable_far = jnp.log(jnp.abs(zeta) + 1e-12) - 0.76 * zeta - 12.093
    stable_mid = 0.5 / (zeta * zeta + 1e-12) - 4.25 / (zeta + 1e-12) - 7.0 * jnp.log(jnp.abs(zeta) + 1e-12) - 0.852
    stable_near = -5 * zeta
    stable = jnp.where(zeta > 10.0, stable_far, jnp.where(zeta > 0.5, stable_mid, stable_near))
    return jnp.where(zeta < 0.0, unstable, jnp.where(zeta > 0.0, stable, 0.0))


def bulk_fluxes(Tair, Twater, Uw, pa, RH, Cd=0.0013, z0_iters=50, l_iters=20):
    """Sensible + latent heat flux via the Monin-Obukhov bulk-transfer
    iteration. This single function replaces the near-duplicate
    `sensible()` (line 722) and `latent()` (line 890) -- both compute
    identical intermediate quantities (H and E) and only differ in
    which one they return, so we compute both once.

    The two `while` loops in the original (roughness-length iteration,
    then Monin-Obukhov length iteration capped at 20 in the reference
    too) are replaced with fixed-count `lax.fori_loop`s -- `z0_iters`
    and `l_iters` -- since JAX cannot reverse-mode-differentiate
    through a data-dependent-length `while_loop`. Both are contraction
    mappings that converge in a handful of iterations for realistic
    meteorology; the defaults are generous.

    Returns (sensible, latent), matching the sign convention of the
    original (`sensible()`/`latent()` both return the negative of the
    internally-computed H / E).
    """
    const_cp = 1005.0
    k_von = 0.41
    g = 9.81

    U_Z = jnp.where(Uw <= 0, 1e-3, Uw)
    T = jnp.where(Tair == 0, 1e-6, Tair)
    T0 = jnp.where(Twater == 0, 1e-6, Twater)
    Rh = RH
    p = pa / 100.0
    z = 2.0

    e_s = 6.11 * jnp.exp(17.27 * T / (237.3 + T))
    e_a = Rh * e_s / 100.0
    q_z = 0.622 * e_a / p
    e_sat = 6.11 * jnp.exp(17.27 * T0 / (237.3 + T0))
    q_s = 0.622 * e_sat / p
    L_v = 2.501e6 - 2370 * T0
    R_a = 287 * (1 + 0.608 * q_z)
    rho_a = 100 * p / (R_a * (T + 273.16))
    v = (1.0 / rho_a) * (4.94e-8 * T + 1.7184e-5)
    T_v = (T + 273.16) * (1 + 0.61 * q_z)

    u_star0 = U_Z * jnp.sqrt(0.00104 + 0.0015 / (1 + jnp.exp((-U_Z + 12.5) / 1.56)))
    u_star0 = jnp.where(u_star0 == 0, 1e-6, u_star0)

    def z0_body(_, carry):
        u_star, z_0 = carry
        u_star_new = k_von * U_Z / jnp.log(z / z_0)
        z_0_new = (Cd * u_star_new ** 2 / g) + (0.11 * v / u_star_new)
        return (u_star_new, z_0_new)

    z_0_init = (Cd * u_star0 ** 2 / g) + (0.11 * v / u_star0)
    u_star, z_0 = lax.fori_loop(0, z0_iters, z0_body, (u_star0, z_0_init))

    C_DN = (u_star ** 2) / (U_Z ** 2)
    Re_star = u_star * z_0 / v
    z_T = z_0 * jnp.exp(-2.67 * Re_star ** 0.25 + 2.57)
    z_E = z_T
    C_HN = k_von * jnp.sqrt(C_DN) / jnp.log(z / z_T)
    C_EN = k_von * jnp.sqrt(C_DN) / jnp.log(z / z_E)

    H_init = rho_a * const_cp * C_HN * U_Z * (T0 - T)
    E_init = rho_a * L_v * C_EN * U_Z * (q_s - q_z)
    # The Obukhov length L = -rho u*^3 T_v / (k g (H/cp + 0.61 E T/L_v)) is
    # carried as its inverse 1/L. With L itself, a step where both fluxes are
    # exactly zero (Tair == Twater and RH = 100 %, e.g. 2011-01-13 08:00 on
    # Ravn: Tair = 0.0 over ice, whose surface is held at 0 degC) gives
    # L = +-inf; zeta = z/L = 0 is fine forward, but the gradient is
    # d(z/L)/dL * dL/dflux = 0 * inf = NaN, which poisoned every
    # wind-related gradient (Cd, wind_factor) of a whole calibration.
    # 1/L is finite for any fluxes (u* > 0), and zeta = z * (1/L) is the same
    # value (zeta = 0 at zero flux, as before).
    def inv_obukhov(u_star, H, E):
        return -(k_von * g * (H / const_cp + 0.61 * E * (T + 273.16) / L_v)) / (rho_a * u_star ** 3 * T_v)

    invL_init = inv_obukhov(u_star, H_init, E_init)

    def l_body(_, carry):
        u_star, invL, H, E = carry
        zeta = jnp.clip(z * invL, -15.0, 15.0)
        psim = _psim(zeta)
        psit = _psite(zeta)
        psie = _psite(zeta)
        z_0_ = (Cd * u_star ** 2 / g) + (0.11 * v / u_star)
        Re_star_ = u_star * z_0_ / v
        z_T_ = z_0_ * jnp.exp(-2.67 * Re_star_ ** 0.25 + 2.57)
        z_E_ = z_T_
        C_D = k_von * k_von / (jnp.log(z / z_0_) - psim) ** 2
        C_H = k_von * jnp.sqrt(C_D) / (jnp.log(z / z_T_) - psit)
        C_E = k_von * jnp.sqrt(C_D) / (jnp.log(z / z_E_) - psie)
        H_new = rho_a * const_cp * C_H * U_Z * (T0 - T)
        E_new = rho_a * L_v * C_E * U_Z * (q_s - q_z)
        u_star_new = jnp.sqrt(C_D * U_Z ** 2)
        return (u_star_new, inv_obukhov(u_star_new, H_new, E_new), H_new, E_new)

    _, _, H, E = lax.fori_loop(0, l_iters, l_body, (u_star, invL_init, H_init, E_init))

    return -H, -E


# ---------------------------------------------------------------------------
# Eddy diffusivity (Henderson-Sellers), matches `eddy_diffusivity_hendersonSellers`
# line 67. `area` is accepted for API symmetry but (as in the original) is
# unused by this closure formulation.
# ---------------------------------------------------------------------------


def eddy_diffusivity_hendersonSellers(rho, depth, g, rho_0, ice, Uw, latitude, T0, kzn_prev, Cd, km, weight_kz,
                                       return_ri=False):
    k = 0.4
    Pr = 1.0
    z0 = 0.0002
    xi = 1.0 / 3.0

    U2 = jnp.maximum(Uw * jnp.log((2 - 1e-5) / z0) / jnp.log((10 - 1e-5) / z0), 1e-2)

    Cd_calc = jnp.where(
        U2 < 2.2,
        1.08 * U2 ** (-0.15) * 1e-3,
        jnp.where(
            U2 < 5.0,
            (0.771 + 0.858 * U2 ** (-0.15)) * 1e-3,
            jnp.where(
                U2 < 8.0,
                (0.867 + 0.0667 * U2 ** (-0.15)) * 1e-3,
                jnp.where(
                    U2 < 25.0,
                    (1.2 + 0.025 * U2 ** (-0.15)) * 1e-3,
                    jnp.where(U2 < 50.0, 0.073 * U2 ** (-0.15) * 1e-3, Cd),
                ),
            ),
        ),
    )

    w_star = Cd_calc * U2
    k_star = 6.6 * jnp.sin(jnp.deg2rad(latitude)) ** 0.5 * U2 ** (-1.84)

    diff_rho = jnp.abs(rho[1:] - rho[:-1]) / (depth[1:] - depth[:-1]) * g / rho_0
    buoy = jnp.concatenate([diff_rho, diff_rho[-1:]])
    buoy = jnp.maximum(buoy, 7e-5)

    # `k_star` can be an order-10 decay rate (it scales as U2**(-1.84), so it
    # blows up for the near-calm winds typical of a weakly-mixed winter
    # column), and `depth` reaches 30+ m here, so `k_star * depth` routinely
    # exceeds ~700 -- past the point where `exp(-2*k_star*depth)` underflows
    # to an *exact* float64 zero rather than a tiny-but-nonzero number. The
    # forward value of `Ri` is still perfectly well-defined then (it's just
    # +inf, which correctly drives kz to ~0 at depth via `1/(1+37*Ri**2)`),
    # but its *gradient* is not: d(Ri)/d(buoy) works out to
    # `0.5 * (1+X)**-0.5 * dX/d(buoy)` with `X = buoy * ... / exp(-2*k_star*depth)`.
    # At the exact-zero denominator, `X = inf` (so `(1+X)**-0.5 = 0`) while
    # `dX/d(buoy) = inf` (division by the exact zero) -- a `0 * inf = NaN`
    # that poisons the whole eddy-diffusivity Jacobian (confirmed: this is
    # what turns `jax.grad` NaN partway through a multi-year Ravn run, at
    # the first winter timestep whose column is deep and weakly stratified
    # enough to hit the `buoy` floor at every layer). Clamping the exponent
    # keeps `decay` a tiny-but-nonzero double (exp(-700) ~= 1e-304, still a
    # normal float64) so the division stays finite -- `Ri` becomes a large
    # finite number instead of +inf, and `kz` is unaffected to far beyond
    # float64 precision, since both give kz ~= 0 at these depths anyway.
    decay = jnp.exp(-jnp.minimum(k_star * depth, 30.0))
    Ri = (
        -1
        + jnp.sqrt(1 + 40 * (buoy * k ** 2 * depth ** 2) / (w_star ** 2 * decay ** 2))
    ) / 20

    kz = (k * w_star * depth) / (Pr * (1 + 37 * Ri ** 2)) * decay

    LST = T0[0]
    kz = jnp.where(LST > 4, kz * 1e2, jnp.where(LST > 0, kz * 1e4, kz * 0.0))

    weight = jnp.where(jnp.mean(kzn_prev) == 0.0, 1.0, weight_kz)
    kz = weight * kz + (1 - weight) * kzn_prev

    if return_ri:
        # `Ri` is always >= 0 by construction (`buoy` is floored above 0, so
        # the sqrt argument is always >= 1) -- a depth-resolved Richardson
        # number `train_M3_mcl_jax.py` can optionally fit its own stability
        # function against (`kz = K0*(1+alpha*Ri)**(-n)`, the classical
        # Munk-Anderson form) instead of directly correcting this
        # function's own `kz` output. Not part of the default return value
        # so every existing caller (this function's numeric-matching
        # contract with the reference model) is completely unaffected.
        return kz + km, Ri
    return kz + km


_EDDY_DIFFUSIVITY_S2_FLOOR = 1e-10  # s^-2 -- guards Ri=N2/S2 against a near-zero shear denominator
# Bounds the backward-only derivative `_ri_safe_div` computes for Ri=N2/S2 --
# see its docstring for why a plain forward floor on S2 (above) is NOT
# enough on its own, unlike this module's other S2 users.
_EDDY_DIFFUSIVITY_GRAD_MAX = 1.0


@jax.custom_jvp
def _ri_safe_div(n2, s2):
    """`n2 / s2`, forward-identical to a plain division (so `Ri` itself is
    unaffected to the last bit), but with a backward derivative bounded to
    +-`_EDDY_DIFFUSIVITY_GRAD_MAX` instead of the plain quotient rule's
    `d(Ri)/d(s2) = -n2/s2**2`.

    This is needed, and is NOT redundant with flooring `S2` above: flooring
    only stops `S2` from hitting exact 0 (a forward-safety guard), but does
    nothing about the size of the *derivative* once `S2` is merely small --
    `-N2/S2**2` still blows up continuously as `S2` approaches its floor
    from above. And `S2` sitting at or near its floor is not a rare edge
    case for this closure: `uvel`/`vvel` both start at 0 (a lake at rest)
    and only develop shear gradually as wind forcing spins up currents, so
    `S2` is at or near `_EDDY_DIFFUSIVITY_S2_FLOOR` over large stretches of
    any simulation, not just a one-off initial transient.

    Confirmed by direct measurement, not just reasoned about: with
    `diffusion_method="richardson"`, a calibration gradient check on real
    Ravn data showed k_min/k_max/alpha/n gradients of order 1e16-1e22 --
    and, worse, every OTHER calibrated parameter's gradient (Cd, sw_factor,
    wind_factor, ...) *also* jumped from its normal O(1) scale to that same
    ~1e16-1e22 scale, even though those parameters have nothing to do with
    this closure -- because backpropagation sums contributions through the
    whole multi-step simulation, so one poisoned per-step derivative
    anywhere inflates the total gradient for every parameter that
    influences any upstream step. The same check with
    `diffusion_method="hendersonSellers"` (where this division is never
    evaluated) gave ordinary-scale gradients for every parameter and
    exactly 0 for k_min/k_max/alpha/n, isolating this division as the
    source rather than, say, the momentum equations' own Coriolis/diffusion
    terms (both closures run those every step regardless).

    The bound itself is chosen from the *other* side of the chain rule:
    `kz = k_min + k_max*(1+alpha*Ri)**(-n)` already saturates towards
    `k_min` for large `Ri` regardless of its exact value, so `d(kz)/d(Ri)`
    is itself small exactly where `d(Ri)/d(S2)` would otherwise be huge --
    bounding the latter changes no simulated `kz` value (the primal `Ri` is
    untouched) and only discards a numerically meaningless gradient spike
    through an already-saturated region, the same reasoning `_safe_div`
    above uses for the production/consumption solve."""
    return n2 / s2


@_ri_safe_div.defjvp
def _ri_safe_div_jvp(primals, tangents):
    n2, s2 = primals
    n2_dot, s2_dot = tangents
    primal_out = n2 / s2
    d_dn2 = jnp.clip(1.0 / s2, -_EDDY_DIFFUSIVITY_GRAD_MAX, _EDDY_DIFFUSIVITY_GRAD_MAX)
    d_ds2 = jnp.clip(-n2 / s2 ** 2, -_EDDY_DIFFUSIVITY_GRAD_MAX, _EDDY_DIFFUSIVITY_GRAD_MAX)
    return primal_out, d_dn2 * n2_dot + d_ds2 * s2_dot


def eddy_diffusivity(rho, depth, g, rho_0, uvel, vvel, k_min, k_max, alpha, n, return_ri=False):
    """Depth-resolved eddy diffusivity from the *true* gradient Richardson
    number `Ri = N^2/S^2` (buoyancy frequency squared over vertical shear
    squared of the depth-resolved horizontal velocities `uvel`/`vvel`),
    combined via the classical Munk-Anderson stability-function form:

        Kz = k_min + k_max * (1 + alpha*Ri)**(-n)

    This is a separate, independent eddy-diffusivity closure from
    `eddy_diffusivity_hendersonSellers()` -- it is not a drop-in replacement
    and is not wired into `full_step`/`temperature_step` by default (those
    still use the Henderson-Sellers closure, or the experimental
    `full_step_mcl()` with its `kz_override` hook). Use it the same way an MCL `kz_override` is used, or call it
    directly, when real velocity shear (from the Goudsmit momentum fields
    `uvel`/`vvel`) is the desired stratification diagnostic instead of
    Henderson-Sellers' own wind/depth/decay-based internal "Ri" (a
    different, empirical quantity of the same name -- see that function's
    `return_ri` branch) or the MCL `--target ri` stability function (which
    reuses the *same* empirical Ri, not this one).

    `k_min`/`k_max`/`alpha`/`n` are read from `model_params.csv` (see
    `default_params()`), making them calibratable the same way every other
    entry of `params` is.

    N^2 and S^2 are both computed with the same forward-difference-then-
    pad-the-last-layer discretization `eddy_diffusivity_hendersonSellers`
    already uses for its own buoyancy term above, so the two closures are
    directly comparable layer-for-layer.
    """
    dz = depth[1:] - depth[:-1]
    N2 = jnp.abs(rho[1:] - rho[:-1]) / dz * g / rho_0
    N2 = jnp.concatenate([N2, N2[-1:]])

    dudz = (uvel[1:] - uvel[:-1]) / dz
    dvdz = (vvel[1:] - vvel[:-1]) / dz
    S2 = dudz ** 2 + dvdz ** 2
    S2 = jnp.concatenate([S2, S2[-1:]])
    # Forward-safety floor (keeps S2 off exact 0); see `_ri_safe_div`'s
    # docstring for why this floor alone does NOT also bound the division's
    # gradient, and why that additionally needs a custom JVP here.
    S2 = jnp.maximum(S2, _EDDY_DIFFUSIVITY_S2_FLOOR)

    Ri = _ri_safe_div(N2, S2)
    kz = k_min + k_max * (1.0 + alpha * Ri) ** (-n)

    if return_ri:
        return kz, Ri
    return kz


# `run_config.csv`'s `diffusion_method` keyword -> which eddy-diffusivity
# closure `full_step()`/`temperature_step()` compute `kz_process` from. Same
# switch idea as the numpy reference's own `diffusion_method` if/elif chain
# (processBased_lakeModel_functions.py, e.g. line ~4595), just with the two
# closures this JAX port actually implements as options -- "hondzoStefan"/
# "munkAnderson"/"pacanowskiPhilander" (the reference's other branches) have
# no JAX port and are not valid values here.
DIFFUSION_METHODS = ("hendersonSellers", "richardson", "richardson_seiche")


# ---------------------------------------------------------------------------
# "richardson_seiche": resolved-shear Ri closure in the surface mixed layer,
# seiche-driven boundary mixing (Goudsmit et al. 2002) below it.
#
# Why split the column: in a 1D model the wind-driven currents are roughly
# right near the surface (wind stress balanced locally by vertical mixing),
# but wrong below it -- a single water column has no basin-scale pressure
# gradients, so deep currents either accelerate as a slab or carry an
# unrealistic depth-uniform return flow. Feeding that deep shear into Ri
# kept kz at k_max down to 30 m on Ravn. Here resolved shear only drives
# mixing inside the surface layer; below it, mixing comes from the energy of
# basin-scale internal seiches, lost by friction at the lakebed and turned
# into a diffusivity with the Osborn relation.
# ---------------------------------------------------------------------------

_SEICHE_E_EPS = 1.0       # J -- keeps sqrt(E) differentiable at E = 0
_OSBORN_N2_FLOOR = 1e-7   # s^-2 -- floor on N2 in K = Gamma*eps/N2 (well-mixed water)
# Gradient-only constants (forward values are unaffected):
_OSBORN_GRAD_N2 = 1e-5    # s^-2 -- dK/dN2 is evaluated as -K/max(N2, this)  (fix A1)
_KCAP_GRAD_WIDTH = 0.1    # relative width of the soft derivative of min(K, k_max)  (fix A2)


# Fix A1 (2026-10-29). K = Gamma*eps/N2 has dK/dN2 = -K/N2, which becomes huge
# when N2 is tiny but above the floor -- typically in spring near 4 degC, when
# density barely depends on temperature. Within one step the loop temperature
# -> N2 -> K -> diffusion -> temperature then has a gain >> 1; repeated over
# hours, backpropagated gradients exploded (Ravn, effective wind 1.2x: up to
# 1e4 in spring 2007; located with per-window/per-chunk gradient scans).
# Forward value unchanged; the N2-derivative uses max(N2, _OSBORN_GRAD_N2).
@jax.custom_jvp
def _osborn_div(num, n2):
    return num / jnp.maximum(n2, _OSBORN_N2_FLOOR)


@_osborn_div.defjvp
def _osborn_div_jvp(primals, tangents):
    num, n2 = primals
    d_num, d_n2 = tangents
    n2f = jnp.maximum(n2, _OSBORN_N2_FLOOR)
    k = num / n2f
    dk_dn2 = jnp.where(n2 > _OSBORN_N2_FLOOR, -k / jnp.maximum(n2, _OSBORN_GRAD_N2), 0.0)
    return k, d_num / n2f + dk_dn2 * d_n2


# Fix A2 (2026-10-29). Forward is exactly min(k, cap); the derivative is that
# of a soft minimum (sigmoid blend over a relative width), so it doesn't
# switch abruptly from 1 to 0 when K reaches k_max.
@jax.custom_jvp
def _capped(k, cap):
    return jnp.minimum(k, cap)


@_capped.defjvp
def _capped_jvp(primals, tangents):
    k, cap = primals
    dk, dcap = tangents
    w = jax.nn.sigmoid((cap - k) / (_KCAP_GRAD_WIDTH * cap))
    return jnp.minimum(k, cap), w * dk + (1.0 - w) * dcap


def seiche_energy_step(E, Uw_eff, area, volume, dt, ice, seiche_alpha, c10, cd_bottom,
                       rho_air=1.225, rho_0=1000.0):
    """One step of the seiche energy budget, Goudsmit et al. (2002) eq. 15:

        dE/dt = a * A0 * rho_air * c10 * W10**3  -  gamma * E**1.5
        gamma = C_Deff * A0 * V**-1.5 * rho_0**-0.5

    The first term is the fraction `a` (`seiche_alpha`; calibrated to
    1.7e-3 for Lake Alpnach and ~6.2e-3 for Lake Baldegg in the paper) of
    the wind energy input that goes into basin-scale seiches; it is switched
    off under ice. The second is the loss by friction at the basin
    boundaries, with C_Deff ~ 0.002 (the same coefficient as `Cd_bottom` in
    the momentum equations). The paper reports a seiche-energy half-life of
    about 3 days with these values.

    Solved semi-implicitly by splitting the loss as gamma*sqrt(E) [old
    level] * E [new level]:

        E_new - E = dt*P - dt*gamma*sqrt(E)*E_new
        =>  E_new = (E + dt*P) / (1 + dt*gamma*sqrt(E))

    so E stays positive for any dt and the E**1.5 loss can't overshoot.
    Returns (E_new, loss_rate [W]). The loss rate is the one the step
    actually applied, gamma*sqrt(E)*E_new, so the energy removed from the
    budget (dt*loss) is exactly the energy handed to
    `seiche_interior_diffusivity` -- the budget closes."""
    A0 = area[0]
    V = jnp.sum(volume)
    open_water = jnp.where(ice, 0.0, 1.0)
    P_in = seiche_alpha * A0 * rho_air * c10 * Uw_eff ** 3 * open_water
    gamma = cd_bottom * A0 * V ** (-1.5) * rho_0 ** (-0.5)
    sqrt_E = jnp.sqrt(E + _SEICHE_E_EPS)
    E_new = (E + dt * P_in) / (1.0 + dt * gamma * sqrt_E)
    loss = gamma * sqrt_E * E_new
    return E_new, loss


def seiche_interior_diffusivity(loss, N2, area, dx, cd_bottom, mixing_efficiency, k_max, rho_0=1000.0):
    """Turn the seiche energy loss [W] into a depth-resolved diffusivity.

    Goudsmit et al. (2002) eqs. 20-21: a fraction 10*sqrt(C_Deff) (~45% for
    C_Deff = 0.002) of the loss is dissipated in the viscous layer at the
    bed and produces no turbulence; the rest is spread evenly over the
    lakebed area, so the turbulence production per unit mass at depth z is
    proportional to the bottom area that layer touches:

        eps(z) = (1/A)(dA/dz) * loss * (1 - 10*sqrt(C_Deff)) / (A_bottom * rho_0)

    (`sediment_area_per_volume` gives (1/A)(dA/dz); the total lakebed area
    A_bottom is the surface area A0, since the side areas telescope.)

    Goudsmit feed this into a k-eps model's TKE equation. This model has no
    TKE variable, so the diffusivity comes from the Osborn relation instead,
    K = Gamma * eps / N2 with mixing efficiency Gamma ~ 0.2 -- a local
    production = dissipation shortcut with no memory or vertical spreading
    of turbulence. K is capped at k_max (relevant only in near-unstratified
    water, which the surface-layer closure covers anyway) and N2 is floored
    so the division stays finite."""
    useful = jnp.maximum(1.0 - 10.0 * jnp.sqrt(cd_bottom), 0.0)
    eps = sediment_area_per_volume(area, dx) * loss * useful / (area[0] * rho_0)
    # bounded-derivative division and cap: forward identical to
    # min(Gamma*eps/max(N2, floor), k_max); see fixes A1/A2 above
    K = _osborn_div(mixing_efficiency * eps, N2)
    return _capped(K, k_max)


def surface_layer_weight(rho, sbl_drho, sbl_width):
    """Smooth indicator of the surface mixed layer: ~1 where the water is
    within `sbl_drho` [kg/m3] of the surface density, ~0 below, with a
    transition `sbl_width` [kg/m3] wide. A sigmoid instead of a hard
    threshold keeps the mixed-layer depth differentiable (a hard "first
    depth where drho > threshold" would jump cell to cell and give zero or
    undefined gradients)."""
    return jax.nn.sigmoid((rho[0] + sbl_drho - rho) / sbl_width)


def stable_layer_top_depth(rho, depth, dx):
    """Depth [m] of the first stable density step below the surface: the
    lower face of the first cell i with rho[i+1] > rho[i] (bottom of the
    column if there is none). Applied to the post-entrainment density (as in
    `full_step`/`full_step_mcl`, where the eddy diffusivity is computed after
    `mixing_step`), this is exactly `mixing_step`'s mixed-layer depth
    (`mix_diag["mld"]`), since entrainment leaves cells 0..z_b with identical
    density. Piecewise constant in the state (no gradient flows through it)."""
    pos = (rho[1:] - rho[:-1]) > 0
    return jnp.where(jnp.any(pos), depth[jnp.argmax(pos)] + dx / 2, depth[-1] + dx / 2)


def closure_surface_weight(rho, depth, dx, sbl_drho, sbl_width, sbl_from_mld=0.0, sbl_width_cells=0.5):
    """Surface-layer weight w used by the "richardson_seiche" closure:

        w = f * sigmoid((h_mix - z) / (c * dx)) + (1 - f) * surface_layer_weight(rho)

    f = `sbl_from_mld` (1 = depth-based weight from the entrainment mixed-layer
    depth h_mix = `stable_layer_top_depth`, 0 = original density-threshold
    weight; applied as a multiplier so it can live in `params` under jit, like
    `zero_net_transport`), c = `sbl_width_cells` (transition width in grid
    cells; 0.5 = half a cell). With f = 0 the result is bit-identical to
    `surface_layer_weight`. The depth-based weight uses one mixed-layer
    definition for entrainment and diffusion and does not depend on
    sbl_drho/sbl_width (2026-12-09)."""
    w_rho = surface_layer_weight(rho, sbl_drho, sbl_width)
    h = stable_layer_top_depth(rho, depth, dx)
    w_h = jax.nn.sigmoid((h - depth) / (sbl_width_cells * dx))
    return sbl_from_mld * w_h + (1.0 - sbl_from_mld) * w_rho


def eddy_diffusivity_richardson_seiche(rho, depth, g, rho_0, uvel, vvel, k_min, k_max, alpha, n,
                                       seiche_loss, area, dx, cd_bottom, mixing_efficiency,
                                       sbl_drho, sbl_width, return_ri=False,
                                       sbl_from_mld=0.0, sbl_width_cells=0.5):
    """kz = w * K_surface + (1 - w) * K_interior, floored at k_min, where

    - w is `closure_surface_weight` (surface mixed layer ~ 1, below ~ 0):
      the density-threshold `surface_layer_weight` (sbl_from_mld = 0) or a
      depth sigmoid around the entrainment mixed-layer depth (sbl_from_mld = 1),
    - K_surface is the resolved-shear Ri closure `eddy_diffusivity()`
      (k_min + k_max*(1+alpha*Ri)**-n), and
    - K_interior is the seiche/Osborn diffusivity
      `seiche_interior_diffusivity()`.

    Below the surface layer resolved currents no longer affect mixing at all.
    The Ri returned (for diagnostics/MCL) is the resolved-shear Ri."""
    K_surf, Ri = eddy_diffusivity(rho, depth, g, rho_0, uvel, vvel, k_min, k_max, alpha, n, return_ri=True)
    N2 = jnp.abs(rho[1:] - rho[:-1]) / (depth[1:] - depth[:-1]) * g / rho_0
    N2 = jnp.concatenate([N2, N2[-1:]])
    K_int = seiche_interior_diffusivity(seiche_loss, N2, area, dx, cd_bottom, mixing_efficiency, k_max)
    w = closure_surface_weight(rho, depth, dx, sbl_drho, sbl_width, sbl_from_mld, sbl_width_cells)
    kz = jnp.maximum(w * K_surf + (1.0 - w) * K_int, k_min)
    if return_ri:
        return kz, Ri
    return kz


def _seiche_inputs(state, Uw_eff, area, volume, dx, dt, ice, params):
    """Advance the seiche energy budget one step and bundle what the
    "richardson_seiche" closure needs. Run every step regardless of
    diffusion_method (it's cheap and E_seiche is a useful diagnostic); for
    "hendersonSellers"/"richardson" the result is simply never used for
    mixing, so those closures are numerically unaffected."""
    E_new, loss = seiche_energy_step(
        state.E_seiche, Uw_eff, area, volume, dt, ice, params["seiche_alpha"], params["Cd"],
        params["Cd_bottom"], rho_0=params["rho_fw"],
    )
    seiche = dict(
        loss=loss, area=area, dx=dx, cd_bottom=params["Cd_bottom"],
        mixing_efficiency=params["mixing_efficiency"], sbl_drho=params["sbl_drho"],
        sbl_width=params["sbl_width"], sbl_from_mld=params["sbl_from_mld"],
        sbl_width_cells=params["sbl_width_cells"],
    )
    return E_new, seiche


def compute_eddy_diffusivity(
    diffusion_method, rho, depth, g, rho_0, ice, Uw, latitude, T0, kzn_prev, Cd, km, weight_kz,
    uvel, vvel, k_min, k_max, alpha, n, return_ri=False, seiche=None,
):
    """Dispatch on `diffusion_method` (a plain Python string -- e.g.
    `params["diffusion_method"]`, set from `run_config.csv` by
    `default_params()` -- never a traced array, so this is an ordinary
    Python if/else resolved once at trace time, not a `jnp.where`; each
    value compiles to exactly one closure's graph):

      "hendersonSellers"  -- `eddy_diffusivity_hendersonSellers()` (default)
      "richardson"        -- `eddy_diffusivity()` (true Ri=N2/S2 closure,
                              needs `uvel`/`vvel` and k_min/k_max/alpha/n)
      "richardson_seiche" -- `eddy_diffusivity_richardson_seiche()`: the
                              above in the surface layer, seiche/Osborn
                              mixing below; needs `seiche`, a dict with
                              loss, area, dx, cd_bottom, mixing_efficiency,
                              sbl_drho, sbl_width, sbl_from_mld, sbl_width_cells
    """
    if diffusion_method == "hendersonSellers":
        return eddy_diffusivity_hendersonSellers(
            rho, depth, g, rho_0, ice, Uw, latitude, T0, kzn_prev, Cd, km, weight_kz, return_ri=return_ri,
        )
    elif diffusion_method == "richardson":
        return eddy_diffusivity(rho, depth, g, rho_0, uvel, vvel, k_min, k_max, alpha, n, return_ri=return_ri)
    elif diffusion_method == "richardson_seiche":
        return eddy_diffusivity_richardson_seiche(
            rho, depth, g, rho_0, uvel, vvel, k_min, k_max, alpha, n,
            seiche["loss"], seiche["area"], seiche["dx"], seiche["cd_bottom"],
            seiche["mixing_efficiency"], seiche["sbl_drho"], seiche["sbl_width"], return_ri=return_ri,
            sbl_from_mld=seiche["sbl_from_mld"], sbl_width_cells=seiche["sbl_width_cells"],
        )
    else:
        raise ValueError(
            f"Unknown diffusion_method {diffusion_method!r} (from run_config.csv) -- "
            f"expected one of {DIFFUSION_METHODS!r}"
        )


# ---------------------------------------------------------------------------
# Heating module: matches `heating_module` line 1065 (temperature-only path).
# ---------------------------------------------------------------------------


def heating_module(
    u, area, volume, depth, dt, dx, ice, Tair, CC, ea, Jsw, Jlw, Uw, Pa, RH,
    kd_light, Hi, Hs, rho_snow, kd_ice=0.7, kd_snow=0.9, rho_fw=1000.0,
    sigma=5.67e-8, eps=0.97, emissivity=0.97, p2=1.0, Cd=0.0013,
    sw_factor=1.0, at_factor=1.0, turb_factor=1.0, Hgeo=0.1,
):
    albedo = jnp.where(ice, 0.3, 0.1)
    IceSnowAttCoeff = jnp.where(
        ice, jnp.exp(-kd_ice * Hi) * jnp.exp(-kd_snow * (rho_fw / rho_snow) * Hs), 1.0
    )

    Tair_eff = Tair * at_factor
    Jsw_eff = Jsw * sw_factor

    sens, lat = bulk_fluxes(Tair_eff, u[0], Uw, Pa, RH, Cd=Cd)
    Q = (
        longwave(CC, sigma, Tair_eff, ea, emissivity, Jlw)
        + backscattering(emissivity, sigma, u[0], eps)
        + lat / turb_factor
        + sens / turb_factor
    )

    dens0 = calc_dens(u[0])
    u_new = u.at[0].add((Q * area[0]) / (4184 * dens0 * volume[0]) * dt)

    # shortwave entering the water: (1 - albedo) in open water; under ice the
    # fraction transmitted through ice and snow (IceSnowAttCoeff), as used
    # for NPP (2026-12-16; was (1 - 0.3) under ice)
    sw_in = jnp.where(ice, IceSnowAttCoeff, 1 - albedo) * Jsw_eff
    Qsw = kd_light * sw_in * jnp.exp(-kd_light * depth)
    u_new = u_new + (Qsw / (calc_dens(u) * 4184)) * dt

    dens_bot = calc_dens(u[-1])
    u_new = u_new.at[-1].add(Hgeo / (dens_bot * 4184 * dx) * dt)

    # Net surface heat flux (W/m^2) diagnostic: the non-solar terms already
    # summed in `Q` (net longwave + backscattering + sensible + latent),
    # plus the net (post-albedo) incident shortwave -- i.e. the standard
    # surface energy-balance total, evaluated before `Qsw` is spread out
    # with depth via Beer-Lambert attenuation for the actual heating below.
    # Not used elsewhere in the physics -- purely a diagnostic passed up
    # through `full_step`'s returned dict for external analysis/plotting
    # (see train_M3_mcl_jax.py's/run_M3_mcl_jax.py's --target ri diagnostics).
    Q_net = Q + sw_in

    return u_new, IceSnowAttCoeff, Q_net


# ---------------------------------------------------------------------------
# Ice module: matches `ice_module` line 1762. All four mutually-exclusive
# branches (ice forms / persists+Tair>0 / persists+Tair<=0 / melts away /
# no ice) are evaluated and combined with `jnp.where` since the branch
# taken depends on traced state (ice flag, Hi, Tair).
# ---------------------------------------------------------------------------


def ice_module(
    u, dt, dx, area, Tair, CC, ea, Jsw, Jlw, Uw, Pa, RH, PP, IceSnowAttCoeff,
    ice, dt_iceon_avg, iceT, rho_snow, Hi, Hs, Hsi, eps, emissivity=0.97,
    sigma=5.67e-8, p2=1.0, Cd=0.0013, rho_new_snow=250.0, rho_ice=910.0,
    rho_fw=1000.0, Ice_min=0.1, Cw=4.18e6, L_ice=333500.0, meltP=1.0,
    K_ice=2.1,
):
    icep = jnp.maximum(dt_iceon_avg, dt / 86400)
    x = (dt / 86400) / icep
    iceT_new = iceT * (1 - x) + u[0] * x

    # ---- candidate A: ice starts forming this step -----------------------
    supercooled = u < 0
    initEnergy = jnp.sum(jnp.where(supercooled, (0 - u) * layer_mean_area(area) * dx * Cw, 0.0))
    Hi_A = Ice_min + (initEnergy / (rho_ice * L_ice)) / jnp.max(area)
    u_A = jnp.where(Hi_A >= 0, jnp.where(supercooled, 0.0, u), u)
    u_A = u_A.at[0].set(jnp.where(Hi_A >= 0, 0.0, u_A[0]))

    condA = (iceT_new <= 0) & (Hi < Ice_min) & (Tair <= 0) & jnp.logical_not(ice)

    # ---- candidate B: ice==True and Hi>=Ice_min (persists / grows / melts) --
    Q_surf = u[0] * Cw * dx
    u_B_base = u.at[0].set(0.0)
    Twater0 = 0.0  # aliasing in the reference makes Twater==u[0]==0 here

    sens0, lat0 = bulk_fluxes(Tair, Twater0, Uw, Pa, RH, Cd=Cd)
    flux_sum = (
        (1 - IceSnowAttCoeff) * Jsw
        + longwave(CC, sigma, Tair, ea, emissivity, Jlw)
        + backscattering(emissivity, sigma, Twater0, eps)
        + lat0
        + sens0
    )

    Hs_gt0 = Hs > 0
    # Tair > 0 sub-branch
    dHs_ifpos = -jnp.maximum(0.0, meltP * dt * flux_sum / (rho_fw * L_ice))
    Hi_ifpos = jnp.where(Hs + dHs_ifpos < 0, Hi + (Hs + dHs_ifpos) * (rho_fw / rho_ice), Hi)
    melt_ice = jnp.maximum(0.0, meltP * dt * flux_sum / (rho_ice * L_ice))
    dHs_ifzero = 0.0
    Hi_ifzero = Hi - melt_ice
    Hsi_ifzero = jnp.maximum(0.0, Hsi - melt_ice)

    Tice_B1 = 0.0
    dHs_B1 = jnp.where(Hs_gt0, dHs_ifpos, dHs_ifzero)
    Hi_B1 = jnp.where(Hs_gt0, Hi_ifpos, Hi_ifzero)
    Hsi_B1 = jnp.where(Hs_gt0, Hsi, Hsi_ifzero)
    dHsnew_B1 = 0.0

    # Tair <= 0 sub-branch
    K_snow = 2.22362 * (rho_snow / 1000) ** 1.885
    Hi_safe = jnp.where(Hi > 0, Hi, 1.0)
    p_ifpos = (K_ice / K_snow) * (((rho_fw / rho_snow) * Hs) / Hi_safe)
    dHsi_ifpos = jnp.maximum(0.0, Hi * (rho_ice / rho_fw - 1) + Hs)
    Hsi_ifpos = Hsi + dHsi_ifpos
    p_ifzero = 1.0 / (10 * Hi_safe)
    dHsi_ifzero = 0.0
    Hsi_ifzero2 = Hsi

    p_B2 = jnp.where(Hs_gt0, p_ifpos, p_ifzero)
    dHsi_B2 = jnp.where(Hs_gt0, dHsi_ifpos, dHsi_ifzero)
    Hsi_B2 = jnp.where(Hs_gt0, Hsi_ifpos, Hsi_ifzero2)

    Tice_B2 = Tair / (1 + p_B2)
    # double-where sqrt: with no ice (Hi = 0) and Tair > 0 the argument is
    # clipped to 0, where sqrt' is infinite; in reverse mode the zero
    # cotangent of this unselected branch times inf gave NaN gradients for
    # every parameter that reaches Tair (e.g. at_factor). Forward values are
    # identical. (2026-12-17)
    arg_B2 = (Hi + dHsi_B2) ** 2 + 2 * K_ice / (rho_ice * L_ice) * (0 - Tice_B2) * dt
    pos_B2 = arg_B2 > 0
    Hi_B2 = jnp.where(pos_B2, jnp.sqrt(jnp.where(pos_B2, arg_B2, 1.0)), 0.0)
    dHsnew_B2 = PP * (1 / (1000 * 86400)) * dt
    dHs_B2 = dHsnew_B2 - dHsi_B2 * (rho_ice / rho_fw)

    Tair_gt0 = Tair > 0
    dHs_B = jnp.where(Tair_gt0, dHs_B1, dHs_B2)
    Hi_B_pre = jnp.where(Tair_gt0, Hi_B1, Hi_B2)
    Hsi_B_pre = jnp.where(Tair_gt0, Hsi_B1, Hsi_B2)
    dHsnew_B = jnp.where(Tair_gt0, dHsnew_B1, dHsnew_B2)

    Hi_B = Hi_B_pre - jnp.maximum(0.0, Q_surf / (rho_ice * L_ice))
    Hs_B = Hs + dHs_B
    Hsi_B = jnp.where(Hi_B < Hsi_B_pre, jnp.maximum(0.0, Hi_B), Hsi_B_pre)

    Hs_le0 = Hs_B <= 0
    Hs_B_safe = jnp.where(Hs_le0, 1.0, Hs_B)
    rho_snow_B = jnp.where(
        Hs_le0, rho_new_snow, rho_snow * (Hs_B - dHsnew_B) / Hs_B_safe + rho_new_snow * dHsnew_B / Hs_B_safe
    )
    Hs_B = jnp.where(Hs_le0, 0.0, Hs_B)

    condB = ice & (Hi >= Ice_min)

    # ---- candidate C: ice was on, thickness collapsed below Ice_min -----
    condC = ice & (Hi < Ice_min)

    # ---- combine -----------------------------------------------------------
    ice_final = jnp.where(condA, True, jnp.where(condB, True, jnp.where(condC, False, ice)))
    u_final = jnp.where(condA, u_A, jnp.where(condB, u_B_base, u))
    Hi_sel = jnp.where(condA, Hi_A, jnp.where(condB, Hi_B, Hi))
    Hs_sel = jnp.where(condA, Hs, jnp.where(condB, Hs_B, Hs))
    Hsi_sel = jnp.where(condA, Hsi, jnp.where(condB, Hsi_B, Hsi))
    rho_snow_sel = jnp.where(condA, rho_snow, jnp.where(condB, rho_snow_B, rho_snow))

    Hi_final = jnp.where(ice_final, Hi_sel, 0.0)
    Hs_final = jnp.where(ice_final, Hs_sel, 0.0)
    Hsi_final = jnp.where(ice_final, Hsi_sel, 0.0)

    return u_final, Hi_final, Hs_final, Hsi_final, ice_final, iceT_new, rho_snow_sel


# ---------------------------------------------------------------------------
# Diffusion: flux-form Crank-Nicolson, matches the temperature path of
# `diffusion_module_dAdK_v2` (line 2933), solved with a differentiable
# Thomas (tridiagonal) algorithm instead of `scipy.linalg.solve_banded`.
# ---------------------------------------------------------------------------


def _thomas_solve(a, b, c, d):
    """Solve a tridiagonal system. `a[0]` and `c[-1]` are ignored (as is
    conventional): row i is a[i]*x[i-1] + b[i]*x[i] + c[i]*x[i+1] = d[i].
    Implemented with `lax.scan` (static length) so it is safe for
    reverse-mode `jax.grad`."""

    def forward(carry, elems):
        c_prev, d_prev = carry
        a_i, b_i, c_i, d_i = elems
        denom = b_i - a_i * c_prev
        c_star = c_i / denom
        d_star = (d_i - a_i * d_prev) / denom
        return (c_star, d_star), (c_star, d_star)

    _, (c_star, d_star) = lax.scan(forward, (0.0, 0.0), (a, b, c, d))

    def backward(x_next, elems):
        c_star_i, d_star_i = elems
        x_i = d_star_i - c_star_i * x_next
        return x_i, x_i

    _, x = lax.scan(backward, 0.0, (c_star, d_star), reverse=True)
    return x


def _flux_form_coeffs(area, kz, dx, dt):
    """Build the flux-form Crank-Nicolson tridiagonal coefficients shared
    by every diffused tracer (temperature, O2, DOCr, DOCl all share the
    same `area`/`kz`/`dx`/`dt` -- only the right-hand side differs), so
    this is computed once per step and reused via `_diffuse_tracer`.

    `area` are the nx+1 INTERFACE areas (geometry["area_face"]): the flux
    through the interface between layers i and i+1 uses A_{i+1/2}, and the
    storage term uses the layer volume V_i = (A_{i-1/2} + A_{i+1/2}) dx / 2
    (= geometry["volume"]), so the scheme conserves sum(V_i C_i) exactly
    (2026-12-16)."""
    A_face = area[1:-1]
    K_face = 0.5 * (kz[:-1] + kz[1:])

    A_l = jnp.concatenate([jnp.zeros(1), A_face])
    K_l = jnp.concatenate([jnp.zeros(1), K_face])
    A_r = jnp.concatenate([A_face, jnp.zeros(1)])
    K_r = jnp.concatenate([K_face, jnp.zeros(1)])

    denom = layer_mean_area(area) * dx * dx
    sub = (A_l * K_l) / denom
    sup = (A_r * K_r) / denom
    diag = -(sup + sub)

    a = -0.5 * dt * sub
    b = 1.0 - 0.5 * dt * diag
    c = -0.5 * dt * sup
    return sub, sup, a, b, c


def _diffuse_tracer(x, sub, sup, a, b, c, dt):
    x_left = jnp.concatenate([x[:1], x[:-1]])
    x_right = jnp.concatenate([x[1:], x[-1:]])
    Lx = sup * (x_right - x) + sub * (x_left - x)
    rhs = x + 0.5 * dt * Lx
    return _thomas_solve(a, b, c, rhs)


# ---------------------------------------------------------------------------
# Momentum (uvel/vvel): depth-resolved horizontal velocity, following the
# momentum-equation part of Goudsmit et al. 2002's SIMSTRAT-lineage k-eps
# lake model --
#   d(uvel)/dt = d/dz(nu_t * d(uvel)/dz) + f*vvel
#   d(vvel)/dt = d/dz(nu_t * d(vvel)/dz) - f*uvel
# forced by wind shear stress (surface flux BC) and the Coriolis parameter
# f. This is momentum-only: it does NOT implement the paper's k-eps
# turbulence closure. Instead it reuses this model's existing `kz` (the
# Henderson-Sellers closure, optionally MCL-corrected) as nu_t, i.e. it
# assumes a turbulent Prandtl number of 1 (nu_t == nu'_t, the scalar eddy
# diffusivity already used for temperature/O2/DOC transport). The real
# Goudsmit k-eps closure relates the two through a Prandtl/Schmidt number
# that is generally not 1 (particularly under strong stratification) --
# this is a documented simplification, not a port of that part of the paper.
# ---------------------------------------------------------------------------

_OMEGA_EARTH = 7.2921159e-5  # rad/s, Earth's rotation rate
_RHO_AIR = 1.225  # kg/m^3 -- matches mixing_step's hardcoded wind-stress constant


def coriolis_parameter(latitude_deg):
    """f = 2*Omega*sin(latitude) [s^-1]."""
    return 2.0 * _OMEGA_EARTH * jnp.sin(jnp.deg2rad(latitude_deg))


def _wind_stress_components(Uw_eff, wind_dir_deg, Cd):
    """Decompose the scalar wind-stress magnitude (same quadratic drag law
    as `mixing_step`'s `tau = 1.225 * Cd * Uw**2`) into x/y components using
    the wind direction (meteorological convention: degrees clockwise from
    north, the direction the wind is blowing *from*). `wind_dir_deg` is
    always present in the forcing series -- see
    `processBased_lakeModel_functions.provide_meteorology()`'s fallback
    (held at 270 deg, "from the west" -> blowing due +x) for lakes whose
    meteo file has no measured wind direction column; for those lakes vvel
    develops purely from Coriolis rotation of the (real, wind-speed-driven)
    uvel forcing, not from any real directional wind data."""
    theta = jnp.deg2rad(wind_dir_deg)
    tau = _RHO_AIR * Cd * Uw_eff ** 2
    tau_x = tau * (-jnp.sin(theta))
    tau_y = tau * (-jnp.cos(theta))
    return tau_x, tau_y


def _coriolis_rotate(uvel, vvel, f, dt):
    """Exact solution of the linear ODE pair `d(uvel)/dt = f*vvel`,
    `d(vvel)/dt = -f*uvel` (pure rotation at angular rate f) over one step:
    a rotation by angle `f*dt`. Used instead of a forward-Euler update
    because it is unconditionally stable regardless of the size of `f*dt`
    (for this model's dt=3600s and realistic f~1e-4 s^-1, f*dt ~ 0.3-0.4,
    not obviously small enough to trust an explicit update)."""
    cos_fdt = jnp.cos(f * dt)
    sin_fdt = jnp.sin(f * dt)
    uvel_new = uvel * cos_fdt + vvel * sin_fdt
    vvel_new = -uvel * sin_fdt + vvel * cos_fdt
    return uvel_new, vvel_new


def _momentum_diffusion_step(uvel, vvel, kz, area, dx, dt, tau_x, tau_y, rho_0):
    """Depth-resolved momentum diffusion sharing `_flux_form_coeffs` (same
    eddy viscosity/area/dx/dt the temperature and WQ tracers diffuse with --
    see the module note above this section on the implied Prandtl-number-1
    assumption).

    - Surface (index 0): a flux boundary condition from the wind shear
      stress, added as a source term `dt * tau / (rho_0 * dx)` to the top
      layer's right-hand side (the standard discretization of a specified
      Neumann flux over a finite-volume cell of thickness `dx`).
    - Bottom (index -1): zero turbulent flux, i.e. the same natural
      boundary `_flux_form_coeffs` builds for every tracer. Momentum is
      removed at the lakebed by `_boundary_friction_step()` instead, as a
      quadratic drag on the sediment area each layer touches -- the flat
      bottom under the deepest layer *and* the sloping basin sides at every
      other depth. (This replaces the earlier no-slip Dirichlet row, which
      only ever acted on the deepest 0.5 m cell and left the rest of the
      column essentially frictionless.)

    `_flux_form_coeffs` and `_thomas_solve` themselves are untouched, so
    every other field that uses them (temperature, O2, DOCr, DOCl) is
    numerically unaffected by this function's existence."""
    sub, sup, a, b, c = _flux_form_coeffs(area, kz, dx, dt)

    def rhs_for(x, surf_forcing):
        x_left = jnp.concatenate([x[:1], x[:-1]])
        x_right = jnp.concatenate([x[1:], x[-1:]])
        Lx = sup * (x_right - x) + sub * (x_left - x)
        rhs = x + 0.5 * dt * Lx
        rhs = rhs.at[0].add(dt * surf_forcing / (rho_0 * dx))
        return rhs

    uvel_new = _thomas_solve(a, b, c, rhs_for(uvel, tau_x))
    vvel_new = _thomas_solve(a, b, c, rhs_for(vvel, tau_y))
    return uvel_new, vvel_new


# Small speed added inside the drag law's |U| so its derivative stays finite
# at rest: d|U|/du = u/|U| is 0/0 at u=v=0 (a NaN under autodiff), while
# u/sqrt(u^2+v^2+eps^2) is bounded by 1 everywhere. 1e-4 m/s is far below
# any current that matters for the drag itself.
_FRICTION_SPEED_EPS = 1e-4


def layer_mean_area(area_face):
    """Mean horizontal area of each layer from the nx+1 interface areas,
    (A_{i-1/2} + A_{i+1/2}) / 2, so that layer_mean_area * dx is exactly
    the layer volume geometry["volume"] (trapezoid rule)."""
    return 0.5 * (area_face[:-1] + area_face[1:])


def sediment_area_per_volume(area, dx):
    """Sediment (lakebed) area each layer is in contact with, per unit
    layer volume [1/m], from the nx+1 interface areas: `sediment_contact_area`
    divided by the layer volume `layer_mean_area * dx`. Turns a bottom
    stress [N/m2] acting on that sediment area into a momentum tendency for
    the whole layer (and gives (1/A)(dA/dz) for the seiche dissipation)."""
    return sediment_contact_area(area) / (layer_mean_area(area) * dx)


def _boundary_friction_step(uvel, vvel, area, dx, dt, cd_bottom):
    """Quadratic bottom friction along the basin sides and bottom, weighted
    by the sediment area each layer touches (`sediment_area_per_volume`):

        d(u,v)/dt = - cd_bottom * |U| * (u,v) * dA/(A dz)

    i.e. a stress `rho_0 * cd_bottom * |U| * (u,v)` acting on the lakebed
    area within each layer. This follows Goudsmit et al. (2002), who model
    the loss of basin-scale (seiche) kinetic energy as bottom friction at
    the basin boundaries with an effective drag coefficient
    C_Deff ~ 0.002 and distribute it in proportion to the bottom area at
    each depth (their eqs. 13-14 and the PSeiche,sed term) -- applied here
    directly to the mean currents rather than to a separate seiche-energy
    budget, since this model has no k-eps/seiche module.

    Solved semi-implicitly with |U| from the start of the step,
    `u_new = u / (1 + dt*cd_bottom*|U|*dA/(A dz))`: unconditionally stable
    for any dt (an explicit update would overshoot through zero for the
    strongly-damped deepest layer) and preserves the current's direction."""
    gamma = sediment_area_per_volume(area, dx)
    speed = jnp.sqrt(uvel ** 2 + vvel ** 2 + _FRICTION_SPEED_EPS ** 2)
    damp = 1.0 / (1.0 + dt * cd_bottom * speed * gamma)
    return uvel * damp, vvel * damp


def _remove_net_transport(uvel, vvel, area, weight=1.0):
    """Closed-basin (zero net transport) constraint: subtract the
    area-weighted depth mean from both velocity components,

        u_i <- u_i - weight * sum(A_i u_i) / sum(A_i)

    so that the column-integrated transport sum(A_i u_i dz) is zero.

    In an enclosed lake, water pushed downwind at the surface piles up at
    the downwind shore; the resulting surface tilt creates a pressure
    gradient that is the same at every depth (barotropic) and drives the
    return flow. A 1D model has no shoreline, so without this term the wind
    accelerates the whole column as a slab. Removing a depth-uniform value
    is the discrete form of that pressure-gradient force, with its strength
    chosen each step so the net transport stays zero. It does not change the
    vertical shear (du/dz), so vertical diffusion, friction and Coriolis
    still act on the depth-varying (baroclinic) part as before.

    Limitation: only the barotropic pressure gradient is represented. In a
    stratified lake much of the return flow is driven by internal
    (baroclinic) pressure gradients from a tilting thermocline, which a 1D
    model cannot resolve.

    `weight` (params["zero_net_transport"], 1 = on, 0 = off) is applied as a
    multiplier rather than a Python if/else so it can live in `params`
    alongside traced values without breaking `jax.jit`."""
    A_layer = layer_mean_area(area)
    total_area = jnp.sum(A_layer)
    u_mean = jnp.sum(A_layer * uvel) / total_area
    v_mean = jnp.sum(A_layer * vvel) / total_area
    return uvel - weight * u_mean, vvel - weight * v_mean


def momentum_step(uvel, vvel, kz, area, dx, dt, Uw_eff, wind_dir_deg, latitude_deg, Cd, rho_0,
                  ice=False, cd_bottom=0.002, zero_net_transport=1.0):
    """One step of the momentum equations: wind-stress-forced diffusion
    (reusing `kz`), then quadratic friction on the basin sides and bottom
    (`_boundary_friction_step`), then exact Coriolis rotation. See the
    module-level note above this section for the Prandtl-number-1
    (nu_t == kz) simplification relative to Goudsmit et al. 2002's full
    k-eps closure.

    `ice`: no wind stress reaches the water under ice cover -- the surface
    flux is zeroed and the existing currents only decay by friction (and
    keep rotating with Coriolis)."""
    tau_x, tau_y = _wind_stress_components(Uw_eff, wind_dir_deg, Cd)
    open_water = jnp.where(ice, 0.0, 1.0)
    tau_x, tau_y = tau_x * open_water, tau_y * open_water
    uvel, vvel = _momentum_diffusion_step(uvel, vvel, kz, area, dx, dt, tau_x, tau_y, rho_0)
    uvel, vvel = _boundary_friction_step(uvel, vvel, area, dx, dt, cd_bottom)
    f = coriolis_parameter(latitude_deg)
    uvel, vvel = _coriolis_rotate(uvel, vvel, f, dt)
    # Closed-basin constraint last: Coriolis rotates every layer by the same
    # angle, so it commutes with removing the depth mean anyway.
    uvel, vvel = _remove_net_transport(uvel, vvel, area, zero_net_transport)
    return uvel, vvel


def diffusion_step(u, kz, area, dx, dt):
    """Temperature-only part of `diffusion_module_dAdK_v2`. Flux-form
    operator with natural (zero-flux) Neumann boundaries; solved
    implicitly (Crank-Nicolson)."""
    sub, sup, a, b, c = _flux_form_coeffs(area, kz, dx, dt)
    return _diffuse_tracer(u, sub, sup, a, b, c, dt)


def diffusion_step_wq(u, o2, docr, docl, kz, area, dx, dt):
    """Full `diffusion_module_dAdK_v2`: diffuses temperature, O2, DOCr and
    DOCl together with one shared set of tridiagonal coefficients (O2/DOC
    are diffused as *concentrations*, i.e. mass/volume, matching the
    numpy reference's `o2c = o2n/vol_arr` conversion -- the caller passes
    already-converted concentrations and converts back to mass after)."""
    sub, sup, a, b, c = _flux_form_coeffs(area, kz, dx, dt)
    u_new = _diffuse_tracer(u, sub, sup, a, b, c, dt)
    o2_new = _diffuse_tracer(o2, sub, sup, a, b, c, dt)
    docr_new = _diffuse_tracer(docr, sub, sup, a, b, c, dt)
    docl_new = _diffuse_tracer(docl, sub, sup, a, b, c, dt)
    return u_new, o2_new, docr_new, docl_new


# ---------------------------------------------------------------------------
# Wind mixing: temperature-only part of `mixing_module_minlake_RL`
# (line 3939). The data-dependent `while` search loop is replaced with a
# fixed-length `lax.fori_loop` over at most `nx` merge events (a safe
# upper bound: each successful full merge consumes wind energy against
# a genuinely stable interface, and there are at most nx-1 interfaces).
# ---------------------------------------------------------------------------


_KP_GRAD_DD = 1e-3   # kg m-3 -- dKP/d(dD) evaluated as -KP/max(|dD|, this)  (fix B1)


# Fix B1 (2026-10-29). In mixing_step the partial-entrainment fraction
# KP = KE / POE, POE = dD * rest, has dKP/d(dD) = -KP/dD: when the density step
# at the mixed-layer base is tiny (near 4 degC, or a cooler surface layer at
# night) the derivative of the mixing output w.r.t. temperature reached
# ~100-200 per step, where a mixing (averaging) operation should stay ~1.
# Forward value unchanged (including the POE == 0 guard of the reference);
# the dD-derivative uses max(|dD|, _KP_GRAD_DD).
@jax.custom_jvp
def _kp_ratio(ke, dd, g, vw, lever):
    # POE = dD * g * V_weight * lever, multiplied in the reference's order so
    # the forward value is bit-identical to the original KE / POE
    poe = dd * g * vw * lever
    return ke / jnp.where(poe != 0, poe, 1.0)


@_kp_ratio.defjvp
def _kp_ratio_jvp(primals, tangents):
    ke, dd, g, vw, lever = primals
    d_ke, d_dd, d_g, d_vw, d_lever = tangents
    poe = dd * g * vw * lever
    nz = poe != 0
    safe = jnp.where(nz, poe, 1.0)
    kp = ke / safe

    def rel(x):  # -kp/x, guarded
        return jnp.where(nz & (x != 0), -kp / jnp.where(x != 0, x, 1.0), 0.0)

    # KE carries the energy left after the layers above were mixed in
    # (KE0 - sum of their POE), so dKP/dKE = 1/POE is just as large as
    # dKP/d(dD) when dD is tiny; both use the bounded density step.
    dd_g = jnp.maximum(jnp.abs(dd), _KP_GRAD_DD)
    poe_g = dd_g * g * vw * lever
    dkp_dke = jnp.where(nz, 1.0 / jnp.where(poe_g != 0, poe_g, 1.0), 1.0)
    dkp_ddd = jnp.where(nz, -kp * jnp.sign(dd) / dd_g, 0.0)
    return kp, dkp_dke * d_ke + dkp_ddd * d_dd + rel(g) * d_g + rel(vw) * d_vw + rel(lever) * d_lever


def mixing_step(u, depth, area, volume, dx, dt, Uw, ice, g=9.81, Cd=0.0013, W_str=None, tracers=(),
                ke_scale=None, dissip_len=None, return_diag=False):
    """Wind-mixing search from `mixing_module_minlake_RL`. `tracers` is an
    optional tuple of extra state arrays *already expressed as
    concentrations* (state/volume -- matching the numpy reference's
    `o2 = o2n/volume` conversion before the mixing loop) that get merged
    with exactly the same zb/KP_ratio decisions as temperature; the
    caller is responsible for converting mass <-> concentration and for
    the `o2`/`docr`/... <-> `tracers` tuple bookkeeping. Returns
    `(u_out, tracers_out)`.

    MCL hooks (2026-11-04; defaults leave the computation unchanged):
      ke_scale    multiplies the wind energy KE0 (entrainment efficiency).
      dissip_len  [m] energy loss during deepening: after every fully merged
                  layer the remaining energy is (KE - POE) * exp(-dx / dissip_len)
                  (the reference only subtracts POE).
      return_diag also return dict(KE0, KE_used [J], n_full = layers fully
                  merged, kp_partial = fraction of the last layer entrained
                  (0 if none), mld = mixed-layer depth after mixing [m],
                  ke_scale = the factor used (1 if None), KE_diss = energy lost
                  to dissip_len [J]) as a third element."""
    nx = u.shape[0]
    if W_str is None:
        W_str = 1.0 - jnp.exp(-0.3 * jnp.max(area) / 1e6)

    tau = 1.225 * Cd * Uw ** 2
    # On a genuinely calm hour (Uw == 0.0 exactly -- common in real hourly
    # meteorology, and reproduced here: found via a NaN gradient at a real
    # Ravn timestep), `tau**3` is exactly 0, so the `sqrt` argument is
    # exactly 0 too. The *value* is fine (0 energy input when there's no
    # wind), but `sqrt`'s local derivative at exactly 0 is infinite, and
    # `inf * 0 = NaN` in the chain rule regardless of the fact that the
    # upstream derivative is genuinely zero (tau**3 doesn't depend on
    # `u[0]` at all here) -- the same "unselected/degenerate branch
    # poisons the gradient" pattern documented elsewhere in this module
    # (`bulk_fluxes`'s zeta clamp, `eddy_diffusivity_hendersonSellers`'s
    # decay clamp). Fixed the same way: floor the sqrt argument at a
    # tiny-but-nonzero epsilon instead of exactly 0, which changes KE0 by
    # an utterly negligible amount (sqrt(1e-30) ~ 1e-15) but keeps
    # `sqrt`'s local derivative finite.
    KE0 = W_str * jnp.max(area) * jnp.sqrt(jnp.maximum(tau ** 3 / calc_dens(u[0]), 1e-30)) * dt
    KE0 = jnp.where(ice, 0.0, KE0)
    if ke_scale is not None:
        KE0 = KE0 * ke_scale

    idx = jnp.arange(nx)
    n_tracers = len(tracers)

    def body(_, state):
        if return_diag:
            u, tracers, KE, active, n_full, kp_part, e_diss = state
        else:
            u, tracers, KE, active = state
        rho = calc_dens(u)
        d_rho = rho[1:] - rho[:-1]
        mask_pos = d_rho > 0
        any_pos = jnp.any(mask_pos)
        zb = jnp.argmax(mask_pos)
        # The search may now entrain the deepest layer (zb == nx-2 ->
        # layer nx-1). The numpy reference stopped there, so wind never
        # reached the bottom cell; on Mendota a tiny bottom cell then went
        # anoxic under a mixed column (2026-12-15).
        stop_now = jnp.logical_not(any_pos)
        do_update = jnp.logical_and(active, jnp.logical_not(stop_now))

        mask_le_zb = idx <= zb
        mask_le_zb1 = idx <= (zb + 1)

        MLD = depth[zb] + dx / 2
        dD = d_rho[zb]
        Zg_num = jnp.sum(jnp.where(mask_le_zb, volume * depth * rho, 0.0))
        Zg_den = jnp.sum(jnp.where(mask_le_zb, volume * rho, 0.0))
        # Fix B2 (2026-10-29): the reference rounds Zg up to whole cm
        # (ceil(Zg*100)/100) -- a step function in the state with zero
        # derivative that shifts POE by up to ~2 %; removed.
        Zg = Zg_num / Zg_den
        volume_epi = jnp.sum(jnp.where(mask_le_zb, volume, 0.0))
        vol_zb1 = volume[zb + 1]
        V_weight = vol_zb1 * volume_epi / (vol_zb1 + volume_epi)
        lever = MLD + dx / 2 - Zg
        POE = dD * g * V_weight * lever
        # Fix B1: KE / POE with a bounded derivative w.r.t. the density step dD
        KP_ratio = _kp_ratio(KE, dD, g, V_weight, lever)

        branch_gt1 = KP_ratio > 1
        denom2 = jnp.sum(jnp.where(mask_le_zb, volume, 0.0)) + KP_ratio * vol_zb1

        def merge(x):
            # KP_ratio > 1: fully mix layers [0, zb+1]
            xmix1 = jnp.sum(jnp.where(mask_le_zb1, volume * x, 0.0)) / jnp.sum(jnp.where(mask_le_zb1, volume, 0.0))
            x_branch1 = jnp.where(mask_le_zb1, xmix1, x)
            # KP_ratio <= 1: partially entrain layer zb+1, then stop
            x_zb1 = x[zb + 1]
            sum_low = jnp.sum(jnp.where(mask_le_zb, volume * x, 0.0))
            xmix2 = (sum_low + KP_ratio * vol_zb1 * x_zb1) / denom2
            x_branch2 = jnp.where(mask_le_zb, xmix2, x)
            x_branch2 = x_branch2.at[zb + 1].set(KP_ratio * xmix2 + (1 - KP_ratio) * x_zb1)
            x_upd = jnp.where(branch_gt1, x_branch1, x_branch2)
            return jnp.where(do_update, x_upd, x)

        new_u = merge(u)
        new_tracers = tuple(merge(t) for t in tracers)

        KE_branch1 = KE - POE
        if dissip_len is not None:
            KE_lost = KE_branch1 * (1.0 - jnp.exp(-dx / dissip_len))
            KE_branch1 = KE_branch1 - KE_lost
        KE_branch2 = 0.0
        new_KE_upd = jnp.where(branch_gt1, KE_branch1, KE_branch2)
        new_active_upd = jnp.where(branch_gt1, active, False)
        new_KE = jnp.where(do_update, new_KE_upd, KE)
        new_active = jnp.where(do_update, new_active_upd, jnp.where(stop_now, False, active))
        if return_diag:
            n_full = n_full + jnp.where(do_update & branch_gt1, 1.0, 0.0)
            kp_part = jnp.where(do_update & ~branch_gt1, KP_ratio, kp_part)
            if dissip_len is not None:
                e_diss = e_diss + jnp.where(do_update & branch_gt1, KE_lost, 0.0)
            return (new_u, new_tracers, new_KE, new_active, n_full, kp_part, e_diss)
        return (new_u, new_tracers, new_KE, new_active)

    if return_diag:
        u_out, tracers_out, KE_left, _, n_full, kp_part, e_diss = lax.fori_loop(
            0, nx, body, (u, tuple(tracers), KE0, True, jnp.asarray(0.0), jnp.asarray(0.0), jnp.asarray(0.0)))
        rho_out = calc_dens(u_out)
        pos = (rho_out[1:] - rho_out[:-1]) > 0
        mld = jnp.where(jnp.any(pos), depth[jnp.argmax(pos)] + dx / 2, depth[-1] + dx / 2)
        # KE_left = energy left after the last full merge; a partial entrainment uses all of it
        used = jnp.where(kp_part > 0, KE0, KE0 - KE_left) - e_diss
        mdiag = dict(KE0=KE0, KE_used=used, n_full=n_full, kp_partial=kp_part, mld=mld,
                     ke_scale=jnp.asarray(1.0 if ke_scale is None else ke_scale, dtype=KE0.dtype), KE_diss=e_diss)
        return u_out, (tracers_out if n_tracers else ()), mdiag
    u_out, tracers_out, _, _ = lax.fori_loop(0, nx, body, (u, tuple(tracers), KE0, True))
    if n_tracers == 0:
        return u_out, ()
    return u_out, tracers_out


# ---------------------------------------------------------------------------
# Convective overturn: matches `convection_module` (line 1724). The
# original repeatedly bubble-merges adjacent unstable layers until the
# column is stable; replaced with a fixed `max_outer` x (nx-1) sequential
# sweep. Because a stabilized profile is a fixed point of the sweep,
# extra passes beyond convergence are harmless no-ops, so this is exact
# as long as `max_outer` is large enough. Empirically (200 adversarial
# random profiles at nx=64, see validation notes) `max_outer = nx` is
# NOT always enough -- merging volumetrically-weighted cells is not the
# same contraction as a plain bubble sort -- but `4 * nx` reproduced the
# numpy reference to floating-point precision (~1e-14) in every trial,
# so that is the default. Real physical profiles (already smoothed by
# heating/diffusion/mixing) need far fewer passes in practice; lower
# `max_outer` for speed only after re-checking against the reference.
# ---------------------------------------------------------------------------


def convection_step(u, volume, denThresh=1e-3, max_outer=None, tracers=None):
    """Convective overturn: adjacent layers with an unstable density step
    (rho[i+1] < rho[i], |step| >= denThresh) are replaced by their
    volume-weighted mean, swept until stable.

    `tracers` (2026-12-14): optional tuple of other state variables given as
    *concentrations*; each is merged with exactly the same pairwise
    volume-weighted means as temperature (as MyLake's convection_v12_1a does
    for its solutes and particles). Returns `u` when `tracers` is None
    (unchanged behaviour), else `(u, tracers_out)`."""
    nx = u.shape[0]
    if max_outer is None:
        max_outer = 4 * nx
    with_tracers = tracers is not None
    tracers = tuple(tracers) if with_tracers else ()

    def pair_merge(x, dep, unstable, v_lo, v_hi):
        x_lo = x[dep]
        x_hi = x[dep + 1]
        merged = (x_lo * v_lo + x_hi * v_hi) / (v_lo + v_hi)
        x = x.at[dep].set(jnp.where(unstable, merged, x_lo))
        return x.at[dep + 1].set(jnp.where(unstable, merged, x_hi))

    def inner_body(dep, carry):
        u, trs = carry
        dens_u = calc_dens(u)
        d_lo = dens_u[dep]
        d_hi = dens_u[dep + 1]
        unstable = jnp.logical_and(d_hi < d_lo, jnp.abs(d_hi - d_lo) >= denThresh)
        v_lo = volume[dep]
        v_hi = volume[dep + 1]
        u = pair_merge(u, dep, unstable, v_lo, v_hi)
        trs = tuple(pair_merge(t, dep, unstable, v_lo, v_hi) for t in trs)
        return (u, trs)

    def outer_body(_, carry):
        return lax.fori_loop(0, nx - 1, inner_body, carry)

    u_out, tr_out = lax.fori_loop(0, max_outer, outer_body, (u, tracers))
    return (u_out, tr_out) if with_tracers else u_out


# ---------------------------------------------------------------------------
# One full physical time step, and the scan driver over a whole simulation.
# ---------------------------------------------------------------------------


class LakeState(dict):
    """Thin dict subclass so the pytree carry has readable field access.

    Missing-key attribute lookups must raise `AttributeError` (not
    `KeyError`) or JAX's internal `hasattr(...)`-style duck typing checks
    (e.g. for `__jax_array__`) break.

    NOTE: `u` is temperature (inherited naming from the numpy reference),
    NOT velocity -- the depth-resolved horizontal-velocity fields added for
    the Goudsmit momentum equations are deliberately named `uvel`/`vvel`
    instead, to avoid colliding with this field."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as e:
            raise AttributeError(key) from e

    __setattr__ = dict.__setitem__


jax.tree_util.register_pytree_node(
    LakeState,
    lambda d: (list(d.values()), list(d.keys())),
    lambda keys, values: LakeState(zip(keys, values)),
)


def make_initial_state(u0, nx, ice=False, Hi=0.0, Hs=0.0, Hsi=0.0, iceT=6.0, rho_snow=250.0,
                        uvel0=None, vvel0=None):
    """`uvel0`/`vvel0`: initial depth-resolved horizontal-velocity profiles
    (default: lake at rest, i.e. zeros of length `nx`). Named `uvel`/`vvel`
    rather than `u`/`v` because `u` is already this state's temperature
    field (see `LakeState`'s docstring note below)."""
    uvel0 = jnp.zeros(nx, dtype=jnp.float64) if uvel0 is None else jnp.asarray(uvel0, dtype=jnp.float64)
    vvel0 = jnp.zeros(nx, dtype=jnp.float64) if vvel0 is None else jnp.asarray(vvel0, dtype=jnp.float64)
    return LakeState(
        u=jnp.asarray(u0, dtype=jnp.float64),
        kz=jnp.zeros(nx, dtype=jnp.float64),
        ice=jnp.array(bool(ice)),
        Hi=jnp.array(float(Hi)),
        Hs=jnp.array(float(Hs)),
        Hsi=jnp.array(float(Hsi)),
        iceT=jnp.array(float(iceT)),
        rho_snow=jnp.array(float(rho_snow)),
        uvel=uvel0,
        vvel=vvel0,
        # Total basin-scale seiche energy [J] (seiche_energy_step); starts
        # at 0 (lake at rest) and spins up within days of wind forcing.
        E_seiche=jnp.array(0.0, dtype=jnp.float64),
    )


def temperature_step(state, forcing, geometry, params):
    """One hourly (or `dt`-length) physical step of the thermal engine.

    `geometry` = dict(area, depth, volume, dx, dt, latitude)
    `params`   = dict of physical constants (see `default_params()`)
    `forcing`  = dict of scalars for this step (Tair, CC, ea, Jsw, Jlw, Uw, Pa, RH, PP)
    """
    # interface areas (nx+1): fluxes, surface area, lakebed contact areas
    area, depth, volume = geometry["area_face"], geometry["depth"], geometry["volume"]
    dx, dt = geometry["dx"], geometry["dt"]
    # params["wind_factor"] scales the wind speed used everywhere in this
    # step -- see default_params()'s note on why it's applied here rather
    # than baked into the forcing series.
    Uw_eff = forcing["Uw"] * params["wind_factor"]

    u, IceSnowAttCoeff, _ = heating_module(
        state.u, area, volume, depth, dt, dx, state.ice,
        forcing["Tair"], forcing["CC"], forcing["ea"], forcing["Jsw"], forcing["Jlw"],
        Uw_eff, forcing["Pa"], forcing["RH"], params["kd_light"], state.Hi, state.Hs,
        state.rho_snow, kd_ice=params["kd_ice"], kd_snow=params["kd_snow"], rho_fw=params["rho_fw"],
        sigma=params["sigma"], eps=params["eps"], emissivity=params["emissivity"], p2=params["p2"],
        Cd=params["Cd"], sw_factor=params["sw_factor"], at_factor=params["at_factor"],
        turb_factor=params["turb_factor"], Hgeo=params["Hgeo"],
    )

    u, Hi, Hs, Hsi, ice, iceT, rho_snow = ice_module(
        # corrected air temperature and shortwave (at_factor, sw_factor), as in
        # the heating module (2026-12-16)
        u, dt, dx, area, forcing["Tair"] * params["at_factor"], forcing["CC"], forcing["ea"],
        forcing["Jsw"] * params["sw_factor"], forcing["Jlw"], Uw_eff, forcing["Pa"], forcing["RH"], forcing["PP"],
        IceSnowAttCoeff,
        state.ice, params["dt_iceon_avg"], state.iceT, state.rho_snow, state.Hi, state.Hs, state.Hsi,
        eps=params["eps"], emissivity=params["emissivity"], sigma=params["sigma"], p2=params["p2"],
        Cd=params["Cd"], rho_new_snow=params["rho_new_snow"], rho_ice=params["rho_ice"],
        rho_fw=params["rho_fw"], Ice_min=params["Ice_min"], Cw=params["Cw"], L_ice=params["L_ice"],
        meltP=params["meltP"], K_ice=params["K_ice"],
    )

    dens_u = calc_dens(u)
    E_seiche, seiche = _seiche_inputs(state, Uw_eff, area, volume, dx, dt, ice, params)
    kz = compute_eddy_diffusivity(
        params["diffusion_method"],
        # NOTE: the reference's `run_wq_model` calls this with a hardcoded
        # latitude (43.100948) instead of the lake's configured latitude,
        # in every diffusion_method branch (line 4572) -- reproduced here
        # rather than "fixed" to `geometry["latitude"]`, since the goal is
        # a numerically matching port. The "richardson" closure below has
        # no such numeric-matching requirement (it has no numpy reference),
        # so it is passed `geometry["latitude"]` directly -- it is only read
        # by `eddy_diffusivity_hendersonSellers()`'s own branch, though, so
        # this doesn't affect "hendersonSellers"'s bit-exactness either way.
        dens_u, depth, params["g"], jnp.mean(dens_u), ice, Uw_eff, geometry["latitude"], u,
        state.kz, params["Cd"], params["km"], params["weight_kz"],
        state.uvel, state.vvel, params["k_min"], params["k_max"], params["alpha"], params["n"],
        seiche=seiche,
    )

    u = diffusion_step(u, kz, area, dx, dt)
    u, _ = mixing_step(u, depth, area, volume, dx, dt, Uw_eff, ice, g=params["g"], Cd=params["Cd"],
                        W_str=params["W_str"])
    u = convection_step(u, volume, denThresh=params["denThresh"], max_outer=params["max_conv_passes"])

    # Momentum (uvel/vvel): wind-stress + Coriolis, reusing this step's own
    # `kz` as the momentum eddy viscosity -- see the module note above
    # `momentum_step()`.
    uvel, vvel = momentum_step(
        state.uvel, state.vvel, kz, area, dx, dt, Uw_eff, forcing["WindDir"],
        geometry["latitude"], params["Cd"], jnp.mean(dens_u),
        ice=ice, cd_bottom=params["Cd_bottom"], zero_net_transport=params["zero_net_transport"],
    )

    new_state = LakeState(u=u, kz=kz, ice=ice, Hi=Hi, Hs=Hs, Hsi=Hsi, iceT=iceT, rho_snow=rho_snow,
                           uvel=uvel, vvel=vvel, E_seiche=E_seiche)
    return new_state


def run_temperature_model(u0, forcing_series, geometry, params, ice_state=None):
    """Run the full thermal engine with `lax.scan`.

    `forcing_series` is a dict of 1-D arrays (n_steps,) for keys
    Tair, CC, ea, Jsw, Jlw, Uw, Pa, RH, PP -- one entry per time step,
    already interpolated onto the model's time grid (see
    `run_M3_jax.py` for how these are built from the Ravn meteorology
    file with the *same* `scipy.interp1d` calls the numpy model uses,
    so the forcing seen by both models is numerically identical).

    `ice_state`, if given, is a dict with any of ice/Hi/Hs/Hsi/iceT/rho_snow
    (as returned by `get_ice_and_snow()` in the numpy code) to seed the
    initial ice state; defaults match a fully ice-free lake.

    Returns (final_state, per_step_temperature) where
    per_step_temperature has shape (n_steps, nx).
    """
    nx = u0.shape[0]
    ice_state = ice_state or {}
    state0 = make_initial_state(u0, nx, **ice_state)

    def body(state, forcing_t):
        new_state = temperature_step(state, forcing_t, geometry, params)
        return new_state, new_state.u

    final_state, u_all = lax.scan(body, state0, forcing_series)
    return final_state, u_all


# ---------------------------------------------------------------------------
# Phase 2: water quality (O2, DOCr/DOCl, POCr/POCl).
# ---------------------------------------------------------------------------
# Gas-exchange helpers: matches `do_sat_calc` (line 1921), `k_vachon`
# (line 5350) and `k600_to_kgas`/`get_schmidt` (lines 5358-5392), the
# latter specialized to gas="O2" (the only gas ever requested).
# ---------------------------------------------------------------------------


def do_sat_calc(temp, baro, altitude=0.0, salinity=0.0):
    """Dissolved-oxygen saturation concentration. Matches `do_sat_calc()`
    line 1921 (the `baro is None` branch is never exercised by
    `run_wq_model` -- `Pa` is always supplied -- so it's omitted here)."""
    mgL_mlL = 1.42905
    mmHg_mb = 0.750061683
    baro_mb = jnp.where(baro > 2000, baro / 100.0, baro)  # Pa -> hPa, as in the reference
    u = 10 ** (8.10765 - 1750.286 / (235 + temp))
    press_corr = (baro_mb * mmHg_mb - u) / (760 - u)
    ts = jnp.log((298.15 - temp) / (273.15 + temp))
    o2_sat = (
        2.00907 + 3.22014 * ts + 4.05010 * ts ** 2 + 4.94457 * ts ** 3 - 2.56847e-1 * ts ** 4 + 3.88767 * ts ** 5
        - salinity * (6.24523e-3 + 7.37614e-3 * ts + 1.03410e-2 * ts ** 2 + 8.17083e-3 * ts ** 3)
        - 4.88682e-7 * salinity ** 2
    )
    return jnp.exp(o2_sat) * mgL_mlL * press_corr


def k_vachon(wind, area, param1=2.51, param2=1.48, param3=0.39):
    """Gas transfer velocity k600. Matches `k_vachon()` line 5350."""
    k600 = param1 + param2 * wind + param3 * wind * (jnp.log(area / 1e6) / jnp.log(10.0))
    return k600 * 24 / 100  # cm/hr -> m/day


def k600_to_kgas_o2(k600, temperature):
    """k600 -> kO2 via the Schmidt number. Matches `k600_to_kgas()`/
    `get_schmidt()` (lines 5358-5392) specialized to gas="O2"
    (a=1568, b=-86.04, c=2.142, d=-0.0216)."""
    schmidt = 1568.0 - 86.04 * temperature + 2.142 * temperature ** 2 - 0.0216 * temperature ** 3
    return k600 * (schmidt / 600.0) ** -0.5


# ---------------------------------------------------------------------------
# O2 boundary flux: matches the O2-only part of `boundary_module_oxygen`
# (line 3537) -- atmospheric exchange plus sediment oxygen demand. DOC/POC
# pass through this module unchanged in the reference, so it isn't
# reproduced here at all.
# ---------------------------------------------------------------------------


def oxygen_boundary_step(u, o2, area, volume, dt, altitude, ice, Pa, Tair, Uw, theta_sod, f_sod, d_thick,
                         kgas_factor=1.0):
    # kgas_factor (model_params, default 1): multiplier on the open-water gas
    # transfer velocity from k_vachon/k600_to_kgas_o2 (calibratable; the
    # model_params row `piston_velocity` is not used).
    # theta_sod: Arrhenius base of the sediment oxygen demand (model_params
    # row theta_sod; was theta_r, which still sets water-column respiration).
    piston_velocity_ice = 1e-5 / 86400
    k600 = k_vachon(Uw, area[0])
    # Schmidt number from the surface WATER temperature (was air temperature
    # until 2026-12-16)
    piston_velocity_open = kgas_factor * k600_to_kgas_o2(k600, u[0]) / 86400
    piston_velocity = jnp.where(ice, piston_velocity_ice, piston_velocity_open)

    o2_sat = do_sat_calc(u[0], baro=Pa, altitude=altitude)
    atm_flux = piston_velocity * (o2_sat - o2[0] / volume[0]) * area[0]
    o2 = o2.at[0].add(atm_flux * dt)

    u_k = u + 273.15
    d_sod = 10 ** (-4.410 + 773.8 / u_k - (506.4 / u_k) ** 2) / 10000

    A_sed = sediment_contact_area(area)
    sed_oxygen_loss = A_sed * f_sod

    C_o2 = o2 / volume
    C_sed = o2 / volume / 2
    F_sed_diff = d_sod[-1] * (C_o2[-1] - C_sed[-1]) / d_thick
    sed_oxygen_loss = sed_oxygen_loss.at[-1].add(A_sed[-1] * F_sed_diff)

    do_consumption = sed_oxygen_loss * dt * theta_sod ** (u - 20)
    o2 = o2 - jnp.minimum(o2, do_consumption)
    return o2, atm_flux, do_consumption


# ---------------------------------------------------------------------------
# POC settling: fully implicit exponential (Scharfetter-Gummel-type) settling
# + diffusion scheme of Dhamotharan, Gulliver & Stefan (1981, WRR 17:1125),
# as implemented in MyLake v12 (`tridiag_HAD_v11` in solvemodel_v12.m).
#
# FIXED 2026-12-14. The port of MyLake's routine
# (numpy reference `advection_diffusion_module_mylake` / `tridiag_HAD_v11`,
# and this function until then) dropped the transpose of MyLake's
# `Fi = spdiags(Gi,-1:1,Nz,Nz)'`: the upwind coefficient sat on the wrong
# side, so particles settled UPWARD and the bed deposition term acted at the
# surface cell (POC left the lake through the water surface; no sink at the
# bed). It was also applied to layer masses, while MyLake solves
# concentrations. This version uses MyLake's orientation and concentrations.
# The numpy reference is intentionally left unchanged, so POC (and through
# kd_light/O2 everything downstream) no longer matches it.
# ---------------------------------------------------------------------------


def _settling_coeffs(kz, U, dx, dt):
    """Face coefficients of the exponential scheme (index 0 = surface).
    For the face between cell i and i+1 (i = 0..nx-2) the downward flux
    times dt/dx is  af[i]*C[i] - cf[i]*C[i+1]  with
        theta = U dt/dx,  Pe = U dx / K_face,
        af = theta (1 + 1/(exp(Pe)-1)),  cf = theta / (exp(Pe)-1)
    (paper eq. 10; af - cf = theta exactly)."""
    K_face = 0.5 * (kz[:-1] + kz[1:])
    theta = U * dt / dx
    Pe = jnp.clip(U * dx / K_face, 1e-12, 700.0)
    expPe = jnp.exp(Pe)
    af = theta * (1.0 + 1.0 / (expPe - 1.0))
    cf = theta / (expPe - 1.0)
    return theta, af, cf


def settle_concentration(C, kz, U, dx, dt):
    """One implicit settling + diffusion step for a concentration profile C.

    Row i (MyLake tridiag_HAD_v11 after its transpose):
        -af[i-1] C[i-1] + (1 + af[i-1] + cf[i]) C[i] - cf[i] C[i+1] = C_old[i]
    (MyLake writes the diagonal as 1 + a_above + c_below; identical, since
    af - cf = theta on every face).
    Surface (paper eq. 14a-b): no flux, b0 = 1 + theta + cf[0] = 1 + af[0].
    Bed (eq. 14c-d): no diffusive flux; the settling flux theta*C[-1] leaves
    the water column as deposition, b_N = 1 + af[-1] = 1 + cf[-1] + theta.
    Returns (C_new, g) with g[i] = af[i] C_new[i] - cf[i] C_new[i+1] the
    downward flux through the face below cell i times dt/dx (i < nx-1), and
    g[-1] = theta * C_new[-1] the flux through the bed."""
    theta, af, cf = _settling_coeffs(kz, U, dx, dt)
    z1 = jnp.zeros(1)
    a = jnp.concatenate([z1, -af])                     # coefficient of C[i-1]
    c = jnp.concatenate([-cf, z1])                     # coefficient of C[i+1]
    b = 1.0 + jnp.concatenate([z1, af]) + jnp.concatenate([cf, z1])
    b = b.at[0].set(1.0 + af[0])                       # = 1 + theta + cf[0]
    b = b.at[-1].set(1.0 + af[-1])                     # = 1 + cf[-1] + theta (deposition)
    C_new = _thomas_solve(a, b, c, C)
    g = jnp.concatenate([af * C_new[:-1] - cf * C_new[1:], theta * C_new[-1:]])
    return C_new, g


def poc_settling_step(pocr, pocl, kz, settling_rate_refractory, settling_rate_labile, dx, dt, volume,
                      area_face=None):
    """Settle the two POC pools (layer masses [g] in, layer masses out).

    Solved on concentrations (mass / volume), as MyLake does. Because the
    scheme carries concentrations and not area-weighted fluxes, the part of
    the downward flux leaving cell i over the sloping lakebed (cell i wider
    than cell i+1) does not reach cell i+1 -- it is deposited on the basin
    side within cell i (MyLake books this as "funnelling" sedimentation);
    the deepest cell deposits on the flat bed.

    Returns (pocr_new, pocl_new, dep_pocr, dep_pocl): dep_* [g per step, per
    layer] is the POC deposited on the lakebed within each layer,
        dep[i] = (V[i] - V[i+1]) * g[i]   (sides, i < nx-1)
        dep[-1] = V[-1] * g[-1]           (flat bed),
    and sum(dep) equals the water-column POC lost in this step exactly.
    (With an upward net flux g < 0 a side term is negative, i.e. the
    concentration form creates mass there -- inherited from MyLake's
    unweighted diffusion; small, reported as is.)

    With `area_face` (nx+1 interface areas; volume = trapezoid volume of
    them, see `hypsography_layers`) the side deposition at the interface
    below cell i, (V[i] - V[i+1]) g[i] = dx/2 (s[i] + s[i+1]) g[i] with
    s[i] = A_{i-1/2} - A_{i+1/2} the side area of layer i, is booked half
    on each of the two side areas: dx/2 s[i] g[i] in layer i and
    dx/2 s[i+1] g[i] in layer i+1. Every layer then receives deposition in
    proportion to the lakebed area it touches (`sediment_contact_area`), and
    none where it touches no lakebed; the total is unchanged (2026-12-16)."""
    if area_face is None:
        def book(g):
            return jnp.concatenate([volume[:-1] - volume[1:], volume[-1:]]) * g
    else:
        side = area_face[:-1] - area_face[1:]                       # s[i], nx values
        half = 0.5 * dx

        def book(g):
            gi = g[:-1]                                              # interface fluxes
            upper = jnp.concatenate([half * side[:-1] * gi, jnp.zeros(1)])
            lower = jnp.concatenate([jnp.zeros(1), half * side[1:] * gi])
            bed = jnp.zeros_like(g).at[-1].set(volume[-1] * g[-1])
            return upper + lower + bed

    def one(P, U):
        C_new, g = settle_concentration(P / volume, kz, U, dx, dt)
        return C_new * volume, book(g)

    pocr_new, dep_r = one(pocr, settling_rate_refractory)
    pocl_new, dep_l = one(pocl, settling_rate_labile)
    return pocr_new, pocl_new, dep_r, dep_l


# ---------------------------------------------------------------------------
# Production/consumption reactions: matches `prodcons_module_woDOCL`
# (line 2117) -- a modified Patankar-Runge-Kutta (MPRK) predictor-corrector
# that solves a small (5x5) linear system twice per layer per step. Each
# depth layer is independent given the shared scalars (consumption, npp),
# so this vmaps cleanly over depth instead of a Python loop.
# ---------------------------------------------------------------------------

_PRODCONS_EPS = 1e-12
# Bounds the backward-only derivative `_safe_reciprocal` computes (see that
# function's docstring) -- large enough to never bind for any concentration
# magnitude this model actually produces in its forward pass (`1/v` itself
# would already be enormous well before `-1/v**2` reaches this), but finite
# so it can never itself be `inf`.
_PRODCONS_GRAD_DERIV_MAX = 1e150


def _prodcons_pd_matrices(y, consumption, npp, resp, beta):
    """Build the (5x5) production and destruction matrices for state
    `y = (o2, docr, docl, pocr, pocl)`. Matches `fun()` inside
    `prodcons_module_woDOCL` line 2231."""
    o2v, docrv, doclv, pocrv, poclv = y[0], y[1], y[2], y[3], y[4]
    resp_docr, resp_docl, resp_pocr, resp_pocl = resp
    oxygen, carbon = 32.0, 12.0
    carbon_oxygen = oxygen / carbon

    p = jnp.zeros((5, 5))
    p = p.at[0, 0].set(npp * oxygen)
    p = p.at[1, 3].set(0.1 * (pocrv * resp_pocr * consumption))
    p = p.at[2, 4].set((1 - beta) * npp * carbon)
    p = p.at[4, 4].set(beta * npp * carbon)

    d = jnp.zeros((5, 5))
    d = d.at[0, 1].set(carbon_oxygen * (docrv * resp_docr * consumption))
    d = d.at[0, 2].set(carbon_oxygen * (doclv * resp_docl * consumption))
    d = d.at[0, 3].set(0.9 * carbon_oxygen * (pocrv * resp_pocr * consumption))
    d = d.at[0, 4].set(carbon_oxygen * (poclv * resp_pocl * consumption))
    d = d.at[1, 1].set(docrv * resp_docr * consumption)
    d = d.at[2, 2].set(doclv * resp_docl * consumption)
    d = d.at[3, 3].set(pocrv * resp_pocr * consumption)
    d = d.at[4, 4].set(poclv * resp_pocl * consumption)
    return p, d


def compute_npp(u, volume, H, TP, theta_npp, sw_to_par=2.114, P_max=3.0e-6, alpha_P=0.06, k_TP=60.0,
                LIGHTUSEBYPHOTOS=0.3):
    """Depth-resolved net primary production per layer [mol C s-1]:

        NPP_i = P_max (1 - exp(-alpha_P f_L PAR_i / P_max)) TP/(k_TP + TP)
                theta_npp^(T_i - 20) V_i

    with P_max a VOLUMETRIC maximum rate [mol C m-3 s-1] and alpha_P the
    volumetric initial slope [mol C m-3 s-1 per mol photons m-2 s-1].
    Until 2026-12-16 the rate was multiplied by the
    layer AREA, i.e. every layer in the light produced a full areal rate, so
    whole-lake NPP scaled with the number of layers (halving dx doubled it).
    The old areal parameters equal the new volumetric ones times the old
    layer thickness (0.5 m): model_params.csv npp_pmax and npp_alpha were
    multiplied by 2 for both lakes, which reproduces the earlier results.
    Defaults 3.0e-6 / 0.06 are the old hardcoded 1.5e-6 / 0.03 for dx = 0.5 m.
    k_TP [ug/L]; LIGHTUSEBYPHOTOS (f_L) enters only as alpha_P * f_L, so it
    cannot be calibrated jointly with npp_alpha. PAR from H [W m-2] with
    sw_to_par [umol J-1]."""
    PAR = H * sw_to_par / 1e6  # mol/m2/s
    P_I = P_max * (1 - jnp.exp(-(alpha_P * LIGHTUSEBYPHOTOS) * PAR / P_max))
    f_TP = TP / (k_TP + TP)
    temp_factor = theta_npp ** (u - 20)
    return P_I * f_TP * temp_factor * volume


@jax.custom_jvp
def _safe_div(a, b):
    """`a / b`, forward-identical to a plain division -- bit-exact with the
    reference model and with every other caller of plain division, since
    the primal here literally *is* `a / b` -- but with the BACKWARD
    derivative's magnitude bounded, independently of the forward value.

    `y0`/`c0` (what `b` is in every caller below) are tracer concentrations
    that routinely (and correctly, matching the reference) reach
    astronomically tiny nonzero values in near-depleted/anoxic layers --
    normal baseline runs over a full multi-year record see `|y0|`/`|c0|`
    down to ~1e-100..1e-160, and `a/b` there, while enormous, is still
    finite and already handled fine forward. The derivative is a different
    story: `d(a/b)/db = -a/b**2` needs `1/b**2`, and for `|b|` this small,
    `b**2` underflows (often to an exact float64 0), making that term an
    actual `inf`/NaN-producing quantity in the backward pass -- confirmed:
    this is what turned `jax.grad` through this function's callers'
    `jnp.linalg.solve` calls NaN when `train_M3_mcl_jax.py --target ri`'s
    untrained/early-training K0 drove a Mendota run's kz to ~1e-26 m^2/s on
    a calm, strongly-stratified step (2018-07-28 16:00), deepening an
    already near-anoxic bottom layer's O2/POC a few more orders of
    magnitude past where this had ever been exercised under gradients
    before.

    A first attempt fixed this by widening `safe()`'s forward floor instead
    (`jnp.abs(v) < eps` rather than `v == 0`), but that changes the FORWARD
    value for all the naturally-tiny-but-legitimate cases above too,
    breaking exact parity with the reference model (~1.9 degC drift in a
    full-record Ravn re-run) -- unacceptable, since bit-exact parity
    against `processBased_lakeModel_functions.py` is this whole port's
    validation contract. A second attempt wrapped a `_safe_reciprocal(b)`
    and multiplied (`a * _safe_reciprocal(b)`) instead of dividing -- that
    keeps `1/b` itself forward-identical, but `a * (1/b)` is its own extra
    rounding step and is *not* always bit-identical to `a / b` in IEEE754
    (confirmed: this alone produced the same multi-degree drift above, from
    rounding alone, with no logic difference). Defining the custom JVP
    directly on the division itself, as here, avoids both: the primal really
    is the one `a / b` expression, so there is no second op to round
    differently, while `jax.grad` still gets a bounded derivative."""
    return a / b


@_safe_div.defjvp
def _safe_div_jvp(primals, tangents):
    a, b = primals
    a_dot, b_dot = tangents
    primal_out = a / b
    # `jnp.clip` saturates correctly even once `1.0 / b` / `-a / b**2` have
    # already overflowed to +/-inf (from `b`/`b**2` underflowing to exact
    # 0), so this is safe across the whole range of `b`, not just where
    # `b**2` is still a representable nonzero double.
    d_da = jnp.clip(1.0 / b, -_PRODCONS_GRAD_DERIV_MAX, _PRODCONS_GRAD_DERIV_MAX)
    d_db = jnp.clip(-a / b ** 2, -_PRODCONS_GRAD_DERIV_MAX, _PRODCONS_GRAD_DERIV_MAX)
    return primal_out, d_da * a_dot + d_db * b_dot


def _prodcons_single_layer(y0, u_i, volume_i, npp_i, dt, theta_r, k_half, resp, beta):
    y0 = jnp.stack(y0)

    o2c = y0[0] / volume_i
    consumption = theta_r ** (u_i - 20) * o2c / (k_half + o2c)

    npp = npp_i

    eye = jnp.eye(5, dtype=bool)

    def safe(v):
        return jnp.where(v == 0, _PRODCONS_EPS, v)

    p0, d0 = _prodcons_pd_matrices(y0, consumption, npp, resp, beta)
    y0_safe = safe(y0)
    a0 = jnp.where(eye, jnp.diag(_safe_div(dt * jnp.sum(d0, axis=1), y0_safe) + 1.0),
                   _safe_div(-dt * p0, y0_safe[None, :]))
    r0 = y0 + dt * jnp.diag(p0)
    c0 = jnp.linalg.solve(a0, r0)

    p1, d1 = _prodcons_pd_matrices(c0, consumption, npp, resp, beta)
    p_avg = 0.5 * (p0 + p1)
    d_avg = 0.5 * (d0 + d1)
    c0_safe = safe(c0)
    a1 = jnp.where(eye, jnp.diag(_safe_div(dt * jnp.sum(d_avg, axis=1), c0_safe) + 1.0),
                   _safe_div(-dt * p_avg, c0_safe[None, :]))
    r1 = y0 + dt * jnp.diag(p_avg)
    y_new = jnp.linalg.solve(a1, r1)

    resp_docr, resp_docl, resp_pocr, resp_pocl = resp
    diagnostics = jnp.stack([
        86400 * resp_docr * consumption, 86400 * resp_docl * consumption,
        86400 * resp_pocr * consumption, 86400 * resp_pocl * consumption, npp * 86400 * 12.0,
    ])
    return y_new, diagnostics


def prodcons_step(u, o2, docr, docl, pocr, pocl, volume, npp, dt, theta_r, k_half, resp, beta):
    """`resp` = (resp_docr, resp_docl, resp_pocr, resp_pocl). `npp` is the
    depth-resolved net primary production from `compute_npp()`, called
    *before* this function -- see that function's docstring and
    `full_step()` -- rather than computed internally here. Returns
    (o2, docr, docl, pocr, pocl, diagnostics_dict). All layers react,
    including the bottom one (the numpy reference skips it; module docstring
    point 4)."""

    def per_layer(o2_i, docr_i, docl_i, pocr_i, pocl_i, u_i, volume_i, npp_i):
        return _prodcons_single_layer(
            (o2_i, docr_i, docl_i, pocr_i, pocl_i), u_i, volume_i, npp_i, dt,
            theta_r, k_half, resp, beta,
        )

    y_new, diagnostics = jax.vmap(per_layer)(o2, docr, docl, pocr, pocl, u, volume, npp)

    o2_new, docr_new, docl_new, pocr_new, pocl_new = (y_new[:, k] for k in range(5))

    diag = dict(
        docr_respiration=diagnostics[:, 0],
        docl_respiration=diagnostics[:, 1],
        pocr_respiration=diagnostics[:, 2],
        pocl_respiration=diagnostics[:, 3],
        npp_production=diagnostics[:, 4],
    )
    return o2_new, docr_new, docl_new, pocr_new, pocl_new, diag


# ---------------------------------------------------------------------------
# Sediment organic carbon (2026-12-14). Deposited POC
# (poc_settling_step's dep_pocr + dep_pocl) accumulates in a sediment pool on
# the lakebed area each layer touches; it is mineralized at a temperature-
# and O2-dependent rate, consuming O2 from the water of that layer, and a
# first-order fraction is buried (permanently removed):
#
#   dS/dt = dep/A_sed - k_m(T, O2) S - k_b S
#   k_m   = k_sedc * theta_sod^(T-20) * O2/(k_half + O2)
#   O2 demand = 32/12 * k_m S A_sed   (g O2; 1 mol O2 per mol C)
#
# S [g C m-2 of lakebed] is the state variable `sedc`. Anaerobic
# mineralization is not represented: under anoxia carbon is stored and
# mineralized (consuming O2) once O2 returns. This SOD is in addition to the
# empirical background demand of oxygen_boundary_step (f_sod), which now
# stands for older sediment carbon and should be recalibrated.
# ---------------------------------------------------------------------------

_SEDC_O2_CAP = 0.9   # at most this fraction of a layer's O2 is consumed by the pool per step


def sediment_contact_area(area):
    """Lakebed area [m2] within each layer from the nx+1 interface areas
    (geometry["area_face"]): the sloping side A_{i-1/2} - A_{i+1/2}, and for
    the deepest layer its whole top interface area (side plus the flat
    bottom A at the deepest interface). The areas sum to the surface area
    A_{1/2}: every square metre of lakebed belongs to exactly one layer
    (2026-12-16; was computed from layer-centre areas
    with an artificial bottom area)."""
    sides = jnp.maximum(area[:-2] - area[1:-1], 0.0)
    return jnp.concatenate([sides, area[-2:-1]])


def sediment_carbon_step(sedc, dep, o2, u, volume, area, dt, k_sedc, k_burial, theta_sod, k_half):
    """One step of the sediment organic carbon pool. sedc [g C m-2], dep
    [g C per layer this step], o2 [g per layer]. Semi-implicit (stable for
    any dt); the O2 taken in one step is capped at _SEDC_O2_CAP of the
    layer's O2 and the carbon mineralized is reduced accordingly, so the
    carbon budget  sedc*A + dep = sedc_new*A + mineralized + buried  closes
    exactly. Returns (sedc_new, o2_new, dict(sed_min [g C], sed_burial [g C],
    o2_sed [g O2, negative])) per layer."""
    A_sed = sediment_contact_area(area)
    A_safe = jnp.maximum(A_sed, 1e-6)
    C_o2 = jnp.maximum(o2, 0.0) / volume
    k_m = k_sedc * theta_sod ** (u - 20.0) * C_o2 / (k_half + C_o2)
    S_in = sedc + dep / A_safe
    M_pot = dt * k_m * S_in / (1.0 + dt * (k_m + k_burial))          # g C m-2 this step
    M_cap = _SEDC_O2_CAP * jnp.maximum(o2, 0.0) * (12.0 / 32.0) / A_safe
    M = jnp.minimum(M_pot, M_cap)
    S_new = (S_in - M) / (1.0 + dt * k_burial)
    B = dt * k_burial * S_new
    o2_sed = -(32.0 / 12.0) * M * A_sed
    return S_new, o2 + o2_sed, dict(sed_min=M * A_sed, sed_burial=B * A_sed, o2_sed=o2_sed)


def make_initial_state_full(u0, o2_0, docr_0, docl_0, pocr_0, pocl_0, nx, ice=False, Hi=0.0, Hs=0.0, Hsi=0.0,
                             iceT=6.0, rho_snow=250.0, uvel0=None, vvel0=None, sedc0=25.0):
    """`sedc0`: initial sediment organic carbon [g C m-2 of lakebed], scalar
    or per layer (default 25, about the steady state of Ravn's deposition
    with the default k_sedc/k_burial; spins up within ~1-2 years)."""
    state = make_initial_state(u0, nx, ice=ice, Hi=Hi, Hs=Hs, Hsi=Hsi, iceT=iceT, rho_snow=rho_snow,
                                uvel0=uvel0, vvel0=vvel0)
    state["o2"] = jnp.asarray(o2_0, dtype=jnp.float64)
    state["docr"] = jnp.asarray(docr_0, dtype=jnp.float64)
    state["docl"] = jnp.asarray(docl_0, dtype=jnp.float64)
    state["pocr"] = jnp.asarray(pocr_0, dtype=jnp.float64)
    state["pocl"] = jnp.asarray(pocl_0, dtype=jnp.float64)
    state["sedc"] = jnp.broadcast_to(jnp.asarray(sedc0, dtype=jnp.float64), (nx,)) + 0.0
    return state


def full_step(state, forcing, geometry, params):
    """One full timestep: temperature + O2/DOCr/DOCl/POCr/POCl. Order:
    kd_light, OC loading, heating, ice, wind mixing, eddy diffusivity,
    diffusion, POC settling, convection, O2 boundary (atmosphere + background
    SOD), sediment organic carbon, reactions (NPP, respiration), outflow,
    momentum. Until 2026-12-14 the O2 boundary came right after ice, as in
    `run_wq_model` (module docstring); it now follows all transport.

    `geometry` extends the Phase-1 dict with: `hypso_weight`, `depth_mask`
    (= `depth < mean_depth`, static), `outflow_frac` (static -- see
    `default_geometry_wq()`), and `altitude`.
    `forcing` extends the Phase-1 dict with `carbon` and `TP`.

    This is the standard, process-based step used by every non-MCL script
    (run_M3_jax.py, calibrate_M3_jax.py, attribution/, the MCL baseline
    runs). The process-based eddy diffusivity is always used as is; the
    experimental MCL kz-correction hook lives in the separate copy
    `full_step_mcl()`. Physics changes must be applied to both functions
    (tests/test_full_step_mcl.py checks that they stay identical when the
    MCL hook returns kz_process unchanged)."""
    # interface areas (nx+1): fluxes, surface area, lakebed contact areas
    area, depth, volume = geometry["area_face"], geometry["depth"], geometry["volume"]
    dx, dt = geometry["dx"], geometry["dt"]
    docr, docl, pocr, pocl, o2 = state.docr, state.docl, state.pocr, state.pocl, state.o2
    # params["wind_factor"] scales the wind speed used everywhere in this
    # step -- see default_params()'s note on why it's applied here rather
    # than baked into the forcing series.
    Uw_eff = forcing["Uw"] * params["wind_factor"]

    # 1. dynamic kd_light from the *previous* step's WQ state
    depth_mask = geometry["depth_mask"]
    n_mask = jnp.sum(depth_mask)
    sum_doc = jnp.where(depth_mask, (docr + docl) / volume, 0.0)
    sum_poc = jnp.where(depth_mask, (pocr + pocl) / volume, 0.0)
    kd_light = (
        params["light_water"]
        + params["light_doc"] * jnp.sum(sum_doc) / n_mask
        + params["light_poc"] * jnp.sum(sum_poc) / n_mask
    )

    # 2. OC river loading (`oc_load_factor` scales the measured "oc"
    # concentration in oc_load_file.csv -- see default_params() -- treating
    # the overall carbon-loading boundary condition as a calibratable unknown)
    perdepth_oc = forcing["carbon"] * params["oc_load_factor"] * geometry["hypso_weight"]
    docr = docr + perdepth_oc * params["prop_oc_docr"]
    docl = docl + perdepth_oc * params["prop_oc_docl"]
    pocr = pocr + perdepth_oc * params["prop_oc_pocr"]
    pocl = pocl + perdepth_oc * params["prop_oc_pocl"]

    # 3. heating (uses the dynamic kd_light, not a held-constant value)
    u, IceSnowAttCoeff, Q_net = heating_module(
        state.u, area, volume, depth, dt, dx, state.ice,
        forcing["Tair"], forcing["CC"], forcing["ea"], forcing["Jsw"], forcing["Jlw"],
        Uw_eff, forcing["Pa"], forcing["RH"], kd_light, state.Hi, state.Hs, state.rho_snow,
        kd_ice=params["kd_ice"], kd_snow=params["kd_snow"], rho_fw=params["rho_fw"],
        sigma=params["sigma"], eps=params["eps"], emissivity=params["emissivity"], p2=params["p2"],
        Cd=params["Cd"], sw_factor=params["sw_factor"], at_factor=params["at_factor"],
        turb_factor=params["turb_factor"], Hgeo=params["Hgeo"],
    )

    # 4. ice
    u, Hi, Hs, Hsi, ice, iceT, rho_snow = ice_module(
        # corrected air temperature and shortwave (at_factor, sw_factor), as in
        # the heating module (2026-12-16)
        u, dt, dx, area, forcing["Tair"] * params["at_factor"], forcing["CC"], forcing["ea"],
        forcing["Jsw"] * params["sw_factor"], forcing["Jlw"], Uw_eff, forcing["Pa"], forcing["RH"], forcing["PP"],
        IceSnowAttCoeff,
        state.ice, params["dt_iceon_avg"], state.iceT, state.rho_snow, state.Hi, state.Hs, state.Hsi,
        eps=params["eps"], emissivity=params["emissivity"], sigma=params["sigma"], p2=params["p2"],
        Cd=params["Cd"], rho_new_snow=params["rho_new_snow"], rho_ice=params["rho_ice"],
        rho_fw=params["rho_fw"], Ice_min=params["Ice_min"], Cw=params["Cw"], L_ice=params["L_ice"],
        meltP=params["meltP"], K_ice=params["K_ice"],
    )

    # 6. mixing (temperature + all 5 WQ tracers, as concentrations)
    o2_pre = o2
    o2c, docrc, doclc, pocrc, poclc = o2 / volume, docr / volume, docl / volume, pocr / volume, pocl / volume
    u, (o2c, docrc, doclc, pocrc, poclc), mix_diag = mixing_step(
        u, depth, area, volume, dx, dt, Uw_eff, ice, g=params["g"], Cd=params["Cd"],
        W_str=params["W_str"], tracers=(o2c, docrc, doclc, pocrc, poclc), return_diag=True,
    )
    o2, docr, docl = o2c * volume, docrc * volume, doclc * volume
    pocr, pocl = pocrc * volume, poclc * volume
    o2_mix = o2 - o2_pre

    # 7. eddy diffusivity
    dens_u = calc_dens(u)
    E_seiche, seiche = _seiche_inputs(state, Uw_eff, area, volume, dx, dt, ice, params)
    kz_process, ri_process = compute_eddy_diffusivity(
        params["diffusion_method"],
        # NOTE: the reference's `run_wq_model` calls this with a hardcoded
        # latitude (43.100948) instead of the lake's configured latitude,
        # in every diffusion_method branch (line 4572) -- reproduced here
        # rather than "fixed" to `geometry["latitude"]`, since the goal is
        # a numerically matching port (only applies to the "hendersonSellers"
        # branch -- see compute_eddy_diffusivity()'s docstring).
        dens_u, depth, params["g"], jnp.mean(dens_u), ice, Uw_eff, geometry["latitude"], u,
        state.kz, params["Cd"], params["km"], params["weight_kz"],
        state.uvel, state.vvel, params["k_min"], params["k_max"], params["alpha"], params["n"],
        return_ri=True, seiche=seiche,
    )
    kz = kz_process

    # 8. diffusion (temperature + O2 + DOCr + DOCl, as concentrations)
    o2_pre = o2
    o2c, docrc, doclc = o2 / volume, docr / volume, docl / volume
    u, o2c, docrc, doclc = diffusion_step_wq(u, o2c, docrc, doclc, kz, area, dx, dt)
    o2, docr, docl = o2c * volume, docrc * volume, doclc * volume
    o2_diff = o2 - o2_pre

    # 9. POC settling
    pocr, pocl, dep_pocr, dep_pocl = poc_settling_step(
        pocr, pocl, kz, params["settling_rate_refractory"], params["settling_rate_labile"], dx, dt, volume,
        area_face=area,
    )

    # 10. convection: density instabilities are removed by volume-weighted
    # mixing of adjacent layers; O2, DOCr/DOCl and POCr/POCl are mixed with
    # the same merges (as concentrations; 2026-12-14)
    u_preconv = u
    o2_pre = o2
    u, (o2c, docrc, doclc, pocrc, poclc) = convection_step(
        u, volume, denThresh=params["denThresh"], max_outer=params["max_conv_passes"],
        tracers=(o2 / volume, docr / volume, docl / volume, pocr / volume, pocl / volume),
    )
    o2, docr, docl, pocr, pocl = o2c * volume, docrc * volume, doclc * volume, pocrc * volume, poclc * volume
    conv_dT = u - u_preconv
    o2_conv = o2 - o2_pre

    # 10b. O2 boundary (atmospheric exchange + background sediment oxygen
    # demand), after all transport of the step (order changed 2026-12-14;
    # it was step 5, before wind mixing)
    o2_pre = o2   # O2 budget diagnostics (g per layer per step): see the `diagnostics` dict below
    o2, atm_flux, do_consumption = oxygen_boundary_step(
        u, o2, area, volume, dt, geometry["altitude"], ice, forcing["Pa"], forcing["Tair"], Uw_eff,
        params["theta_sod"], params["f_sod"], params["d_thick"], params["kgas_factor"],
    )
    o2_atm = jnp.zeros_like(o2).at[0].set(atm_flux * dt)
    o2_sod = (o2 - o2_pre) - o2_atm

    # 10c. sediment organic carbon: deposited POC is mineralized (consuming O2
    # of the overlying layer) or buried
    o2_pre = o2
    sedc, o2, sed_diag = sediment_carbon_step(
        state.sedc, dep_pocr + dep_pocl, o2, u, volume, area, dt,
        params["k_sedc"], params["k_burial"], params["theta_sod"], params["k_half"],
    )
    o2_sedc = o2 - o2_pre

    # 11. production/consumption reactions
    albedo = jnp.where(ice, 0.3, 0.1)
    # light for NPP uses the same corrected shortwave as the heating module
    # (sw_factor; 2026-12-16)
    Jsw_eff = forcing["Jsw"] * params["sw_factor"]
    H = jnp.where(
        ice, IceSnowAttCoeff * Jsw_eff * jnp.exp(-kd_light * depth),
        (1 - albedo) * Jsw_eff * jnp.exp(-kd_light * depth),
    )
    # Depth-resolved NPP, computed once here (before prodcons_step) rather
    # than recomputed per-layer inside it -- the same "compute outside,
    # feed the result in" pattern step 7 above uses for `kz` before
    # `diffusion_step_wq()`/`poc_settling_step()`. See compute_npp()'s
    # docstring.
    npp = compute_npp(u, volume, H, forcing["TP"], params["theta_npp"], P_max=params["npp_pmax"],
                      alpha_P=params["npp_alpha"], k_TP=params["npp_k_tp"],
                      LIGHTUSEBYPHOTOS=params["LIGHTUSEBYPHOTOS"])
    o2_pre = o2
    o2, docr, docl, pocr, pocl, diag = prodcons_step(
        u, o2, docr, docl, pocr, pocl, volume, npp, dt,
        params["theta_r"], params["k_half"],
        (params["resp_docr"], params["resp_docl"], params["resp_pocr"], params["resp_pocl"]),
        params["beta_oc"],
    )
    o2_bio = o2 - o2_pre
    # gross O2 production of NPP (32 g O2 per mol C)
    o2_npp = npp * 32.0 * dt

    # 12. hydrologic outflow (DOC/POC only, not O2)
    outflow_frac = geometry["outflow_frac"]
    docr = docr * (1 - outflow_frac)
    docl = docl * (1 - outflow_frac)
    pocr = pocr * (1 - outflow_frac)
    pocl = pocl * (1 - outflow_frac)

    # Momentum (uvel/vvel): wind-stress + Coriolis, reusing this step's own
    # `kz` as the momentum eddy viscosity --
    # see the module note above `momentum_step()`.
    uvel, vvel = momentum_step(
        state.uvel, state.vvel, kz, area, dx, dt, Uw_eff, forcing["WindDir"],
        geometry["latitude"], params["Cd"], jnp.mean(dens_u),
        ice=ice, cd_bottom=params["Cd_bottom"], zero_net_transport=params["zero_net_transport"],
    )

    # Key order must match make_initial_state_full()'s (u,kz,ice,Hi,Hs,Hsi,
    # iceT,rho_snow,uvel,vvel,E_seiche,o2,docr,docl,pocr,pocl,sedc) -- LakeState's pytree
    # registration uses dict insertion order, and `lax.scan` requires the
    # carry's pytree structure (incl. key order) to stay identical between
    # the initial carry and every step's output.
    new_state = LakeState(
        u=u, kz=kz, ice=ice, Hi=Hi, Hs=Hs, Hsi=Hsi, iceT=iceT, rho_snow=rho_snow,
        uvel=uvel, vvel=vvel, E_seiche=E_seiche,
        o2=o2, docr=docr, docl=docl, pocr=pocr, pocl=pocl, sedc=sedc,
    )
    diagnostics = dict(
        kd_light=kd_light, atm_flux=atm_flux, kz_process=kz_process, ri_process=ri_process,
        Q_net=Q_net, npp=npp, **diag,
        # O2 budget per layer and step [g O2]; they add up exactly to the O2
        # change of the step (o2_new - o2_old). o2_bio = NPP production minus
        # respiration (o2_npp is its gross production part).
        o2_atm=o2_atm, o2_sod=o2_sod, o2_mix=o2_mix, o2_diff=o2_diff, o2_sedc=o2_sedc, o2_conv=o2_conv,
        o2_bio=o2_bio, o2_npp=o2_npp,
        # sediment organic carbon pool this step, per layer [g C]
        sed_min=sed_diag["sed_min"], sed_burial=sed_diag["sed_burial"],
        # wind-mixing (mixing_step) diagnostics: energy input and use [J], layers
        # fully merged, fraction of the last layer entrained, mixed-layer depth [m]
        mix_KE0=mix_diag["KE0"], mix_KE_used=mix_diag["KE_used"], mix_n_full=mix_diag["n_full"],
        mix_kp_partial=mix_diag["kp_partial"], mix_mld=mix_diag["mld"],
        mix_ke_scale=mix_diag["ke_scale"], mix_KE_diss=mix_diag["KE_diss"],
        # POC deposited on the lakebed within each layer this step [g]
        # (sides + flat bed under the deepest layer; see poc_settling_step)
        dep_pocr=dep_pocr, dep_pocl=dep_pocl,
        # temperature change by convective overturn this step [degC]
        conv_dT=conv_dT,
    )
    return new_state, diagnostics


def full_step_mcl(state, forcing, geometry, params, kz_override=None, mix_override=None):
    """EXPERIMENTAL (MCL mode): copy of `full_step()` with a hook that lets a
    machine-learning correction replace the eddy diffusivity. Used only by
    the MCL scripts (train_M3_mcl_jax.py's hybrid simulation, and through
    it run_M3_mcl_jax.py). Everything except step 7's kz selection is a
    verbatim copy of `full_step()`; keep the two in sync when changing
    physics (tests/test_full_step_mcl.py checks this).

    One full timestep: temperature + O2/DOCr/DOCl/POCr/POCl, matching
    `run_wq_model`'s per-iteration order (see module docstring).

    `geometry` extends the Phase-1 dict with: `hypso_weight`, `depth_mask`
    (= `depth < mean_depth`, static), `outflow_frac` (static -- see
    `default_geometry_wq()`), and `altitude`.
    `forcing` extends the Phase-1 dict with `carbon` and `TP`.

    `kz_override`, if given, replaces the process-based eddy diffusivity
    (`eddy_diffusivity_hendersonSellers`'s output, still always computed
    and reported as `kz_process` in the returned diagnostics dict) before
    diffusion/settling. It is either a length-`nx` array used directly, or
    a callable `kz_override(kz_process, u, ice, dens_u, forcing, ri) -> kz`
    called with this step's *post*-heating/ice-module temperature (`u`),
    ice flag (`ice`), density (`dens_u`), and the same depth-resolved
    Richardson number `eddy_diffusivity_hendersonSellers` computed
    `kz_process` from (also reported as `ri_process` in diagnostics) --
    i.e. exactly the intermediates `kz_process` itself was computed from,
    which a plain array can't give a caller access to (they aren't
    otherwise exposed before this point in the step). `train_M3_mcl_jax.py`'s
    `simulate_hybrid()` (reused as-is by `run_M3_mcl_jax.py` to run an
    already-trained model) uses the callable form so its NN's per-step input features
    (surface/bottom temperature, ice state) reflect this step's own state
    rather than the previous step's, and so it can fit a stability function
    directly against `ri` instead of (or as well as) correcting
    `kz_process`. With `kz_override=None` the result is identical to `full_step()`.

    A callable kz_override with attribute `wants_mix_diag = True` is also
    passed this step's wind-mixing diagnostics (`mix_diag=`, see mixing_step;
    wind mixing runs before the eddy diffusivity in the step).

    `mix_override`, if given, is a callable `mix_override(state, forcing, u, ice)
    -> dict(ke_scale=..., dissip_len=...)` (either key optional) evaluated just
    before the wind-mixing step with this step's post-heating/ice temperature;
    the values are passed to `mixing_step` (entrainment efficiency and energy
    loss during deepening; see its docstring). With `mix_override=None` the
    wind mixing is identical to `full_step()`."""
    # interface areas (nx+1): fluxes, surface area, lakebed contact areas
    area, depth, volume = geometry["area_face"], geometry["depth"], geometry["volume"]
    dx, dt = geometry["dx"], geometry["dt"]
    docr, docl, pocr, pocl, o2 = state.docr, state.docl, state.pocr, state.pocl, state.o2
    # params["wind_factor"] scales the wind speed used everywhere in this
    # step -- see default_params()'s note on why it's applied here rather
    # than baked into the forcing series.
    Uw_eff = forcing["Uw"] * params["wind_factor"]

    # 1. dynamic kd_light from the *previous* step's WQ state
    depth_mask = geometry["depth_mask"]
    n_mask = jnp.sum(depth_mask)
    sum_doc = jnp.where(depth_mask, (docr + docl) / volume, 0.0)
    sum_poc = jnp.where(depth_mask, (pocr + pocl) / volume, 0.0)
    kd_light = (
        params["light_water"]
        + params["light_doc"] * jnp.sum(sum_doc) / n_mask
        + params["light_poc"] * jnp.sum(sum_poc) / n_mask
    )

    # 2. OC river loading (`oc_load_factor` scales the measured "oc"
    # concentration in oc_load_file.csv -- see default_params() -- treating
    # the overall carbon-loading boundary condition as a calibratable unknown)
    perdepth_oc = forcing["carbon"] * params["oc_load_factor"] * geometry["hypso_weight"]
    docr = docr + perdepth_oc * params["prop_oc_docr"]
    docl = docl + perdepth_oc * params["prop_oc_docl"]
    pocr = pocr + perdepth_oc * params["prop_oc_pocr"]
    pocl = pocl + perdepth_oc * params["prop_oc_pocl"]

    # 3. heating (uses the dynamic kd_light, not a held-constant value)
    u, IceSnowAttCoeff, Q_net = heating_module(
        state.u, area, volume, depth, dt, dx, state.ice,
        forcing["Tair"], forcing["CC"], forcing["ea"], forcing["Jsw"], forcing["Jlw"],
        Uw_eff, forcing["Pa"], forcing["RH"], kd_light, state.Hi, state.Hs, state.rho_snow,
        kd_ice=params["kd_ice"], kd_snow=params["kd_snow"], rho_fw=params["rho_fw"],
        sigma=params["sigma"], eps=params["eps"], emissivity=params["emissivity"], p2=params["p2"],
        Cd=params["Cd"], sw_factor=params["sw_factor"], at_factor=params["at_factor"],
        turb_factor=params["turb_factor"], Hgeo=params["Hgeo"],
    )

    # 4. ice
    u, Hi, Hs, Hsi, ice, iceT, rho_snow = ice_module(
        # corrected air temperature and shortwave (at_factor, sw_factor), as in
        # the heating module (2026-12-16)
        u, dt, dx, area, forcing["Tair"] * params["at_factor"], forcing["CC"], forcing["ea"],
        forcing["Jsw"] * params["sw_factor"], forcing["Jlw"], Uw_eff, forcing["Pa"], forcing["RH"], forcing["PP"],
        IceSnowAttCoeff,
        state.ice, params["dt_iceon_avg"], state.iceT, state.rho_snow, state.Hi, state.Hs, state.Hsi,
        eps=params["eps"], emissivity=params["emissivity"], sigma=params["sigma"], p2=params["p2"],
        Cd=params["Cd"], rho_new_snow=params["rho_new_snow"], rho_ice=params["rho_ice"],
        rho_fw=params["rho_fw"], Ice_min=params["Ice_min"], Cw=params["Cw"], L_ice=params["L_ice"],
        meltP=params["meltP"], K_ice=params["K_ice"],
    )

    # 6. mixing (temperature + all 5 WQ tracers, as concentrations)
    o2_pre = o2
    o2c, docrc, doclc, pocrc, poclc = o2 / volume, docr / volume, docl / volume, pocr / volume, pocl / volume
    mix_kw = mix_override(state, forcing, u, ice) if mix_override is not None else {}
    u, (o2c, docrc, doclc, pocrc, poclc), mix_diag = mixing_step(
        u, depth, area, volume, dx, dt, Uw_eff, ice, g=params["g"], Cd=params["Cd"],
        W_str=params["W_str"], tracers=(o2c, docrc, doclc, pocrc, poclc), return_diag=True, **mix_kw,
    )
    o2, docr, docl = o2c * volume, docrc * volume, doclc * volume
    pocr, pocl = pocrc * volume, poclc * volume
    o2_mix = o2 - o2_pre

    # 7. eddy diffusivity
    dens_u = calc_dens(u)
    E_seiche, seiche = _seiche_inputs(state, Uw_eff, area, volume, dx, dt, ice, params)
    kz_process, ri_process = compute_eddy_diffusivity(
        params["diffusion_method"],
        # NOTE: the reference's `run_wq_model` calls this with a hardcoded
        # latitude (43.100948) instead of the lake's configured latitude,
        # in every diffusion_method branch (line 4572) -- reproduced here
        # rather than "fixed" to `geometry["latitude"]`, since the goal is
        # a numerically matching port (only applies to the "hendersonSellers"
        # branch -- see compute_eddy_diffusivity()'s docstring).
        dens_u, depth, params["g"], jnp.mean(dens_u), ice, Uw_eff, geometry["latitude"], u,
        state.kz, params["Cd"], params["km"], params["weight_kz"],
        state.uvel, state.vvel, params["k_min"], params["k_max"], params["alpha"], params["n"],
        return_ri=True, seiche=seiche,
    )
    if kz_override is None:
        kz = kz_process
    elif callable(kz_override):
        if getattr(kz_override, "wants_mix_diag", False):
            kz = kz_override(kz_process, u, ice, dens_u, forcing, ri_process, mix_diag=mix_diag)
        else:
            kz = kz_override(kz_process, u, ice, dens_u, forcing, ri_process)
    else:
        kz = kz_override

    # 8. diffusion (temperature + O2 + DOCr + DOCl, as concentrations)
    o2_pre = o2
    o2c, docrc, doclc = o2 / volume, docr / volume, docl / volume
    u, o2c, docrc, doclc = diffusion_step_wq(u, o2c, docrc, doclc, kz, area, dx, dt)
    o2, docr, docl = o2c * volume, docrc * volume, doclc * volume
    o2_diff = o2 - o2_pre

    # 9. POC settling
    pocr, pocl, dep_pocr, dep_pocl = poc_settling_step(
        pocr, pocl, kz, params["settling_rate_refractory"], params["settling_rate_labile"], dx, dt, volume,
        area_face=area,
    )

    # 10. convection: density instabilities are removed by volume-weighted
    # mixing of adjacent layers; O2, DOCr/DOCl and POCr/POCl are mixed with
    # the same merges (as concentrations; 2026-12-14)
    u_preconv = u
    o2_pre = o2
    u, (o2c, docrc, doclc, pocrc, poclc) = convection_step(
        u, volume, denThresh=params["denThresh"], max_outer=params["max_conv_passes"],
        tracers=(o2 / volume, docr / volume, docl / volume, pocr / volume, pocl / volume),
    )
    o2, docr, docl, pocr, pocl = o2c * volume, docrc * volume, doclc * volume, pocrc * volume, poclc * volume
    conv_dT = u - u_preconv
    o2_conv = o2 - o2_pre

    # 10b. O2 boundary (atmospheric exchange + background sediment oxygen
    # demand), after all transport of the step (order changed 2026-12-14;
    # it was step 5, before wind mixing)
    o2_pre = o2   # O2 budget diagnostics (g per layer per step): see the `diagnostics` dict below
    o2, atm_flux, do_consumption = oxygen_boundary_step(
        u, o2, area, volume, dt, geometry["altitude"], ice, forcing["Pa"], forcing["Tair"], Uw_eff,
        params["theta_sod"], params["f_sod"], params["d_thick"], params["kgas_factor"],
    )
    o2_atm = jnp.zeros_like(o2).at[0].set(atm_flux * dt)
    o2_sod = (o2 - o2_pre) - o2_atm

    # 10c. sediment organic carbon: deposited POC is mineralized (consuming O2
    # of the overlying layer) or buried
    o2_pre = o2
    sedc, o2, sed_diag = sediment_carbon_step(
        state.sedc, dep_pocr + dep_pocl, o2, u, volume, area, dt,
        params["k_sedc"], params["k_burial"], params["theta_sod"], params["k_half"],
    )
    o2_sedc = o2 - o2_pre

    # 11. production/consumption reactions
    albedo = jnp.where(ice, 0.3, 0.1)
    # light for NPP uses the same corrected shortwave as the heating module
    # (sw_factor; 2026-12-16)
    Jsw_eff = forcing["Jsw"] * params["sw_factor"]
    H = jnp.where(
        ice, IceSnowAttCoeff * Jsw_eff * jnp.exp(-kd_light * depth),
        (1 - albedo) * Jsw_eff * jnp.exp(-kd_light * depth),
    )
    # Depth-resolved NPP, computed once here (before prodcons_step) rather
    # than recomputed per-layer inside it -- the same "compute outside,
    # feed the result in" pattern step 7 above uses for `kz` before
    # `diffusion_step_wq()`/`poc_settling_step()`. See compute_npp()'s
    # docstring.
    npp = compute_npp(u, volume, H, forcing["TP"], params["theta_npp"], P_max=params["npp_pmax"],
                      alpha_P=params["npp_alpha"], k_TP=params["npp_k_tp"],
                      LIGHTUSEBYPHOTOS=params["LIGHTUSEBYPHOTOS"])
    o2_pre = o2
    o2, docr, docl, pocr, pocl, diag = prodcons_step(
        u, o2, docr, docl, pocr, pocl, volume, npp, dt,
        params["theta_r"], params["k_half"],
        (params["resp_docr"], params["resp_docl"], params["resp_pocr"], params["resp_pocl"]),
        params["beta_oc"],
    )
    o2_bio = o2 - o2_pre
    # gross O2 production of NPP (32 g O2 per mol C)
    o2_npp = npp * 32.0 * dt

    # 12. hydrologic outflow (DOC/POC only, not O2)
    outflow_frac = geometry["outflow_frac"]
    docr = docr * (1 - outflow_frac)
    docl = docl * (1 - outflow_frac)
    pocr = pocr * (1 - outflow_frac)
    pocl = pocl * (1 - outflow_frac)

    # Momentum (uvel/vvel): wind-stress + Coriolis, reusing this step's own
    # `kz` (process-based or kz_override'd) as the momentum eddy viscosity --
    # see the module note above `momentum_step()`.
    uvel, vvel = momentum_step(
        state.uvel, state.vvel, kz, area, dx, dt, Uw_eff, forcing["WindDir"],
        geometry["latitude"], params["Cd"], jnp.mean(dens_u),
        ice=ice, cd_bottom=params["Cd_bottom"], zero_net_transport=params["zero_net_transport"],
    )

    # Key order must match make_initial_state_full()'s (u,kz,ice,Hi,Hs,Hsi,
    # iceT,rho_snow,uvel,vvel,E_seiche,o2,docr,docl,pocr,pocl,sedc) -- LakeState's pytree
    # registration uses dict insertion order, and `lax.scan` requires the
    # carry's pytree structure (incl. key order) to stay identical between
    # the initial carry and every step's output.
    new_state = LakeState(
        u=u, kz=kz, ice=ice, Hi=Hi, Hs=Hs, Hsi=Hsi, iceT=iceT, rho_snow=rho_snow,
        uvel=uvel, vvel=vvel, E_seiche=E_seiche,
        o2=o2, docr=docr, docl=docl, pocr=pocr, pocl=pocl, sedc=sedc,
    )
    diagnostics = dict(
        kd_light=kd_light, atm_flux=atm_flux, kz_process=kz_process, ri_process=ri_process,
        Q_net=Q_net, npp=npp, **diag,
        # O2 budget per layer and step [g O2]; they add up exactly to the O2
        # change of the step (o2_new - o2_old). o2_bio = NPP production minus
        # respiration (o2_npp is its gross production part).
        o2_atm=o2_atm, o2_sod=o2_sod, o2_mix=o2_mix, o2_diff=o2_diff, o2_sedc=o2_sedc, o2_conv=o2_conv,
        o2_bio=o2_bio, o2_npp=o2_npp,
        # sediment organic carbon pool this step, per layer [g C]
        sed_min=sed_diag["sed_min"], sed_burial=sed_diag["sed_burial"],
        # wind-mixing (mixing_step) diagnostics: energy input and use [J], layers
        # fully merged, fraction of the last layer entrained, mixed-layer depth [m]
        mix_KE0=mix_diag["KE0"], mix_KE_used=mix_diag["KE_used"], mix_n_full=mix_diag["n_full"],
        mix_kp_partial=mix_diag["kp_partial"], mix_mld=mix_diag["mld"],
        mix_ke_scale=mix_diag["ke_scale"], mix_KE_diss=mix_diag["KE_diss"],
        # POC deposited on the lakebed within each layer this step [g]
        # (sides + flat bed under the deepest layer; see poc_settling_step)
        dep_pocr=dep_pocr, dep_pocl=dep_pocl,
        # temperature change by convective overturn this step [degC]
        conv_dT=conv_dT,
    )
    return new_state, diagnostics


def hypsography_layers(hypsofile, dx, nx, outflow_depth=None):
    """Layer geometry for the JAX model from a hypsographic curve (columns
    Depth_meter, Area_meterSquared), replacing the numpy reference's
    `get_hypsography` (numpy reference model):

      area_face [nx+1]  areas at the layer interfaces z = 0, dx, ..., nx*dx,
                        linearly interpolated (no artificial bottom value)
      volume    [nx]    V_i = (A_{i-1/2} + A_{i+1/2}) dx / 2 (trapezoid)
      area      [nx]    layer mean area V_i / dx
      depth     [nx]    layer centres (i + 1/2) dx
      hypso_weight      outflow weights by volume (layers down to
                        outflow_depth + 0.25 m), as in get_hypsography

    Returns (area, depth, volume, hypso_weight, area_face). Raises if the
    grid reaches below the deepest hypsography point. (2026-12-16: get_hypsography used V_i = A_top dx, layer-centre areas for
    the fluxes and replaced the deepest interface area by A[-2] - 1.)"""
    import numpy as _np
    import pandas as _pd
    hyps = _pd.read_csv(hypsofile)
    zh = hyps.Depth_meter.values.astype(float)
    Ah = hyps.Area_meterSquared.values.astype(float)
    z_face = _np.arange(nx + 1) * dx
    if z_face[-1] > zh.max() + 1e-9:
        raise ValueError(f"grid depth nx*dx = {z_face[-1]} m is below the deepest hypsography point "
                         f"({zh.max()} m) in {hypsofile}")
    area_face = _np.interp(z_face, zh, Ah)
    volume = 0.5 * (area_face[:-1] + area_face[1:]) * dx
    area = volume / dx
    depth = 0.5 * (z_face[:-1] + z_face[1:])
    if outflow_depth is not None:
        mask = depth <= (outflow_depth + 0.25)
        hypso_weight = _np.where(mask, volume, 0.0) / _np.sum(volume[mask])
    else:
        hypso_weight = volume / _np.sum(volume)
    return area, depth, volume, hypso_weight, area_face


def default_geometry_wq(area, depth, volume, dx, dt, latitude, altitude, hypso_weight, mean_depth,
                         hydro_res_time_hr, area_face=None):
    """Build the `geometry` dict `full_step` expects: the Phase-1 fields
    plus the WQ-only static arrays (all time-invariant, so computed once
    here rather than every scan step). `area_face` (nx+1 interface areas,
    from `hypsography_layers`) is required, and `volume` must be the
    trapezoid layer volume built from it."""
    if area_face is None:
        raise ValueError("default_geometry_wq needs area_face (use hypsography_layers)")
    area_face = jnp.asarray(area_face)
    if not jnp.allclose(jnp.asarray(volume), 0.5 * (area_face[:-1] + area_face[1:]) * dx, rtol=1e-12):
        raise ValueError("volume is not the trapezoid volume of area_face (use hypsography_layers)")
    depth = jnp.asarray(depth)
    volume = jnp.asarray(volume)
    depth_mask = depth < mean_depth
    total_outflow = (1.0 / hydro_res_time_hr) * jnp.sum(volume)
    volume_out = total_outflow * jnp.asarray(hypso_weight)
    outflow_frac = volume_out / volume
    return dict(
        area=jnp.asarray(area), area_face=area_face, depth=depth, volume=volume, dx=dx, dt=dt,
        latitude=latitude,
        altitude=altitude, hypso_weight=jnp.asarray(hypso_weight), depth_mask=depth_mask,
        outflow_frac=outflow_frac,
    )


def run_full_model(u0, o2_0, docr_0, docl_0, pocr_0, pocl_0, forcing_series, geometry, params, ice_state=None):
    """Run the full temperature + water-quality model with `lax.scan`.

    `forcing_series` extends the Phase-1 dict with `carbon` and `TP`
    (both interpolated onto the model's time grid the same way as the
    meteorology, see `run_M3_jax.py`).

    Returns (final_state, per_step) where `per_step` is a dict with keys
    u, o2, docr, docl, pocr, pocl, uvel, vvel (each shape (n_steps, nx)).
    """
    nx = u0.shape[0]
    ice_state = ice_state or {}
    state0 = make_initial_state_full(u0, o2_0, docr_0, docl_0, pocr_0, pocl_0, nx, **ice_state)

    def body(state, forcing_t):
        new_state, _ = full_step(state, forcing_t, geometry, params)
        outputs = dict(
            u=new_state.u, o2=new_state.o2, docr=new_state.docr, docl=new_state.docl,
            pocr=new_state.pocr, pocl=new_state.pocl,
            uvel=new_state.uvel, vvel=new_state.vvel,
        )
        return new_state, outputs

    final_state, per_step = lax.scan(body, state0, forcing_series)
    return final_state, per_step


def default_params(model_params: dict, ice_and_snow: dict = None,
                    diffusion_method: str = "hendersonSellers", sbl_from_mld: float = 1.0) -> dict:
    """Build the `params` dict `temperature_step`/`run_temperature_model`
    expect, from a Lake-M3 `model_params` row (as returned by
    `get_model_params()` in the numpy code) plus the ice/snow config row
    (as returned by `get_ice_and_snow()`, for `dt_iceon_avg`/`Ice_min`).

    `diffusion_method`: which eddy-diffusivity closure `temperature_step`/
    `full_step` use (see `compute_eddy_diffusivity()`) -- "hendersonSellers"
    (default) or "richardson". Read from `run_config.csv`'s own
    `diffusion_method` column by every caller of this function (the same
    column the numpy reference's `run_wq_model` already reads), not from
    `model_params`/`ice_and_snow` -- passed in by the caller explicitly
    rather than looked up from either of those two dicts.

    `sbl_from_mld`: surface-layer weight of the "richardson_seiche" closure
    from the entrainment mixed-layer depth (1, default) or from the sbl_drho
    density threshold (0); see `closure_surface_weight()`. Read from
    `run_config.csv`'s `sbl_from_mld` row by every caller (default 1 when
    the row is missing), like `diffusion_method`."""
    import math

    if ice_and_snow is None:
        ice_and_snow = {}
    w_str_raw = model_params["W_str"]
    try:
        w_str_is_nan = w_str_raw is None or (isinstance(w_str_raw, float) and math.isnan(w_str_raw))
    except TypeError:
        w_str_is_nan = True

    return dict(
        kd_light=float(model_params["kd_light"]),
        kd_ice=0.7,
        kd_snow=0.9,
        rho_fw=1000.0,
        sigma=float(model_params["sigma"]),
        eps=float(model_params["eps"]),
        emissivity=float(model_params["emissivity"]),
        p2=float(model_params["p2"]),
        Cd=float(model_params["Cd"]),
        sw_factor=float(model_params["sw_factor"]),
        at_factor=float(model_params["at_factor"]),
        turb_factor=float(model_params["turb_factor"]),
        # The only wind multiplier: applied to forcing["Uw"] (unscaled meteo
        # wind, see run_M3_jax.build_forcing_series) inside full_step /
        # temperature_step, like sw_factor/at_factor/turb_factor, so it stays a
        # plain differentiable/calibratable `params` entry. lake_config.csv no
        # longer has a WindSpeed multiplier (removed 2026-10-29; it used to be
        # applied twice in the JAX forcing).
        wind_factor=float(model_params["wind_factor"]),
        Hgeo=float(model_params["Hgeo"]),
        dt_iceon_avg=float(ice_and_snow.get("dt_iceon_avg", 0.8)),
        rho_new_snow=250.0,
        rho_ice=910.0,
        Ice_min=float(ice_and_snow.get("Ice_min", 0.1)),
        Cw=4.18e6,
        L_ice=333500.0,
        meltP=float(model_params["meltP"]),
        K_ice=2.1,
        g=float(model_params["g"]),
        km=float(model_params["km"]),
        weight_kz=float(model_params["weight_kz"]),
        # eddy_diffusivity()'s own Ri=N2/S2 stability-function parameters --
        # independent of the Henderson-Sellers closure above, not read by it.
        # `.get(..., default)` rather than a bare subscript so pre-existing
        # model_params.csv files without these rows still load (see this
        # project's established pattern for e.g. `oc_load_factor` above).
        k_min=float(model_params.get("k_min", 1.4e-7)),
        k_max=float(model_params.get("k_max", 1e-2)),
        alpha=float(model_params.get("alpha", 10.0)),
        n=float(model_params.get("n", 1.5)),
        # Drag coefficient for friction on the basin sides/bottom in the
        # momentum equations (see _boundary_friction_step); 0.002 is
        # Goudsmit et al. (2002)'s effective bottom drag coefficient.
        Cd_bottom=float(model_params.get("Cd_bottom", 0.002)),
        # Closed-basin zero-net-transport constraint on the momentum
        # equations (see _remove_net_transport): 1 = on (default), 0 = off.
        zero_net_transport=float(model_params.get("zero_net_transport", 1.0)),
        # "richardson_seiche" closure (see eddy_diffusivity_richardson_seiche):
        # fraction of wind energy going into basin-scale seiches (Goudsmit et
        # al. 2002 calibrated 1.7e-3 to 6.3e-3), Osborn mixing efficiency, and
        # the density step / transition width defining the surface layer.
        seiche_alpha=float(model_params.get("seiche_alpha", 2e-3)),
        mixing_efficiency=float(model_params.get("mixing_efficiency", 0.2)),
        sbl_drho=float(model_params.get("sbl_drho", 0.05)),
        sbl_width=float(model_params.get("sbl_width", 0.01)),
        # Surface-layer weight from the entrainment mixed-layer depth instead
        # of the density threshold (1 = on, 0 = off; from run_config.csv, see
        # closure_surface_weight) and its transition width in grid cells
        # (model_params.csv; 0.5 = half a cell).
        sbl_from_mld=float(sbl_from_mld),
        sbl_width_cells=float(model_params.get("sbl_width_cells", 0.5)),
        diffusion_method=str(diffusion_method),
        W_str=(None if w_str_is_nan else float(w_str_raw)),
        denThresh=float(model_params["denThresh"]),
        max_conv_passes=None,  # defaults to nx inside convection_step
        # --- Phase 2 (water quality) only, below ---
        light_water=float(model_params["light_water"]),
        light_doc=float(model_params["light_doc"]),
        light_poc=float(model_params["light_poc"]),
        theta_r=float(model_params["theta_r"]),
        # sediment oxygen demand temperature dependence; defaults to theta_r
        # (the value both processes shared before), so older files are unchanged
        theta_sod=float(model_params.get("theta_sod", model_params["theta_r"])),
        theta_npp=float(model_params["theta_npp"]),
        k_half=float(model_params["k_half"]),
        # NPP light curve and P limitation (compute_npp) and the gas-transfer
        # multiplier (oxygen_boundary_step). Optional rows; the defaults are
        # the reference's hardcoded values, so older model_params.csv files
        # give unchanged results.
        # volumetric since 2026-12-16 (compute_npp)
        npp_pmax=float(model_params.get("npp_pmax", 3.0e-6)),
        npp_alpha=float(model_params.get("npp_alpha", 0.06)),
        npp_k_tp=float(model_params.get("npp_k_tp", 60.0)),
        kgas_factor=float(model_params.get("kgas_factor", 1.0)),
        # resp_*/settling_rate_* are day^-1 / m day^-1 in model_params.csv; run_wq_model (the
        # numpy reference model) always divides by 86400 before use, so we do the same here.
        resp_docr=float(model_params["resp_docr"]) / 86400,
        resp_docl=float(model_params["resp_docl"]) / 86400,
        resp_pocr=float(model_params["resp_pocr"]) / 86400,
        resp_pocl=float(model_params["resp_pocl"]) / 86400,
        # sediment organic carbon pool (sediment_carbon_step): mineralization
        # rate at 20 degC and burial rate, both day^-1 in model_params.csv
        k_sedc=float(model_params.get("k_sedc", 0.01)) / 86400,
        k_burial=float(model_params.get("k_burial", 0.001)) / 86400,
        prop_oc_docr=float(model_params["prop_oc_docr"]),
        prop_oc_docl=float(model_params["prop_oc_docl"]),
        prop_oc_pocr=float(model_params["prop_oc_pocr"]),
        prop_oc_pocl=float(model_params["prop_oc_pocl"]),
        # Multiplier on the OC loading forcing (`forcing["carbon"]`, built from
        # oc_load_file.csv's "oc" concentration column times "discharge" --
        # see `provide_carbon()`). Scaling `oc` itself before that product is
        # computed would give exactly the same result (multiplication is
        # linear/commutative here), so applying it to the forcing in
        # `full_step` instead is equivalent without needing to touch
        # `provide_carbon`/`oc_load_file.csv` parsing at all. Not a column
        # the original numpy `run_wq_model` reads -- JAX/calibration-only,
        # default 1.0 (no change from the measured concentration), added so
        # the overall scale of the carbon loading -- often one of the more
        # uncertain boundary conditions -- can be treated as an unknown and
        # calibrated like any other parameter.
        oc_load_factor=float(model_params.get("oc_load_factor", 1.0)),
        settling_rate_labile=float(model_params["settling_rate_labile"]) / 86400,
        settling_rate_refractory=float(model_params["settling_rate_refractory"]) / 86400,
        f_sod=float(model_params["f_sod"]),
        d_thick=float(model_params["d_thick"]),
        # beta_oc: fraction of NPP carbon going to labile POC (the rest to labile
        # DOC), `beta` in _prodcons_pd_matrices; model_params row beta_oc
        # (default 0.8 = run_wq_model's own default; replaces the unused row B).
        beta_oc=float(model_params.get("beta_oc", 0.8)),
        LIGHTUSEBYPHOTOS=float(model_params.get("LIGHTUSEBYPHOTOS", 0.3)),
    )
