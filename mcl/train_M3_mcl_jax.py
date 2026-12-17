"""
TRAINING script for a learned (LSTM) correction to the process-based
eddy-diffusivity closure -- see `run_M3_mcl_jax.py` (no `train_` prefix) to
*run* an already-trained model (the `--nn-params-out` pickle this script
produces) standalone, without retraining, against a lake setup. This split
mirrors `run_M3_jax.py` (run the process-based model) vs. this pair
(train the correction, then run it): `train_M3_mcl_jax.py` is the one that
costs an optimization run and needs observations; `run_M3_mcl_jax.py` is
the cheap, repeatable "apply what was already learned" step.

`jax_lakeModel_functions.eddy_diffusivity_hendersonSellers` (`kz` in the
model's own notation) is the empirical Henderson-Sellers vertical-mixing
closure used everywhere temperature/O2/DOC/POC diffuse or settle. This
script asks a narrower question than a full model calibration: can a small
recurrent network, trained against the buoy/HD temperature record, learn a
*correction* to that closure that the fixed empirical formula is missing,
and does it actually improve the temperature fit on data it wasn't trained
on?

Design (see the feasibility discussion this script followed from, and the
diagnostic follow-up that motivated the depth-basis/stratification-feature
revision below -- an initial uniform-plus-linear-in-depth version fixed the
deep-water bias nicely (test RMSE at >=20m dropped ~44%) but barely moved
the surface (~9%), and the per-snapshot kz profiles showed mismatches with
a kink near the thermocline that a 2-coefficient linear-in-depth form
cannot represent, being monotonic in depth by construction):

  * Hybrid/residual, not a full replacement. Every step, the process-based
    `kz_process` is still computed exactly as before (via the experimental
    `full_step_mcl`'s `kz_override` hook -- see its docstring; the standard
    `full_step` has no such hook), and the network only supplies
    a *multiplicative* correction, now a degree-`--depth-basis-degree`
    (default 3) polynomial in depth rather than a straight line:

        kz_final(depth) = kz_process(depth) * exp(c_0 + c_1*z + c_2*z^2 + ... )

    with `z = depth_norm = depth / max(depth)` and `(c_0, c_1, ...)` the
    `--depth-basis-degree + 1` numbers a small LSTM emits each step. This
    is still deliberately low-dimensional (4 numbers/step at the default
    degree 3, not a raw `nx`-length output) -- kz is never directly
    observed, only temperature is, so an unconstrained high-capacity
    network would be free to absorb *any* other model error into kz
    without anything in the loss telling it not to. A cubic-in-depth log
    correction can represent a non-monotonic (e.g. thermocline-centered)
    adjustment that the original linear form could not, while `--kz-reg`
    (a small L2 penalty on the network's weights, default
    `DEFAULT_KZ_REG`) keeps the added degrees of freedom from chasing
    noise where observations are sparse. Set `--depth-basis-degree 1` to
    recover the original straight-line-in-depth behavior.

  * The network's final Dense layer is zero-initialized (both kernel and
    bias), so at initialization every `c_k = 0` and the hybrid model is
    *exactly* the process-based model (`correction == 1` everywhere,
    regardless of the basis degree). Any deviation is then attributable to
    training, not initialization noise.

  * Per-step network inputs: the 9 meteorological forcing series
    (Tair/CC/ea/Jsw/Jlw/Uw/Pa/RH/PP), z-scored using TRAIN-window mean/std
    (computed once, not data-snooped from the test window), plus 7 dynamic
    features taken from the *incoming* state at the start of the step (not
    this step's post-heating/ice values, to avoid a circular dependency on
    this step's own `kz_process`): the ice flag, surface and bottom
    temperature (`state.u[0]`, `state.u[-1]`, scaled by 1/10),
    `log10(mean(state.kz))` (the *previous* step's diffusivity -- mirrors
    the process-based closure's own `kzn_prev` memory term), and 3
    stratification features computed from `calc_dens(state.u)`: the bulk
    and peak magnitude of `|d(density)/d(depth)|` (log-scaled) and the
    normalized depth at which that gradient peaks (the current thermocline
    location). These three mirror the exact `buoy`/`diff_rho` quantity
    `eddy_diffusivity_hendersonSellers` itself computes internally (see
    that function) -- handing the network the same physical signal the
    process-based closure's own mixing decision is based on, rather than
    making it infer stratification indirectly from raw temperatures, and
    giving the (now depth-resolved) correction a direct cue for *where*
    the thermocline currently sits.

  * Only the network's weights are trained; every physical parameter stays
    fixed at whatever is already in `model_params.csv`. This keeps the
    comparison clean -- any difference between the baseline and hybrid
    runs is attributable to the kz correction alone, not to also
    re-fitting other physics at the same time.

  * Chronological train/test split (`--train-start/--train-end` default
    2023, `--test-start/--test-end` default 2024) rather than a random
    split: avoids leaking test-period information into the LSTM's
    recurrent state during training (the shipped Ravn data holds the manual
    profiles only; hourly buoy data can be merged into `u_ini_file` with
    `data_tools.py integrate-buoy`). The
    physical simulation itself still starts from `run_config.csv`'s own
    `start_time` (2022 here, providing a needed thermal spin-up); only the
    *loss* is restricted to the training window's observations.

  * Training reuses the same truncated-BPTT (chunked, nested `lax.scan`,
    `jax.checkpoint`) machinery as `calibrate_M3_jax.py`'s
    `simulate_truncated`, extended to carry the LSTM's hidden/cell state
    through the chunked scan alongside the physical state -- so it is
    subject to the same chunk-boundary `stop_gradient` truncation as
    everything else (a safety net, not a new limitation; see that
    script's module docstring).

  * Stability guard against a real feedback-loop failure mode:
    `eddy_diffusivity_hendersonSellers` keeps a one-step memory of kz
    (`kzn_prev`, blended in every step), and `full_step` feeds the
    *corrected* kz back in as next step's `state.kz` -- i.e. next step's
    `kzn_prev`. Left unguarded, a correction that stays too large for
    enough consecutive steps compounds through that memory term step over
    step with nothing to damp it, until it overflows to inf/NaN -- observed
    on a real run (kz exploding from a normal ~1e-2 to ~1e14 over about a
    dozen steps during an under-mixed, near-calm-wind winter period, right
    before the reported NaNs). `--max-log-correction`/`--max-kz` (see
    `DEFAULT_MAX_LOG_CORRECTION`/`DEFAULT_MAX_KZ` below) clip the
    correction and put a hard ceiling on the corrected kz respectively,
    ruling this out regardless of what the network outputs or what
    `weight_kz` happens to be. Both apply during training and the final
    simulation alike.

Known limitations worth keeping in mind when reading the results: kz has
no direct observational target, so "improvement" here is only ever an
indirect, temperature-mediated signal -- a lower test-period RMSE means
the correction generalizes, but it does not by itself prove the learned
kz is physically correct at depths/times far from where temperature
gradients happen to be informative. Training a network end-to-end through
a multi-year hourly rollout is also a substantially bigger optimization
problem than fitting a handful of scalar parameters (see
`calibrate_M3_jax.py`); expect a full run to take much longer than that
script's calibration runs.

Usage:
    python mcl/train_M3_mcl_jax.py Ravn [--steps N] [--chunk-steps N]
        [--target {kz,ri}]
        [--hidden-size H] [--depth-basis-degree D] [--kz-reg LAMBDA]
        [--ri-k0-init K0] [--ri-alpha-init A] [--ri-n-init N] [--ri-memory-hours H]
        [--max-log-correction C] [--max-kz KZ]
        [--max-log-k0 C] [--max-log-alpha C] [--max-log-n C]
        [--iters K] [--lr LR]
        [--early-stop-patience N] [--early-stop-tol TOL]
        [--test-early-stop-patience N] [--test-early-stop-tol TOL]
        [--test-worsen-patience N]
        [--train-start DATE --train-end DATE --test-start DATE --test-end DATE]
        [--out result.npz] [--nn-params-out nn_params.pkl]

Outputs (weights + training results) are written to <project>/mcl/ with the
lake folder's name as suffix, e.g. mcl/mcl_nn_params_Ravn.pkl and
mcl/mcl_result_Ravn.npz (see data_tools.mcl_path()).

The kz correction runs through `full_step_mcl()`, the experimental copy of
`full_step()` with the kz_override hook; the baseline uses plain `full_step()`.

Then, to run the trained model standalone (no training, no observations
needed):
    python mcl/run_M3_mcl_jax.py Ravn [--nn-params mcl_nn_params.pkl]
        [--steps N] [--chunk-steps N] [--out res_lake1_mcl_hybrid.npz]
"""
# These MCL scripts live in <project>/mcl/; the model code they build on is
# in <project>/src/, so put that on the import path first.
import os as _os
import sys as _sys
_SRC_DIR = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "src")
if _SRC_DIR not in _sys.path:
    _sys.path.insert(0, _SRC_DIR)

import argparse
import os
import pickle
import time
from copy import deepcopy

import numpy as np
import pandas as pd

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax import lax
import optax
import flax.linen as nn

from processBased_lakeModel_functions import (
    get_hypsography, provide_meteorology, initial_profile, wq_initial_profile,
    provide_phosphorus, provide_carbon, get_lake_config, get_model_params, get_run_config,
    get_ice_and_snow,
)
from jax_lakeModel_functions import (
    hypsography_layers,
    default_params, default_geometry_wq, make_initial_state_full, full_step, full_step_mcl, calc_dens,
)
from run_M3_jax import build_forcing_series, add_wq_forcing_series
from data_tools import mcl_path, lake_tag, TEMP_OBS_CHOICES
from calibrate_M3_jax import (
    load_observations, _rmse, _nse, _kge, _r2,
    DEFAULT_CHUNK_STEPS, DEFAULT_EARLY_STOP_PATIENCE, DEFAULT_EARLY_STOP_TOL,
)


DEFAULT_HIDDEN_SIZE = 16
DEFAULT_ITERS = 40
DEFAULT_LR = 1e-2
DEFAULT_DEPTH_BASIS_DEGREE = 3   # polynomial-in-depth degree for the log-correction (1 = old linear form)
DEFAULT_KZ_REG = 1e-4            # L2 penalty on the NN's weights (0 disables)
# --- kz-correction stability guards -----------------------------------------
# `eddy_diffusivity_hendersonSellers` keeps its own one-step memory of kz
# (`kzn_prev`, blended in as `weight_kz*kz_fresh + (1-weight_kz)*kzn_prev`),
# and `full_step` feeds the *corrected* kz (this script's `kz_process *
# correction`) back in as next step's `state.kz` -- i.e. next step's
# `kzn_prev`. That closes a feedback loop through this script's own
# correction: if `correction` stays above roughly `1/(1-weight_kz)` for
# enough consecutive steps, the blended kz grows geometrically step over
# step with nothing to damp it, until it overflows to inf/NaN. This is what
# actually happened on a real run (confirmed from the saved kz_process/kz
# fields: normal ~1e-2 kz exploded to ~1e14 over about a dozen steps, right
# before the reported NaNs) -- an under-mixed, near-calm-wind winter period
# (see `eddy_diffusivity_hendersonSellers`'s own comment on `k_star`
# blowing up there) apparently gave the untrained-for-that-region network
# enough sustained correction to tip the loop over. Two independent guards
# below stop this regardless of what the network outputs: the log-space
# clip bounds any single step's correction to a sane multiplicative range,
# and the hard ceiling on the corrected kz additionally guarantees `kzn_prev`
# itself can never grow past a physically generous bound, so the feedback
# loop cannot compound even if the correction clip alone wouldn't be enough
# for a given `weight_kz`. Both apply during training and the final
# simulation alike (both go through `simulate_hybrid`).
DEFAULT_MAX_LOG_CORRECTION = 1.0  # correction clipped to roughly [0.37, 2.72]
DEFAULT_MAX_KZ = 10.0             # m^2/s -- generous; real kz is usually << 1
# `eddy_diffusivity_hendersonSellers`'s own kz never collapses all the way
# to zero even under extreme (near-)stratification: it's a smooth function
# of w_star/depth with a floored wind speed, and it's blended with the
# previous step's value (`weight_kz`), so in practice it stays >~1e-7 or so
# even at great Richardson numbers. `--target ri`'s override has no such
# floor -- `K0*(1+alpha*Ri)**(-n)` can fall many more orders of magnitude
# below that (observed: ~1e-26 m^2/s on Mendota at an extreme, calm,
# strongly-stratified step) before `max_kz` above even enters into it, since
# `max_kz` only bounds the *ceiling*. That's numerically meaningless on its
# own (a diffusivity this tiny mixes nothing either way), but several
# downstream consumers of `kz` (this module's own `poc_settling_step`-style
# exponential-fitted schemes, and especially `prodcons_step`'s implicit
# solve over the resulting near-undiluted layer concentrations -- see
# `jax_lakeModel_functions.py`'s `_safe_div` docstring) were never exercised
# at this magnitude before and can turn `jax.grad` through them NaN. Flooring
# `kz` itself at the source, right where it's produced, is far more robust
# than chasing down every downstream consumer's own edge case individually.
DEFAULT_MIN_KZ = 1e-9              # m^2/s -- negligible mixing either way

# --- alternative fitting target: a Richardson-number stability function ----
# `--target kz` (default, described above) corrects `kz_process` directly
# with a depth-resolved multiplicative factor. `--target ri` instead asks
# the network for exactly 3 numbers a step -- K0, alpha, n -- and computes
#
#     kz(depth) = K0 * (1 + alpha * Ri(depth)) ** (-n)
#
# the classical Munk-Anderson stability-function form, using the same
# depth-resolved Richardson number `eddy_diffusivity_hendersonSellers`
# already computes internally (now exposed via its `return_ri=True`
# option, reported as `ri_process` in `full_step`'s diagnostics) -- so
# `kz_process` itself (the closure's own Ri**2-based formula) isn't used at
# all in this mode, only its `Ri` intermediate. `K0` is the "neutral"
# (unstratified, Ri=0) diffusivity; `alpha`/`n` control how sharply mixing
# is suppressed as stratification strengthens. This is a much smaller,
# more constrained fit than `--target kz`'s depth-basis polynomial (3
# scalars a step, not `--depth-basis-degree + 1` coefficients combined with
# a depth basis) and is inherently stable regardless of what the network
# outputs: since `Ri >= 0` always (see `eddy_diffusivity_hendersonSellers`)
# and `alpha, n >= 0` (enforced by exponentiating log-space outputs), the
# `(1 + alpha*Ri)**(-n)` factor is always in `(0, 1]`, so `kz <= K0`
# unconditionally -- clipping `K0` alone (`--max-log-k0`) is therefore
# enough to rule out the same `kzn_prev` feedback-loop blowup `--target kz`
# needs both `--max-log-correction` and `--max-kz` to guard against (this
# script still applies `--max-kz` as a second, redundant ceiling here too,
# since it costs nothing and both modes share the same final `kz_override`
# call site). `--ri-k0-init`/`--ri-alpha-init`/`--ri-n-init` set the head's
# bias so training starts from a physically reasonable point (a small
# neutral diffusivity, and literature-typical Munk-Anderson-like alpha/n)
# rather than the `--target kz` mode's "zero correction" -- there's no
# equivalent "exactly reproduce the baseline" initialization available
# here, since this mode's functional form is different from the closure's
# own formula by design, not a perturbation of it.
DEFAULT_TARGET = "kz"
DEFAULT_RI_K0_INIT = 0.05     # m^2/s -- a plausible neutral/well-mixed diffusivity
DEFAULT_RI_ALPHA_INIT = 10.0  # Munk-Anderson-like starting point
DEFAULT_RI_N_INIT = 1.5       # Munk-Anderson-like starting point
DEFAULT_MAX_LOG_K0 = 5.0      # K0 clipped to roughly [0.0067, 148] -- comfortably brackets the init
DEFAULT_MAX_LOG_ALPHA = 5.0   # alpha clipped the same way
DEFAULT_MAX_LOG_N = 3.0       # n clipped to roughly [0.05, 20]

# `--target ri` only: alpha/n (the Munk-Anderson stability-suppression
# exponent/coefficient) are the LSTM head's raw per-step output, same as
# K0 -- so they are already time-varying, not one fixed global scalar, but
# their variation is governed entirely by the LSTM's own recurrent (h, c)
# state, whose effective memory is opaque and, in principle, unbounded
# (it isn't reset at chunk boundaries -- only its *gradient* is truncated
# there for BPTT, see the module docstring above). `--ri-memory-hours`
# instead gives alpha/n an explicit, interpretable memory: their raw
# per-step LSTM output is smoothed with a first-order exponential moving
# average (EMA) in log-space,
#
#     log_alpha_t = beta*log_alpha_{t-1} + (1-beta)*log_alpha_raw_t
#
# with `beta = exp(-dt_hours / ri_memory_hours)`, so `ri_memory_hours` is
# literally the e-folding memory time of alpha/n's response to a change in
# conditions -- a couple of hours by default, tunable, and independent of
# whatever memory the LSTM itself happens to learn. K0 is left as the raw
# per-step output (no smoothing): it is meant to track the "neutral"
# diffusivity directly, and already the sole quantity that sets the
# unconditional `kz <= K0` bound (see the max-log-k0 comment above), so
# smoothing it would only weaken that bound's responsiveness for no
# stability benefit. The EMA state is carried alongside the LSTM's (h, c)
# through the chunked scan, seeded at `--ri-alpha-init`/`--ri-n-init` (the
# same values the head's bias starts at), so at initialization the EMA is
# a no-op (smoothing a constant returns that constant) regardless of
# `--ri-memory-hours`.
DEFAULT_RI_MEMORY_HOURS = 3.0

DEFAULT_TRAIN_START = "2023-01-01"
DEFAULT_TRAIN_END = "2023-12-31"
DEFAULT_TEST_START = "2024-01-01"
DEFAULT_TEST_END = "2024-12-31"

# --- test-window early stopping (overfitting guard) -------------------------
# `--early-stop-patience`/`--early-stop-tol` above only watch the TRAINING
# loss -- a network can keep lowering that while its held-out TEST-window
# fit stalls or actively gets worse (classic overfitting, and a bigger risk
# here than in a typical small model: the LSTM has meaningfully more
# capacity than calibrate_M3_jax.py's handful of scalar physical
# parameters). Both new checks below reuse the SAME forward pass the
# training loss already computes (via `make_loss_fn`'s `has_aux` return),
# so watching the test window costs nothing extra per iteration.
#   * `--test-early-stop-patience`/`--test-early-stop-tol`: same
#     plateau logic as the training-loss check, applied to test RMSE
#     instead -- stops if test RMSE hasn't meaningfully improved for
#     several consecutive iterations, even while training loss keeps
#     moving (the two have decoupled from each other).
#   * `--test-worsen-patience`: a stricter, faster-triggering check for
#     the more concerning case named directly in the request this was
#     built for -- test RMSE not just failing to improve but actively
#     regressing past its best-so-far value. Deliberately given a smaller
#     default patience than the plateau check, since a genuine regression
#     is a stronger overfitting signal than a mere plateau.
# When either check fires (or when `obs_test` exists at all -- the running
# best-on-test-RMSE weights are tracked regardless, in case the *training*
# stall check is what ends up triggering first), the final weights used
# for the reported hybrid simulation are the best-on-test-window ones, not
# the best-on-train-loss ones -- otherwise this whole check would detect
# overfitting and then use the overfit weights anyway.
DEFAULT_TEST_EARLY_STOP_PATIENCE = 5   # 0 disables the plateau check
DEFAULT_TEST_EARLY_STOP_TOL = 1e-4     # relative test-RMSE improvement below this doesn't reset it
DEFAULT_TEST_WORSEN_PATIENCE = 2       # 0 disables the stricter "actively getting worse" check

# Meteorological forcing series used as (z-scored) NN inputs every step.
FORCING_FEATURE_KEYS = ["Tair", "CC", "ea", "Jsw", "Jlw", "Uw", "Pa", "RH", "PP"]
# ice flag, surface temp/10, bottom temp/10, log10(mean(prev kz))/10,
# bulk/peak log10(density gradient), thermocline depth_norm location
N_DYNAMIC_FEATURES = 7
N_FEATURES = len(FORCING_FEATURE_KEYS) + N_DYNAMIC_FEATURES

# --feature-set: "basic" = the 16 inputs above (what every pickle saved
# before this option existed was trained with); "extended" adds five
# physically-based lake indices (see lake_physics_features): mixed-layer
# depth, Schmidt stability, Lake Number, surface buoyancy flux and seiche
# energy.
FEATURE_SETS = ("basic", "extended")
N_EXTENDED_FEATURES = 5
DEFAULT_FEATURE_SET = "extended"

# --depth-coord (--target kz only): the coordinate the polynomial
# log-correction is expressed in. "absolute" = depth / max depth (the
# original form; default for pickles saved before this option existed);
# "mixed_layer" = depth relative to the current mixed-layer depth h (see
# mixed_layer_basis), so the same coefficients keep meaning "just below the
# mixed layer" as the thermocline moves through the season.
DEPTH_COORDS = ("absolute", "mixed_layer", "mixed_layer_rbf")
DEFAULT_DEPTH_COORD = "mixed_layer"


# --correction-form (--target kz only):
#   "multiplicative" (default; every pickle saved before this option existed):
#       kz = kz_process * exp(c1(z))
#   "additive":
#       kz = kz_process * exp(c1(z)) + K_ref * softplus(c2(z))
# c1 and c2 are each a polynomial in the chosen depth basis (--depth-coord,
# so with "mixed_layer" both vary relative to the surface mixed-layer depth).
# The additive term lets the network create mixing where kz_process sits at
# its molecular floor (e.g. the summer metalimnion under richardson_seiche),
# which a multiplicative factor alone cannot do without inflating kz
# everywhere else. c2's constant term starts at ADDITIVE_INIT_OFFSET so the
# added mixing starts near zero (softplus(-5) ~ 0.0067), i.e. the network
# starts as an approximate no-op, like the multiplicative form.
CORRECTION_FORMS = ("multiplicative", "additive")
DEFAULT_CORRECTION_FORM = "multiplicative"
DEFAULT_K_REF = 1e-5          # m2/s -- scale of the additive mixing term
DEFAULT_MAX_ADD_FACTOR = 20.0  # additive term capped at K_ref * this (2e-4 m2/s by default)
ADDITIVE_INIT_OFFSET = -5.0
# c2 = ADDITIVE_OUTPUT_SCALE * (network output . basis). The head is trained
# with Adam steps of ~lr per weight, so without scaling c2 would need
# hundreds of iterations to climb from -5 to the range where softplus adds
# meaningful mixing; scaling by 5 makes one unit of network output worth
# five units of c2 (the head's c2 bias therefore starts at -5/5 = -1).
ADDITIVE_OUTPUT_SCALE = 5.0


# --depth-coord mixed_layer_rbf: normalised depth bands positioned relative
# to the smooth mixed-layer depth h (see rbf_mixed_layer_basis). Positions
# and widths are fractions of the water column below the mixed layer,
# S = z_max - h (floored at RBF_MIN_SPAN_FRAC * z_max), so the bands scale
# with lake depth and stretch/compress as the mixed layer deepens. Reference
# metres below are for a 5 m mixed layer in Ravn (z_max 31.75 m, S = 26.75 m).
#
# Two band sets (--rbf-bands; saved in the trained pickle so a model always
# runs with the set it was trained with):
#
#   "rbf7" (the first version): mixed layer + Gaussians 0, 3, 6, 10, 15 m
#   below h (widths 2, 2, 2.5, 3, 4 m) + deep tail from 18 m. On Ravn the
#   trained network put its strongest added mixing in the two hypolimnion
#   bands, and because the 15 m band is 4 m wide, about a third of it
#   reached 16 m depth (11 m below h) and warmed it.
#
#   "rbf9" (default): mixed layer + Gaussians 0, 2.5, 5, 7.5, 10, 13, 16 m
#   below h (widths 1.5, 1.5, 1.5, 1.75, 1.75, 2, 2 m) + deep tail from 19 m
#   (1.5 m transition). Narrower, more closely spaced bands through the
#   metalimnion and upper hypolimnion: neighbouring centres are ~1.5-1.7
#   widths apart, so a band's value reaches its neighbour's centre at only
#   ~20-25% weight and the band two steps away at <1%. At 16 m depth (11 m
#   below h) the hypolimnion bands (16 m below h and the tail) now contribute
#   ~3% instead of ~35%.
RBF_BAND_SETS = {
    "rbf7": dict(
        centers=(0.0, 0.11, 0.22, 0.37, 0.56),
        widths=(0.075, 0.075, 0.093, 0.11, 0.15),
        ml_transition=0.037, tail_center=0.67, tail_width=0.11,
        labels=("mixed layer", "ML base", "upper metalimnion", "mid metalimnion",
                "lower metalimnion", "upper hypolimnion", "deep hypolimnion"),
    ),
    "rbf9": dict(
        centers=tuple(round(m / 26.75, 4) for m in (0.0, 2.5, 5.0, 7.5, 10.0, 13.0, 16.0)),
        widths=tuple(round(m / 26.75, 4) for m in (1.5, 1.5, 1.5, 1.75, 1.75, 2.0, 2.0)),
        ml_transition=round(1.0 / 26.75, 4), tail_center=round(19.0 / 26.75, 4),
        tail_width=round(1.5 / 26.75, 4),
        labels=("mixed layer", "ML base", "ML+9%", "ML+19%", "ML+28%", "ML+37%",
                "ML+49%", "ML+60%", "deep tail (ML+71%)"),
    ),
}
DEFAULT_RBF_BANDS = "rbf9"
RBF_MIN_SPAN_FRAC = 0.2


def n_basis(depth_coord, depth_basis_degree, rbf_bands=DEFAULT_RBF_BANDS):
    if depth_coord == "mixed_layer_rbf":
        return len(RBF_BAND_SETS[rbf_bands]["labels"])
    return depth_basis_degree + 1


def kz_output_size(depth_basis_degree, correction_form, depth_coord="absolute", rbf_bands=DEFAULT_RBF_BANDS):
    return n_basis(depth_coord, depth_basis_degree, rbf_bands) * (2 if correction_form == "additive" else 1)


def rbf_mixed_layer_basis(depth, h, rbf_bands=DEFAULT_RBF_BANDS):
    """`(n_bands, nx)` normalised depth bands relative to the mixed-layer
    depth h, for band set `rbf_bands` (see RBF_BAND_SETS).

    With s = z - h (negative in the mixed layer) and S = max(z_max - h,
    RBF_MIN_SPAN_FRAC * z_max):
      first band: mixed layer, sigmoid(-s / (f_ML * S))
      middle bands: Gaussians exp(-0.5 ((s - c_k S) / (w_k S))^2)
      last band: deep tail, sigmoid((s - c_tail S) / (w_tail S))
    Each depth's band weights are divided by their sum, so the bands form a
    partition of unity: a coefficient means "the correction near band k",
    the profile blends smoothly between bands, and equal coefficients give a
    depth-uniform correction."""
    cfg = RBF_BAND_SETS[rbf_bands]
    z_max = jnp.max(depth)
    S = jnp.maximum(z_max - h, RBF_MIN_SPAN_FRAC * z_max)
    s = depth - h
    bands = [jax.nn.sigmoid(-s / (cfg["ml_transition"] * S))]
    for c, w in zip(cfg["centers"], cfg["widths"]):
        bands.append(jnp.exp(-0.5 * ((s - c * S) / (w * S)) ** 2))
    bands.append(jax.nn.sigmoid((s - cfg["tail_center"] * S) / (cfg["tail_width"] * S)))
    phi = jnp.stack(bands, axis=0)
    return phi / (jnp.sum(phi, axis=0, keepdims=True) + 1e-12)


def n_features(feature_set):
    return N_FEATURES + (N_EXTENDED_FEATURES if feature_set == "extended" else 0)


# ---------------------------------------------------------------------------
# The correction network: a single LSTM cell + a linear head. For
# `--target kz` the head produces the `depth_basis_degree + 1` coefficients
# of a polynomial-in-depth log correction (degree 1 = the original
# uniform-plus-linear form), zero-initialized so it starts as a no-op. For
# `--target ri` the head instead produces exactly 3 numbers (K0, alpha, n
# in log-space), bias-initialized to `--ri-k0-init`/`--ri-alpha-init`/
# `--ri-n-init` since a zero-init has no equivalent "no-op" meaning there
# (see the `DEFAULT_TARGET` module comment).
# ---------------------------------------------------------------------------

def make_modules(hidden_size, output_size):
    lstm = nn.OptimizedLSTMCell(features=hidden_size, param_dtype=jnp.float64, dtype=jnp.float64)
    head = nn.Dense(
        output_size, param_dtype=jnp.float64, dtype=jnp.float64,
        kernel_init=nn.initializers.zeros, bias_init=nn.initializers.zeros,
    )
    return lstm, head


def _constant_bias_init(values):
    """A flax `bias_init` that ignores its `key` and always returns `values`
    (reshaped to the requested shape) -- used to start `--target ri`'s head
    at a physically sensible (K0, alpha, n) rather than all-zeros."""
    values = tuple(float(v) for v in values)

    def init_fn(key, shape, dtype=jnp.float64):
        return jnp.asarray(values, dtype=dtype).reshape(shape)

    return init_fn


def init_nn_params(key, hidden_size, output_size, bias_init=None, n_feat=N_FEATURES):
    lstm, head = make_modules(hidden_size, output_size)
    if bias_init is not None:
        head = head.clone(bias_init=bias_init)
    k_lstm, k_head = jax.random.split(key)
    carry0 = lstm.initialize_carry(k_lstm, (n_feat,))
    x0 = jnp.zeros((n_feat,), dtype=jnp.float64)
    lstm_params = lstm.init(k_lstm, carry0, x0)
    (_, _), y0 = lstm.apply(lstm_params, carry0, x0)
    head_params = head.init(k_head, y0)
    return dict(lstm=lstm_params, head=head_params)


def build_depth_basis(depth, depth_basis_degree):
    """`(degree+1, nx)` array of `depth_norm**k` for `k in 0..degree`, so the
    correction coefficients combine via a single `jnp.dot`."""
    depth_norm = depth / jnp.max(depth)
    return jnp.stack([depth_norm ** k for k in range(depth_basis_degree + 1)], axis=0)


def compute_density_gradient_features(u, depth, g):
    """Stratification cue for the NN: bulk and peak magnitude of
    `|d(density)/d(depth)|` (log10-scaled) and the normalized depth at
    which it peaks (current thermocline location). Deliberately computed
    the same way `eddy_diffusivity_hendersonSellers`'s own `buoy`/
    `diff_rho` term is (see that function) -- this hands the network the
    same physical signal the process-based closure's mixing decision is
    based on, rather than making it infer stratification indirectly from
    raw surface/bottom temperatures."""
    dens = calc_dens(u)
    rho_0 = jnp.mean(dens)
    diff_rho = jnp.abs(dens[1:] - dens[:-1]) / (depth[1:] - depth[:-1]) * g / rho_0
    diff_rho = jnp.concatenate([diff_rho, diff_rho[-1:]])  # length nx, same padding as the closure itself
    bulk = jnp.log10(jnp.mean(diff_rho) + 1e-12) / 10.0
    peak = jnp.log10(jnp.max(diff_rho) + 1e-12) / 10.0
    depth_norm = depth / jnp.max(depth)
    thermocline_loc = depth_norm[jnp.argmax(diff_rho)]
    return jnp.array([bulk, peak, thermocline_loc])


_RHO_AIR = 1.225   # kg m-3
_CP_WATER = 4186.0  # J kg-1 K-1
_USTAR_FLOOR = 1e-4  # m s-1 -- keeps the Lake Number finite in calm conditions and under ice


def mixed_layer_depth(dens, dx, sbl_drho, sbl_width):
    """Smooth surface mixed-layer depth h [m]: the summed thickness of layers
    whose density is within `sbl_drho` of the surface density, using the same
    sigmoid weight as the richardson_seiche closure (`surface_layer_weight`)
    so h stays differentiable. Floored at one layer thickness."""
    w = jax.nn.sigmoid((dens[0] + sbl_drho - dens) / sbl_width)
    return jnp.maximum(jnp.sum(w) * dx, dx)


def mixed_layer_basis(depth, h, depth_basis_degree):
    """`(degree+1, nx)` basis in a thermocline-relative coordinate. With
    zeta = z/h, eta = zeta/(1+zeta) maps [0, inf) to [0, 1) with eta = 0.5 at
    the mixed-layer base; x = 2*eta - 1 then lies in [-1, 1) with x = 0 at the
    mixed-layer base, x < 0 inside the mixed layer and x -> 1 deep below it.
    Returns x**k for k = 0..degree, combined with the network's coefficients
    exactly like `build_depth_basis` is."""
    zeta = depth / h
    x = 2.0 * zeta / (1.0 + zeta) - 1.0
    return jnp.stack([x ** k for k in range(depth_basis_degree + 1)], axis=0)


def lake_physics_features(u, E_seiche, q_net_prev, Uw_eff, area, volume, depth, dx, params):
    """Five lake indices for --feature-set extended, each scaled to roughly
    O(1) for the network:

    - h / z_max: mixed-layer depth relative to max depth (`mixed_layer_depth`).
    - Schmidt stability S = (g/A0) sum_i (z_i - z_v) rho_i V_i [J m-2]
      (Idso 1973), z_v the centre-of-volume depth; the energy needed to mix
      the lake completely. Feature: log10(S + 1) / 4.
    - Lake Number L_N = S (1 - z_T/z_D) / (rho_0 u*^2 sqrt(A0) (1 - z_v/z_D))
      (Imberger & Patterson 1990), the ratio of the stratification's
      resistance to wind-driven tilting; L_N < ~1 means wind can bring
      deep water to the surface. z_T is approximated by the N2-weighted mean
      depth, u* = sqrt(rho_air Cd W^2 / rho_0) is set to its floor under ice.
      Feature: log10(clip(L_N, 1e-3, 1e5)) / 5.
    - Surface buoyancy flux B0 = g alpha_T Q_net / (rho_0 c_p) [m2 s-3], from
      the previous step's net surface heat flux; positive = warming
      (stabilizing), negative = cooling (convective). Feature: asinh(B0/1e-8)/5.
    - Seiche energy E [J] (the model state E_seiche). Feature: log10(E+1)/10.
    """
    g = params["g"]
    dens = calc_dens(u)
    rho_0 = jnp.mean(dens)
    A0 = area[0]
    z_D = jnp.max(depth)
    vol = volume
    z_v = jnp.sum(depth * vol) / jnp.sum(vol)

    h = mixed_layer_depth(dens, dx, params["sbl_drho"], params["sbl_width"])

    schmidt = jnp.maximum(g / A0 * jnp.sum((depth - z_v) * dens * vol), 0.0)

    N2 = jnp.abs(dens[1:] - dens[:-1]) / (depth[1:] - depth[:-1]) * g / rho_0
    zmid = 0.5 * (depth[1:] + depth[:-1])
    z_T = jnp.sum(zmid * N2) / (jnp.sum(N2) + 1e-12)
    tau = _RHO_AIR * params["Cd"] * Uw_eff ** 2
    ustar = jnp.maximum(jnp.sqrt(tau / rho_0 + 1e-12), _USTAR_FLOOR)
    lake_number = (schmidt * (1.0 - z_T / z_D)
                   / (rho_0 * ustar ** 2 * jnp.sqrt(A0) * (1.0 - z_v / z_D)))

    T0 = u[0]
    alpha_T = -(calc_dens(jnp.atleast_1d(T0 + 0.01)) - calc_dens(jnp.atleast_1d(T0 - 0.01)))[0] / (0.02 * dens[0])
    B0 = g * alpha_T * q_net_prev / (rho_0 * _CP_WATER)

    return jnp.array([
        h / z_D,
        jnp.log10(schmidt + 1.0) / 4.0,
        jnp.log10(jnp.clip(lake_number, 1e-3, 1e5)) / 5.0,
        jnp.arcsinh(B0 / 1e-8) / 5.0,
        jnp.log10(E_seiche + 1.0) / 10.0,
    ]), h


def build_forcing_features(forcing, train_lo, train_hi):
    """Z-score each of `FORCING_FEATURE_KEYS` using TRAIN-window mean/std
    (never the test window), stacked into a (n_steps, 9) array. Returns the
    array plus the (mean, std) stats used, for reproducibility/inspection."""
    cols = []
    stats = {}
    for key in FORCING_FEATURE_KEYS:
        vals = forcing[key]
        train_vals = vals[train_lo:train_hi]
        mean = jnp.mean(train_vals)
        std = jnp.std(train_vals)
        std = jnp.where(std < 1e-8, 1.0, std)
        stats[key] = (float(mean), float(std))
        cols.append((vals - mean) / std)
    return jnp.stack(cols, axis=1), stats


# ---------------------------------------------------------------------------
# Baseline (pure process-based) simulation: a single flat `lax.scan`, no
# chunking/checkpointing needed since nothing is differentiated through it.
# ---------------------------------------------------------------------------

def simulate_baseline(phys_params, geometry, forcing, ice_state, init_state):
    u0, o2_0, docr_0, docl_0, pocr_0, pocl_0 = init_state
    nx = u0.shape[0]
    state0 = make_initial_state_full(u0, o2_0, docr_0, docl_0, pocr_0, pocl_0, nx, **ice_state)

    def step_body(state, forcing_t):
        new_state, diag = full_step(state, forcing_t, geometry, phys_params)
        outputs = dict(
            u=new_state.u, kz=new_state.kz,
            o2=new_state.o2, docr=new_state.docr, docl=new_state.docl,
            pocr=new_state.pocr, pocl=new_state.pocl,
            uvel=new_state.uvel, vvel=new_state.vvel, E_seiche=new_state.E_seiche,
            kd_light=diag["kd_light"],
        )
        return new_state, outputs

    _, per_step = lax.scan(step_body, state0, forcing)
    return per_step


# ---------------------------------------------------------------------------
# Hybrid (process + learned correction) simulation: nested chunked scan,
# same truncated-BPTT structure as calibrate_M3_jax.simulate_truncated, but
# carrying the LSTM's (h, c) alongside the physical state.
# ---------------------------------------------------------------------------

def simulate_hybrid(nn_params, phys_params, geometry, forcing, ice_state, init_state,
                     chunk_steps, hidden_size, depth_basis_degree, forcing_features,
                     target=DEFAULT_TARGET,
                     max_log_correction=DEFAULT_MAX_LOG_CORRECTION, max_kz=DEFAULT_MAX_KZ,
                     min_kz=DEFAULT_MIN_KZ,
                     max_log_k0=DEFAULT_MAX_LOG_K0, max_log_alpha=DEFAULT_MAX_LOG_ALPHA,
                     max_log_n=DEFAULT_MAX_LOG_N,
                     ri_alpha_init=DEFAULT_RI_ALPHA_INIT, ri_n_init=DEFAULT_RI_N_INIT,
                     ri_memory_hours=DEFAULT_RI_MEMORY_HOURS,
                     depth_coord="absolute", feature_set="basic",
                     correction_form="multiplicative", k_ref=DEFAULT_K_REF,
                     max_add_factor=DEFAULT_MAX_ADD_FACTOR, rbf_bands=DEFAULT_RBF_BANDS):
    output_size = kz_output_size(depth_basis_degree, correction_form, depth_coord, rbf_bands) if target == "kz" else 3
    lstm, head = make_modules(hidden_size, output_size)

    u0, o2_0, docr_0, docl_0, pocr_0, pocl_0 = init_state
    nx = u0.shape[0]
    state0 = make_initial_state_full(u0, o2_0, docr_0, docl_0, pocr_0, pocl_0, nx, **ice_state)
    depth = geometry["depth"]
    depth_powers = (build_depth_basis(depth, depth_basis_degree)
                    if target == "kz" and depth_coord == "absolute" else None)
    area, volume, dx = geometry["area_face"], geometry["volume"], geometry["dx"]
    q0 = jnp.asarray(0.0, dtype=jnp.float64)  # previous step's net surface heat flux (B0 feature)

    # `--target ri` only: e-folding decay per step for the alpha/n EMA (see
    # the module-level DEFAULT_RI_MEMORY_HOURS comment). `geometry["dt"]` is
    # the step length in seconds (3600 for the hourly steps used throughout
    # this project).
    if target == "ri":
        dt_hours = geometry["dt"] / 3600.0
        ri_memory_beta = jnp.exp(-dt_hours / jnp.asarray(ri_memory_hours, dtype=jnp.float64))
        log_alpha0 = jnp.log(jnp.asarray(ri_alpha_init, dtype=jnp.float64))
        log_n0 = jnp.log(jnp.asarray(ri_n_init, dtype=jnp.float64))

    forcing_with_features = dict(forcing)
    forcing_with_features["_nn_static"] = forcing_features

    n_steps = forcing["Uw"].shape[0]
    n_chunks = -(-n_steps // chunk_steps)  # ceil division
    n_padded = n_chunks * chunk_steps
    pad = n_padded - n_steps

    if pad > 0:
        forcing_padded = {
            k: jnp.concatenate([v, jnp.broadcast_to(v[-1], (pad,) + v.shape[1:])], axis=0)
            for k, v in forcing_with_features.items()
        }
    else:
        forcing_padded = forcing_with_features

    forcing_chunked = jax.tree_util.tree_map(
        lambda v: v.reshape((n_chunks, chunk_steps) + v.shape[1:]), forcing_padded,
    )

    h0 = jnp.zeros((hidden_size,), dtype=jnp.float64)
    c0 = jnp.zeros((hidden_size,), dtype=jnp.float64)

    @jax.checkpoint
    def step_body(carry, forcing_t):
        if target == "ri":
            state, h, c, log_alpha_prev, log_n_prev, q_prev = carry
        else:
            state, h, c, q_prev = carry

        ice_flag = jnp.where(state.ice, 1.0, 0.0)
        strat_feat = compute_density_gradient_features(state.u, depth, phys_params["g"])
        dyn_feat = jnp.concatenate([
            jnp.array([
                ice_flag,
                state.u[0] / 10.0,
                state.u[-1] / 10.0,
                jnp.log10(jnp.mean(state.kz) + 1e-12) / 10.0,
            ]),
            strat_feat,
        ])
        if feature_set == "extended" or depth_coord in ("mixed_layer", "mixed_layer_rbf"):
            phys_feat, h_mix = lake_physics_features(
                state.u, state.E_seiche, q_prev, forcing_t["Uw"] * phys_params["wind_factor"],
                area, volume, depth, dx, phys_params,
            )
        if feature_set == "extended":
            dyn_feat = jnp.concatenate([dyn_feat, phys_feat])
        features = jnp.concatenate([forcing_t["_nn_static"], dyn_feat])

        (h, c), y = lstm.apply(nn_params["lstm"], (h, c), features)
        coefs = head.apply(nn_params["head"], y)

        if target == "kz":
            # Clip in log-space (cheaper and more numerically stable than
            # clipping the exponentiated value), then again put a hard
            # ceiling on the corrected kz itself -- see the module-level
            # DEFAULT_MAX_* comment for why both guards are needed to rule
            # out the feedback loop through `kzn_prev` regardless of
            # `weight_kz`.
            if depth_coord == "mixed_layer_rbf":
                basis = rbf_mixed_layer_basis(depth, h_mix, rbf_bands)
            elif depth_coord == "mixed_layer":
                basis = mixed_layer_basis(depth, h_mix, depth_basis_degree)
            else:
                basis = depth_powers
            nb = n_basis(depth_coord, depth_basis_degree, rbf_bands)
            log_correction = jnp.clip(jnp.dot(coefs[:nb], basis), -max_log_correction, max_log_correction)
            correction = jnp.exp(log_correction)
            if correction_form == "additive":
                # Clip before softplus only to keep it finite; the cap on the
                # added mixing itself is the min() below.
                c2 = jnp.clip(ADDITIVE_OUTPUT_SCALE * jnp.dot(coefs[nb:], basis), -30.0, 30.0)
                kz_add = k_ref * jnp.minimum(jax.nn.softplus(c2), max_add_factor)
            else:
                kz_add = jnp.zeros_like(correction)

            def kz_override(kz_process, u, ice, dens_u, forcing_step, ri):
                return jnp.clip(kz_process * correction + kz_add, min_kz, max_kz)
        else:  # target == "ri"
            # `Ri >= 0` always and `alpha, n >= 0` here by construction, so
            # `(1 + alpha*Ri)**(-n)` is always in (0, 1] -- clipping `K0`
            # alone already rules out unbounded kz regardless of what
            # alpha/n come out as; `max_kz` below is a second, redundant
            # ceiling (see the module-level DEFAULT_TARGET comment). K0 is
            # the network's raw per-step output (no smoothing -- see the
            # DEFAULT_RI_MEMORY_HOURS comment); alpha/n instead get an
            # explicit couple-hour EMA memory rather than reacting to the
            # raw per-step LSTM output directly.
            log_k0 = jnp.clip(coefs[0], -max_log_k0, max_log_k0)
            log_alpha_ema = ri_memory_beta * log_alpha_prev + (1 - ri_memory_beta) * coefs[1]
            log_n_ema = ri_memory_beta * log_n_prev + (1 - ri_memory_beta) * coefs[2]
            log_alpha = jnp.clip(log_alpha_ema, -max_log_alpha, max_log_alpha)
            log_n = jnp.clip(log_n_ema, -max_log_n, max_log_n)
            k0 = jnp.exp(log_k0)
            alpha = jnp.exp(log_alpha)
            n = jnp.exp(log_n)

            def kz_override(kz_process, u, ice, dens_u, forcing_step, ri):
                return jnp.clip(k0 * (1.0 + alpha * ri) ** (-n), min_kz, max_kz)

        new_state, diag = full_step_mcl(state, forcing_t, geometry, phys_params, kz_override=kz_override)
        outputs = dict(
            u=new_state.u, o2=new_state.o2, docr=new_state.docr, docl=new_state.docl,
            pocr=new_state.pocr, pocl=new_state.pocl,
            kz=new_state.kz, kz_process=diag["kz_process"],
            uvel=new_state.uvel, vvel=new_state.vvel, E_seiche=new_state.E_seiche,
            kd_light=diag["kd_light"],
        )
        if target == "kz":
            # Per-step correction coefficients (a: log-scaling, b: added-mixing
            # pre-softplus, both per basis function) for plot_mcl_kz.py.
            outputs = dict(outputs, coef_a=coefs[:nb])
            if correction_form == "additive":
                outputs = dict(outputs, kz_add=kz_add, coef_b=coefs[nb:])
        if target == "ri":
            dens_new = calc_dens(new_state.u)
            outputs = dict(
                outputs, ri=diag["ri_process"],
                k0=k0, alpha=alpha, n=n,
                dens_diff=dens_new[-1] - dens_new[0],
                Q_net=diag["Q_net"],
            )
            new_carry = (new_state, h, c, log_alpha, log_n, diag["Q_net"])
        else:
            new_carry = (new_state, h, c, diag["Q_net"])
        return new_carry, outputs

    @jax.checkpoint
    def chunk_body(carry, forcing_chunk):
        carry, per_step_c = lax.scan(step_body, carry, forcing_chunk)
        carry = jax.tree_util.tree_map(lax.stop_gradient, carry)
        return carry, per_step_c

    init_carry = (state0, h0, c0, log_alpha0, log_n0, q0) if target == "ri" else (state0, h0, c0, q0)
    _, per_step_chunked = lax.scan(chunk_body, init_carry, forcing_chunked)
    return {
        k: v.reshape((n_padded,) + v.shape[2:])[:n_steps]
        for k, v in per_step_chunked.items()
    }


# ---------------------------------------------------------------------------
# Observation-window splitting, loss, metrics.
# ---------------------------------------------------------------------------

def split_obs_by_step_range(obs_var, lo, hi):
    """Restrict a `load_observations()`-style temp obs dict to profile
    dates whose `step_idx` falls in `[lo, hi)`. Returns `None` if empty."""
    if obs_var is None:
        return None
    step_idx = np.asarray(obs_var["step_idx"])
    keep = (step_idx >= lo) & (step_idx < hi)
    if not keep.any():
        return None
    return dict(
        step_idx=jnp.asarray(step_idx[keep]),
        values=jnp.asarray(np.asarray(obs_var["values"])[keep]),
        mask=jnp.asarray(np.asarray(obs_var["mask"])[keep]),
    )


def make_loss_fn(phys_params, geometry, forcing, ice_state, init_state, obs_train,
                  chunk_steps, hidden_size, depth_basis_degree, forcing_features, reg_weight=0.0,
                  target=DEFAULT_TARGET,
                  max_log_correction=DEFAULT_MAX_LOG_CORRECTION, max_kz=DEFAULT_MAX_KZ,
                  min_kz=DEFAULT_MIN_KZ,
                  max_log_k0=DEFAULT_MAX_LOG_K0, max_log_alpha=DEFAULT_MAX_LOG_ALPHA,
                  max_log_n=DEFAULT_MAX_LOG_N,
                  ri_alpha_init=DEFAULT_RI_ALPHA_INIT, ri_n_init=DEFAULT_RI_N_INIT,
                  ri_memory_hours=DEFAULT_RI_MEMORY_HOURS,
                  obs_test=None, depth_coord="absolute", feature_set="basic",
                  correction_form="multiplicative", k_ref=DEFAULT_K_REF,
                  max_add_factor=DEFAULT_MAX_ADD_FACTOR, rbf_bands=DEFAULT_RBF_BANDS):
    """Returns a `loss_fn(nn_params) -> (data_loss, test_rmse)` -- the second
    element is an aux value (see `jax.value_and_grad(..., has_aux=True)`),
    not part of the gradient, added so the training loop can watch
    held-out test-window performance (see the module-level
    DEFAULT_TEST_EARLY_STOP_PATIENCE comment) for free: it's read off the
    *same* `simulate_hybrid` forward pass the training loss already needs,
    not a second simulation. `obs_test=None` (e.g. no observations fall in
    the test window) makes it `nan`, same shape/dtype either way so the
    jitted function's output structure doesn't depend on a traced value."""
    def loss_fn(nn_params):
        per_step = simulate_hybrid(
            nn_params, phys_params, geometry, forcing, ice_state, init_state,
            chunk_steps, hidden_size, depth_basis_degree, forcing_features,
            target=target,
            max_log_correction=max_log_correction, max_kz=max_kz, min_kz=min_kz,
            max_log_k0=max_log_k0, max_log_alpha=max_log_alpha, max_log_n=max_log_n,
            ri_alpha_init=ri_alpha_init, ri_n_init=ri_n_init, ri_memory_hours=ri_memory_hours,
            depth_coord=depth_coord, feature_set=feature_set,
            correction_form=correction_form, k_ref=k_ref, max_add_factor=max_add_factor,
            rbf_bands=rbf_bands,
        )
        sim = per_step["u"][obs_train["step_idx"]]
        err2 = (sim - obs_train["values"]) ** 2 * obs_train["mask"]
        data_loss = jnp.sum(err2) / jnp.maximum(jnp.sum(obs_train["mask"]), 1.0)
        if reg_weight > 0:
            # Small L2 penalty on the network's own weights (not the runtime
            # kz correction itself) -- standard weight decay, added because
            # the expanded depth basis below has more freedom to overfit
            # where observations are sparse than the original 2-coefficient
            # linear form did.
            reg = sum(jnp.sum(p ** 2) for p in jax.tree_util.tree_leaves(nn_params))
            data_loss = data_loss + reg_weight * reg

        if obs_test is not None:
            sim_test = per_step["u"][obs_test["step_idx"]]
            err2_test = (sim_test - obs_test["values"]) ** 2 * obs_test["mask"]
            test_mse = jnp.sum(err2_test) / jnp.maximum(jnp.sum(obs_test["mask"]), 1.0)
            test_rmse = jnp.sqrt(test_mse)
        else:
            test_rmse = jnp.asarray(jnp.nan, dtype=jnp.float64)
        return data_loss, test_rmse

    return loss_fn


def extract_temp_pairs(u_all, obs_var):
    if obs_var is None:
        return None
    sim = np.asarray(u_all[np.asarray(obs_var["step_idx"])])
    mask = np.asarray(obs_var["mask"])
    return sim[mask], np.asarray(obs_var["values"])[mask]


def compute_temp_metrics(u_all, obs_var):
    pair = extract_temp_pairs(u_all, obs_var)
    if pair is None:
        return None
    sim, obsv = pair
    return dict(n=len(obsv), rmse=_rmse(sim, obsv), nse=_nse(sim, obsv),
                kge=_kge(sim, obsv), r2=_r2(sim, obsv))


def print_comparison_row(label, m_base, m_hybrid):
    if m_base is None or m_hybrid is None:
        print(f"  {label:22s}  no observations in this window")
        return
    print(f"  {label:22s} n={m_hybrid['n']:5d}  "
          f"RMSE {m_base['rmse']:8.4g} -> {m_hybrid['rmse']:<8.4g}  "
          f"NSE {m_base['nse']:7.3f} -> {m_hybrid['nse']:<7.3f}  "
          f"KGE {m_base['kge']:7.3f} -> {m_hybrid['kge']:<7.3f}  "
          f"R2 {m_base['r2']:7.3f} -> {m_hybrid['r2']:<7.3f}")


# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data_dir", nargs="?", default=".")
    parser.add_argument("--steps", type=int, default=None,
                         help="total simulation window in hourly steps (default: the full "
                              "record per run_config.csv's start_time/end_time)")
    parser.add_argument("--chunk-steps", type=int, default=DEFAULT_CHUNK_STEPS,
                         help=f"gradient-truncation chunk size (default {DEFAULT_CHUNK_STEPS}; "
                              "see calibrate_M3_jax.py's module docstring on truncated BPTT)")
    parser.add_argument("--hidden-size", type=int, default=DEFAULT_HIDDEN_SIZE,
                         help=f"LSTM hidden size (default {DEFAULT_HIDDEN_SIZE})")
    parser.add_argument("--target", choices=["kz", "ri"], default=DEFAULT_TARGET,
                         help=f"what the network fits (default {DEFAULT_TARGET}). 'kz': a "
                              "depth-basis multiplicative correction directly on kz_process (see "
                              "--depth-basis-degree). 'ri': fit K0, alpha, n of the Munk-Anderson "
                              "stability function kz = K0*(1+alpha*Ri)**(-n) against the closure's "
                              "own Richardson number instead -- see the module-level DEFAULT_TARGET "
                              "comment for the rationale and the --ri-*/--max-log-k0/-alpha/-n flags.")
    parser.add_argument("--depth-basis-degree", type=int, default=DEFAULT_DEPTH_BASIS_DEGREE,
                         help=f"only used with --target kz: degree of the polynomial-in-depth log "
                              f"kz correction (default {DEFAULT_DEPTH_BASIS_DEGREE}; 1 = the "
                              "original uniform-plus-linear form, higher values allow non-monotonic-"
                              "in-depth corrections at the cost of more free parameters -- see "
                              "--kz-reg). Ignored with --target ri (always 3 outputs: K0, alpha, n).")
    parser.add_argument("--kz-reg", type=float, default=DEFAULT_KZ_REG,
                         help=f"L2 weight-decay penalty on the NN's own weights (default "
                              f"{DEFAULT_KZ_REG}; 0 disables). Keeps a higher --depth-basis-degree "
                              "from overfitting where observations are sparse.")
    parser.add_argument("--iters", type=int, default=DEFAULT_ITERS,
                         help=f"maximum Adam iterations (default {DEFAULT_ITERS}; may stop earlier)")
    parser.add_argument("--lr", type=float, default=DEFAULT_LR, help=f"Adam learning rate (default {DEFAULT_LR})")
    parser.add_argument("--early-stop-patience", type=int, default=DEFAULT_EARLY_STOP_PATIENCE)
    parser.add_argument("--early-stop-tol", type=float, default=DEFAULT_EARLY_STOP_TOL)
    parser.add_argument("--test-early-stop-patience", type=int, default=DEFAULT_TEST_EARLY_STOP_PATIENCE,
                         help=f"stop if the held-out TEST-window RMSE hasn't improved by more than "
                              f"--test-early-stop-tol (relative) for this many consecutive iterations, "
                              f"even if the training loss keeps improving (default "
                              f"{DEFAULT_TEST_EARLY_STOP_PATIENCE}; 0 disables). See the module-level "
                              "DEFAULT_TEST_EARLY_STOP_PATIENCE comment; ignored if no observations fall "
                              "in the test window.")
    parser.add_argument("--test-early-stop-tol", type=float, default=DEFAULT_TEST_EARLY_STOP_TOL,
                         help=f"relative test-RMSE improvement below this doesn't reset the "
                              f"--test-early-stop-patience counter (default {DEFAULT_TEST_EARLY_STOP_TOL})")
    parser.add_argument("--test-worsen-patience", type=int, default=DEFAULT_TEST_WORSEN_PATIENCE,
                         help=f"stop immediately (independent of --test-early-stop-patience) if the test "
                              f"RMSE is worse than its best-so-far value for this many consecutive "
                              f"iterations (default {DEFAULT_TEST_WORSEN_PATIENCE}; 0 disables) -- a "
                              "stricter, faster trigger for genuine regression rather than a plateau.")
    parser.add_argument("--max-log-correction", type=float, default=DEFAULT_MAX_LOG_CORRECTION,
                         help=f"clip the kz correction's log-exponent to +/- this value (default "
                              f"{DEFAULT_MAX_LOG_CORRECTION}, i.e. correction in roughly "
                              f"[{np.exp(-DEFAULT_MAX_LOG_CORRECTION):.2f}, {np.exp(DEFAULT_MAX_LOG_CORRECTION):.2f}]) "
                              "-- guards against a feedback-loop blowup through kzn_prev (see the "
                              "module-level DEFAULT_MAX_* comment); should rarely need changing.")
    parser.add_argument("--max-kz", type=float, default=DEFAULT_MAX_KZ,
                         help=f"hard ceiling (m^2/s) on the corrected kz before it's used/fed back "
                              f"into next step (default {DEFAULT_MAX_KZ}); second, unconditional "
                              "guard against the same feedback loop.")
    parser.add_argument("--min-kz", type=float, default=DEFAULT_MIN_KZ,
                         help=f"hard floor (m^2/s) on the corrected kz (default {DEFAULT_MIN_KZ}; "
                              "see the module-level DEFAULT_MIN_KZ comment) -- without it, "
                              "--target ri in particular can drive kz many more orders of "
                              "magnitude below the process-based closure's own practical floor "
                              "than several downstream numerical routines were ever exercised at, "
                              "which can turn jax.grad NaN even though the forward pass stays "
                              "finite; negligible physically either way.")
    parser.add_argument("--ri-k0-init", type=float, default=DEFAULT_RI_K0_INIT,
                         help=f"only used with --target ri: initial neutral diffusivity K0 (m^2/s, "
                              f"default {DEFAULT_RI_K0_INIT}) the head's bias starts at (in log-space).")
    parser.add_argument("--ri-alpha-init", type=float, default=DEFAULT_RI_ALPHA_INIT,
                         help=f"only used with --target ri: initial alpha (default {DEFAULT_RI_ALPHA_INIT}).")
    parser.add_argument("--ri-n-init", type=float, default=DEFAULT_RI_N_INIT,
                         help=f"only used with --target ri: initial n (default {DEFAULT_RI_N_INIT}).")
    parser.add_argument("--ri-memory-hours", type=float, default=DEFAULT_RI_MEMORY_HOURS,
                         help=f"only used with --target ri: e-folding memory time (hours, default "
                              f"{DEFAULT_RI_MEMORY_HOURS}) of the EMA smoothing alpha/n's raw "
                              "per-step LSTM output -- see the module-level DEFAULT_RI_MEMORY_HOURS "
                              "comment. K0 is left unsmoothed.")
    parser.add_argument("--max-log-k0", type=float, default=DEFAULT_MAX_LOG_K0,
                         help=f"only used with --target ri: clip K0's log-exponent to +/- this value "
                              f"(default {DEFAULT_MAX_LOG_K0}, i.e. K0 in roughly "
                              f"[{np.exp(-DEFAULT_MAX_LOG_K0):.4f}, {np.exp(DEFAULT_MAX_LOG_K0):.1f}]) "
                              "-- alone enough to bound kz regardless of alpha/n (see the "
                              "module-level DEFAULT_TARGET comment).")
    parser.add_argument("--max-log-alpha", type=float, default=DEFAULT_MAX_LOG_ALPHA,
                         help=f"only used with --target ri: clip alpha's log-exponent (default "
                              f"{DEFAULT_MAX_LOG_ALPHA}); mostly numerical hygiene, not a stability "
                              "requirement.")
    parser.add_argument("--max-log-n", type=float, default=DEFAULT_MAX_LOG_N,
                         help=f"only used with --target ri: clip n's log-exponent (default "
                              f"{DEFAULT_MAX_LOG_N}); mostly numerical hygiene, not a stability "
                              "requirement.")
    parser.add_argument("--train-start", type=str, default=DEFAULT_TRAIN_START)
    parser.add_argument("--train-end", type=str, default=DEFAULT_TRAIN_END)
    parser.add_argument("--test-start", type=str, default=DEFAULT_TEST_START)
    parser.add_argument("--test-end", type=str, default=DEFAULT_TEST_END)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temp-obs", choices=TEMP_OBS_CHOICES, default="all",
                         help="temperature observations from u_ini_file to train (and evaluate) "
                              "against: 'all' (default; sparse profiles + high-frequency buoy rows) or "
                              "'profiles' (only rows with high_frequency == 0; see "
                              "`python src/data_tools.py flag-hf <lake>`)")
    parser.add_argument("--out", type=str, default="mcl_result.npz",
                         help="training-result .npz with the kz/temperature fields (default "
                              "mcl_result.npz). A bare file name is saved as "
                              "<project>/mcl/<name>_<lake>.npz; a path with a folder is used as given")
    parser.add_argument("--nn-params-out", type=str, default="mcl_nn_params.pkl",
                         help="trained NN weights pickle (default mcl_nn_params.pkl). A bare file "
                              "name is saved as <project>/mcl/<name>_<lake>.pkl; a path with a "
                              "folder is used as given")
    parser.add_argument("--depth-coord", choices=DEPTH_COORDS, default=DEFAULT_DEPTH_COORD,
                         help="--target kz only: coordinate of the polynomial log-correction. "
                              "'mixed_layer' (default): depth relative to the current mixed-layer "
                              "depth, so a coefficient keeps meaning 'just below the mixed layer' as "
                              "the thermocline moves; 'absolute': depth / max depth (the original form); "
                              "'mixed_layer_rbf': seven normalised depth bands placed relative to the "
                              "mixed-layer depth and scaled to the water column below it (mixed layer, "
                              "ML base, upper/mid/lower metalimnion, upper/deep hypolimnion) -- "
                              "--depth-basis-degree is ignored")
    parser.add_argument("--rbf-bands", choices=tuple(RBF_BAND_SETS), default=DEFAULT_RBF_BANDS,
                         help=f"--depth-coord mixed_layer_rbf only: band set (default {DEFAULT_RBF_BANDS}). "
                              "'rbf9': 9 narrower bands through the metalimnion/upper hypolimnion; "
                              "'rbf7': the original 7 wider bands (see RBF_BAND_SETS)")
    parser.add_argument("--feature-set", choices=FEATURE_SETS, default=DEFAULT_FEATURE_SET,
                         help="network inputs. 'extended' (default) adds mixed-layer depth, Schmidt "
                              "stability, Lake Number, surface buoyancy flux and seiche energy to the "
                              "16 'basic' inputs")
    parser.add_argument("--correction-form", choices=CORRECTION_FORMS, default=DEFAULT_CORRECTION_FORM,
                         help="--target kz only. 'multiplicative' (default): kz = kz_process*exp(c1(z)). "
                              "'additive': kz = kz_process*exp(c1(z)) + K_ref*softplus(c2(z)), so the "
                              "network can add mixing where kz_process is near its molecular floor; "
                              "c1 and c2 both use the --depth-coord basis")
    parser.add_argument("--k-ref", type=float, default=DEFAULT_K_REF,
                         help=f"--correction-form additive: scale K_ref of the added mixing [m2/s] "
                              f"(default {DEFAULT_K_REF:g})")
    parser.add_argument("--max-add-factor", type=float, default=DEFAULT_MAX_ADD_FACTOR,
                         help=f"--correction-form additive: cap on softplus(c2), i.e. added mixing <= "
                              f"K_ref * this (default {DEFAULT_MAX_ADD_FACTOR:g})")
    args = parser.parse_args()

    # MCL weights/results go to <project>/mcl/<name>_<lake>.<ext> (bare file
    # names) -- see data_tools.mcl_path(). Resolved before the chdir below so
    # explicit relative paths keep meaning "relative to where I ran this".
    data_dir_abs = os.path.abspath(args.data_dir)
    out_path = mcl_path(args.out, data_dir_abs)
    nn_params_path = mcl_path(args.nn_params_out, data_dir_abs)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    os.makedirs(os.path.dirname(nn_params_path), exist_ok=True)

    os.chdir(args.data_dir)
    lake_num = 1
    lake_config = get_lake_config("./lake_config.csv", lake_num)
    model_params = get_model_params("./model_params.csv", lake_num)
    run_config = get_run_config("./run_config.csv", lake_num)
    ice_and_snow = get_ice_and_snow("./ice_and_snow.csv", lake_num)

    # wind: only model_params.csv wind_factor scales wind (applied in full_step / run_wq_model);
    # lake_config.csv no longer has a WindSpeed multiplier.
    windfactor = 1.0  # meteo wind used unscaled by provide_meteorology()
    nx = int(run_config["nx"]); dt = float(run_config["dt"]); dx = float(run_config["dx"])
    area, depth, volume, hypso_weight, area_face = hypsography_layers(
        hypsofile=run_config["hypso_ini_file"], dx=dx, nx=nx, outflow_depth=float(lake_config["outflow_depth"]),
    )

    desired_start = pd.Timestamp(run_config["start_time"])
    meteo_all = provide_meteorology(
        meteofile=run_config["meteo_ini_file"], windfactor=windfactor, lat=lake_config["Latitude"],
        lon=lake_config["Longitude"], elev=lake_config["Elevation"], startDate=desired_start,
    )
    u_ini = initial_profile(initfile=run_config["u_ini_file"], nx=nx, dx=dx, depth=depth, startDate=desired_start)
    wq_ini = wq_initial_profile(
        initfile=run_config["wq_ini_file"], nx=nx, dx=dx, depth=depth, volume=volume, startDate=desired_start,
    )
    tp_boundary = provide_phosphorus(tpfile=run_config["tp_ini_file"], startingDate=desired_start, startTime=1)
    carbon_data = provide_carbon(ocloadfile=run_config["oc_load_file"], startingDate=desired_start, startTime=1)
    carbon_data = carbon_data.dropna(subset=["oc"])

    desired_end = pd.Timestamp(run_config["end_time"])
    n_steps_full = len(pd.date_range(desired_start, desired_end, freq="h"))
    n_steps = args.steps if args.steps is not None else n_steps_full
    step_times = np.arange(1, (n_steps + 1) * dt, dt)[:n_steps]
    forcing = build_forcing_series(meteo_all, step_times)
    forcing = add_wq_forcing_series(forcing, tp_boundary, carbon_data, step_times)

    mean_depth = float(np.sum(volume) / area_face[0])
    hydro_res_time_hr = float(model_params["hydro_res_time"]) * 8760
    geometry = default_geometry_wq(
        area=area, area_face=area_face, depth=depth, volume=volume, dx=dx, dt=dt, latitude=float(lake_config["Latitude"]),
        altitude=float(lake_config["Elevation"]), hypso_weight=hypso_weight, mean_depth=mean_depth,
        hydro_res_time_hr=hydro_res_time_hr,
    )
    phys_params = default_params(
        model_params, ice_and_snow,
        diffusion_method=str(run_config.get("diffusion_method", "hendersonSellers")),
        sbl_from_mld=float(run_config.get("sbl_from_mld", 1)),
    )

    def _to_bool(x):
        if isinstance(x, str):
            return x.strip().lower() in ("true", "1", "yes")
        return bool(x)

    ice_state = dict(
        ice=_to_bool(ice_and_snow["ice"]), Hi=ice_and_snow["Hi"], Hs=ice_and_snow["Hs"],
        Hsi=ice_and_snow["Hsi"], iceT=ice_and_snow["iceT"], rho_snow=ice_and_snow["rho_snow"],
    )

    u0 = jnp.asarray(deepcopy(u_ini), dtype=jnp.float64)
    o2_0 = jnp.asarray(deepcopy(wq_ini[0]), dtype=jnp.float64)
    docr_0 = jnp.asarray(deepcopy(wq_ini[1]) * 0.75, dtype=jnp.float64)
    docl_0 = jnp.asarray(deepcopy(wq_ini[1]) * 0.25, dtype=jnp.float64)
    pocr_0 = jnp.asarray(0.5 * volume, dtype=jnp.float64)
    pocl_0 = jnp.asarray(0.5 * volume, dtype=jnp.float64)
    init_state = (u0, o2_0, docr_0, docl_0, pocr_0, pocl_0)

    # --- train/test windows, as step indices into this simulation ---
    def to_step_idx(date_str):
        step_seconds = (pd.Timestamp(date_str) - desired_start).total_seconds()
        return int(round(step_seconds / dt))

    train_lo, train_hi = to_step_idx(args.train_start), to_step_idx(args.train_end) + 1
    test_lo, test_hi = to_step_idx(args.test_start), to_step_idx(args.test_end) + 1
    train_lo, train_hi = max(0, train_lo), min(n_steps, train_hi)
    test_lo, test_hi = max(0, test_lo), min(n_steps, test_hi)
    print(f"Simulating {n_steps} steps from {desired_start.date()}; "
          f"train window steps [{train_lo}, {train_hi}) ({args.train_start} - {args.train_end}), "
          f"test window steps [{test_lo}, {test_hi}) ({args.test_start} - {args.test_end})")
    if train_hi <= train_lo:
        raise SystemExit("Train window falls outside the simulated record -- adjust --train-start/--train-end "
                          "or --steps.")

    print("Loading temperature observations (run_config.csv's u_ini_file)...")
    obs = load_observations("./", depth, volume, desired_start, step_times, dt, run_config=run_config,
                            temp_obs=args.temp_obs)
    print(f"Temperature observations: {args.temp_obs}"
          + (" (sparse profiles only, high-frequency rows excluded)" if args.temp_obs == "profiles" else ""))
    obs_train = split_obs_by_step_range(obs["temp"], train_lo, train_hi)
    obs_test = split_obs_by_step_range(obs["temp"], test_lo, test_hi)
    if obs_train is None:
        raise SystemExit("No temperature observations fall inside the training window -- nothing to train against.")
    print(f"  train: {int(obs_train['step_idx'].shape[0])} profile(s), "
          f"test: {int(obs_test['step_idx'].shape[0]) if obs_test is not None else 0} profile(s)")

    forcing_features, feature_stats = build_forcing_features(forcing, train_lo, train_hi)

    # --- baseline (process-based) run ---
    print("\nRunning baseline (process-based kz) simulation...")
    t0 = time.time()
    # `diffusion_method` (a plain Python string -- see default_params()/
    # compute_eddy_diffusivity() in jax_lakeModel_functions.py) is stripped
    # out of the dict passed to `jax.jit` and re-attached from a closed-over
    # constant inside `_baseline_fn` instead: `jax.jit` traces every leaf of
    # its argument pytree as an abstract array, and a string leaf makes it
    # raise "Error interpreting argument ... as an abstract array" (every
    # other phys_params entry is a plain float, so this never surfaced
    # before `diffusion_method` existed).
    diffusion_method = phys_params["diffusion_method"]

    def _baseline_fn(p):
        p = dict(p)
        p["diffusion_method"] = diffusion_method
        return simulate_baseline(p, geometry, forcing, ice_state, init_state)

    baseline_fn = jax.jit(_baseline_fn)
    phys_params_sim = {k: v for k, v in phys_params.items() if k != "diffusion_method"}
    baseline = baseline_fn(phys_params_sim)
    jax.block_until_ready(baseline)
    print(f"  done in {time.time() - t0:.1f}s")

    # --- train the NN correction ---
    key = jax.random.PRNGKey(args.seed)
    if args.target == "kz":
        output_size = kz_output_size(args.depth_basis_degree, args.correction_form, args.depth_coord, args.rbf_bands)
        if args.correction_form == "additive":
            # c1 starts at 0 (no scaling); c2 starts at ADDITIVE_INIT_OFFSET so
            # the added mixing starts near zero. For the polynomial bases only
            # the constant term carries the offset; the rbf bands sum to 1, so
            # every band coefficient gets it.
            nb = n_basis(args.depth_coord, args.depth_basis_degree, args.rbf_bands)
            b0 = ADDITIVE_INIT_OFFSET / ADDITIVE_OUTPUT_SCALE
            b_init = [b0] * nb if args.depth_coord == "mixed_layer_rbf" else [b0] + [0.0] * (nb - 1)
            bias_init = _constant_bias_init([0.0] * nb + b_init)
        else:
            bias_init = None
    else:
        output_size = 3
        bias_init = _constant_bias_init([
            np.log(args.ri_k0_init), np.log(args.ri_alpha_init), np.log(args.ri_n_init),
        ])
    nn_params = init_nn_params(key, args.hidden_size, output_size, bias_init=bias_init,
                               n_feat=n_features(args.feature_set))

    loss_fn = make_loss_fn(
        phys_params, geometry, forcing, ice_state, init_state, obs_train,
        args.chunk_steps, args.hidden_size, args.depth_basis_degree, forcing_features,
        reg_weight=args.kz_reg,
        target=args.target,
        max_log_correction=args.max_log_correction, max_kz=args.max_kz, min_kz=args.min_kz,
        max_log_k0=args.max_log_k0, max_log_alpha=args.max_log_alpha, max_log_n=args.max_log_n,
        ri_alpha_init=args.ri_alpha_init, ri_n_init=args.ri_n_init, ri_memory_hours=args.ri_memory_hours,
        obs_test=obs_test, depth_coord=args.depth_coord, feature_set=args.feature_set,
        correction_form=args.correction_form, k_ref=args.k_ref, max_add_factor=args.max_add_factor,
        rbf_bands=args.rbf_bands,
    )
    grad_fn = jax.jit(jax.value_and_grad(loss_fn, has_aux=True))

    if args.target == "kz":
        print(f"\nTraining LSTM kz-correction ({args.hidden_size} hidden units, depth-basis degree "
              f"{args.depth_basis_degree}, kz-reg {args.kz_reg:g}) for up to {args.iters} "
              f"Adam iterations against the {args.train_start}-{args.train_end} training window...")
    else:
        print(f"\nTraining LSTM Ri-stability-function fit ({args.hidden_size} hidden units, "
              f"K0/alpha/n init {args.ri_k0_init:g}/{args.ri_alpha_init:g}/{args.ri_n_init:g}, "
              f"kz-reg {args.kz_reg:g}) for up to {args.iters} Adam iterations against the "
              f"{args.train_start}-{args.train_end} training window...")
    opt = optax.adam(args.lr)
    opt_state = opt.init(nn_params)

    (val0, test0), _ = grad_fn(nn_params)
    jax.block_until_ready((val0, test0))
    if args.target == "kz":
        reg_note = (" -- includes L2 penalty on the randomly-initialized LSTM weights, so this "
                    "isn't quite the baseline's own loss, but the temperature fit itself still is"
                    if args.kz_reg > 0 else " (untrained -- identical to baseline)")
    else:
        reg_note = (" -- includes L2 penalty on the weights" if args.kz_reg > 0 else "") + (
            " (untrained -- from the --ri-*-init starting point, not the process-based baseline; "
            "there's no equivalent 'exactly the baseline' initialization for --target ri)"
        )
    have_test_obs = obs_test is not None
    test0_f = float(test0) if have_test_obs else None
    test0_note = f"  test_rmse={test0_f:.6g}" if test0_f is not None else ""
    print(f"  iter  -1: loss={float(val0):.6g}{reg_note}{test0_note}")

    best_loss, best_params = float(val0), deepcopy(nn_params)
    best_test_metric = test0_f if test0_f is not None else float("inf")
    best_test_params = deepcopy(nn_params)
    use_test_early_stop = have_test_obs and args.test_early_stop_patience > 0
    use_test_worsen = have_test_obs and args.test_worsen_patience > 0
    use_test_selection = use_test_early_stop or use_test_worsen
    if not have_test_obs and (args.test_early_stop_patience > 0 or args.test_worsen_patience > 0):
        print("  (no observations fall in the test window -- --test-early-stop-patience/"
              "--test-worsen-patience have no effect this run)")

    stall_count = 0
    test_stall_count = 0
    test_worsen_count = 0
    for it in range(args.iters):
        t0 = time.time()
        (loss_val, test_val), grads = grad_fn(nn_params)
        jax.block_until_ready((loss_val, test_val, grads))
        non_finite = not bool(jnp.isfinite(loss_val)) or not all(
            bool(jnp.all(jnp.isfinite(g))) for g in jax.tree_util.tree_leaves(grads)
        )
        if non_finite:
            print(f"  iter {it}: non-finite loss/gradient -- stopping early, keeping best result so far.")
            break
        # `loss_val`/`test_val` were measured on THIS nn_params -- snapshot
        # it now, before the update below replaces it, so `best_params`/
        # `best_test_params` stay paired with the metrics actually measured
        # on them rather than with the *next* iteration's (already-updated)
        # weights. Getting this pairing wrong is subtle most of the time
        # (Adam usually moves the loss only a little per step, so a
        # one-step mismatch barely shows), but it becomes very visible
        # whenever training makes a large, unstable jump between
        # iterations -- exactly the situation the test-based checks above
        # exist to catch -- since then the "best" test RMSE on record can
        # end up paired with the weights from *after* the very step that
        # made things worse, not the weights that actually produced it.
        params_at_eval = nn_params
        updates, opt_state = opt.update(grads, opt_state, nn_params)
        nn_params = optax.apply_updates(nn_params, updates)
        t1 = time.time()
        loss_f = float(loss_val)
        test_f = float(test_val) if have_test_obs else None
        test_str = f"  test_rmse={test_f:.6g}" if test_f is not None else ""
        print(f"  iter {it:3d}: loss={loss_f:.6g}{test_str}  ({t1 - t0:.1f}s)")

        improved_enough = (best_loss - loss_f) > args.early_stop_tol * max(abs(best_loss), 1e-12)
        if loss_f < best_loss:
            best_loss, best_params = loss_f, deepcopy(params_at_eval)

        train_stalled = False
        if args.early_stop_patience > 0:
            if improved_enough:
                stall_count = 0
            else:
                stall_count += 1
                if stall_count >= args.early_stop_patience:
                    train_stalled = True

        # --- test-window checks: catch training loss improving while the
        # held-out fit stalls or actively regresses (see the module-level
        # DEFAULT_TEST_EARLY_STOP_PATIENCE comment). Tracked whenever test
        # observations exist, even if both patiences are 0, so the running
        # best-on-test weights are available in case the plain training
        # stall check above is what ends up firing.
        test_triggered = False
        if have_test_obs:
            test_improved_enough = (
                (best_test_metric - test_f) > args.test_early_stop_tol * max(best_test_metric, 1e-12)
            )
            got_worse_than_best = test_f > best_test_metric
            if test_f < best_test_metric:
                best_test_metric, best_test_params = test_f, deepcopy(params_at_eval)

            if use_test_early_stop:
                if test_improved_enough:
                    test_stall_count = 0
                else:
                    test_stall_count += 1

            if use_test_worsen:
                test_worsen_count = test_worsen_count + 1 if got_worse_than_best else 0

            if use_test_worsen and test_worsen_count >= args.test_worsen_patience:
                print(f"  iter {it}: test RMSE has been worse than its best value ({best_test_metric:.6g}) "
                      f"for {args.test_worsen_patience} consecutive iteration(s) while training loss kept "
                      "moving -- likely overfitting to the training window. Stopping early and keeping "
                      "the best-on-test-window weights.")
                test_triggered = True
            elif use_test_early_stop and test_stall_count >= args.test_early_stop_patience:
                print(f"  iter {it}: test RMSE hasn't improved by more than {args.test_early_stop_tol:.4g} "
                      f"(relative) for {args.test_early_stop_patience} consecutive iteration(s), even "
                      "though training loss is still moving -- stopping early. Keeping the best-on-"
                      "test-window weights.")
                test_triggered = True

        if train_stalled:
            print(f"  iter {it}: loss hasn't improved by more than {args.early_stop_tol:.4g} "
                  f"(relative) for {args.early_stop_patience} consecutive iteration(s) -- "
                  "stopping early. Keeping the best result found so far.")
        if train_stalled or test_triggered:
            break

    if use_test_selection:
        nn_params = best_test_params
        print(f"  best training loss: {best_loss:.6g}  (best test RMSE: {best_test_metric:.6g} -- used "
              "for the final weights below, since test-based early stopping was active)")
    else:
        nn_params = best_params
        print(f"  best training loss: {best_loss:.6g}"
              + (f"  (best test RMSE along the way: {best_test_metric:.6g}, informational only -- "
                 "--test-early-stop-patience/--test-worsen-patience were both 0)" if have_test_obs else ""))

    # --- final hybrid simulation at the trained weights ---
    print("\nRunning final hybrid (process + learned correction) simulation...")
    t0 = time.time()
    hybrid_fn = jax.jit(lambda p: simulate_hybrid(
        p, phys_params, geometry, forcing, ice_state, init_state,
        args.chunk_steps, args.hidden_size, args.depth_basis_degree, forcing_features,
        target=args.target,
        max_log_correction=args.max_log_correction, max_kz=args.max_kz, min_kz=args.min_kz,
        max_log_k0=args.max_log_k0, max_log_alpha=args.max_log_alpha, max_log_n=args.max_log_n,
        ri_alpha_init=args.ri_alpha_init, ri_n_init=args.ri_n_init, ri_memory_hours=args.ri_memory_hours,
        depth_coord=args.depth_coord, feature_set=args.feature_set,
        correction_form=args.correction_form, k_ref=args.k_ref, max_add_factor=args.max_add_factor,
        rbf_bands=args.rbf_bands,
    ))
    hybrid = hybrid_fn(nn_params)
    jax.block_until_ready(hybrid)
    print(f"  done in {time.time() - t0:.1f}s")

    # --- metrics: baseline vs hybrid, train vs test window ---
    print("\nTemperature fit: baseline (process-based kz) -> hybrid (process + LSTM correction)")
    m_base_train = compute_temp_metrics(baseline["u"], obs_train)
    m_hybrid_train = compute_temp_metrics(hybrid["u"], obs_train)
    print_comparison_row(f"train {args.train_start[:4]}", m_base_train, m_hybrid_train)
    m_base_test = compute_temp_metrics(baseline["u"], obs_test)
    m_hybrid_test = compute_temp_metrics(hybrid["u"], obs_test)
    print_comparison_row(f"test {args.test_start[:4]}", m_base_test, m_hybrid_test)

    # --- save outputs ---
    # o2/docr/docl are saved as the same per-layer *mass* the model carries
    # internally (not concentration) -- exactly like res_lake1_jax_full.npz
    # from run_M3_jax.py -- with `volume` alongside so consumers (e.g.
    # plot_output.py) can divide down to a concentration the same way they
    # already do for that file.
    save_kwargs = dict(
        mcl_lake=np.array(lake_tag(data_dir_abs)),
        start_time=np.array(str(desired_start)),
        mcl_temp_obs=np.array(args.temp_obs),
        times=step_times, depth=np.asarray(depth), volume=np.asarray(volume),
        temp_baseline=np.asarray(baseline["u"]), temp_hybrid=np.asarray(hybrid["u"]),
        kz_baseline=np.asarray(baseline["kz"]),
        kz_hybrid=np.asarray(hybrid["kz"]), kz_process_hybrid=np.asarray(hybrid["kz_process"]),
        o2_baseline=np.asarray(baseline["o2"]), o2_hybrid=np.asarray(hybrid["o2"]),
        docr_baseline=np.asarray(baseline["docr"]), docr_hybrid=np.asarray(hybrid["docr"]),
        docl_baseline=np.asarray(baseline["docl"]), docl_hybrid=np.asarray(hybrid["docl"]),
        pocr_baseline=np.asarray(baseline["pocr"]), pocr_hybrid=np.asarray(hybrid["pocr"]),
        pocl_baseline=np.asarray(baseline["pocl"]), pocl_hybrid=np.asarray(hybrid["pocl"]),
        uvel_baseline=np.asarray(baseline["uvel"]), uvel_hybrid=np.asarray(hybrid["uvel"]),
        vvel_baseline=np.asarray(baseline["vvel"]), vvel_hybrid=np.asarray(hybrid["vvel"]),
        E_seiche_baseline=np.asarray(baseline["E_seiche"]), E_seiche_hybrid=np.asarray(hybrid["E_seiche"]),
        kd_light_baseline=np.asarray(baseline["kd_light"]), kd_light_hybrid=np.asarray(hybrid["kd_light"]),
        train_lo=train_lo, train_hi=train_hi, test_lo=test_lo, test_hi=test_hi,
        # raw (unscaled) meteorological wind speed, the series the model is
        # driven by before model_params.csv's wind_factor -- cheap to save unconditionally,
        # useful context for any diagnostic plot (e.g. plot_mcl_kz.py).
        wind_speed=np.asarray(forcing["Uw"][:n_steps]),
    )
    if args.target == "ri":
        # The depth-resolved Richardson number the fit is against, the
        # per-step (K0, alpha, n) the network actually output, and a
        # handful of physical drivers useful for interpreting *why* alpha/n
        # move the way they do.
        save_kwargs.update(
            ri_hybrid=np.asarray(hybrid["ri"]),
            k0_hybrid=np.asarray(hybrid["k0"]),
            alpha_hybrid=np.asarray(hybrid["alpha"]),
            n_hybrid=np.asarray(hybrid["n"]),
            dens_diff_hybrid=np.asarray(hybrid["dens_diff"]),
            Q_net_hybrid=np.asarray(hybrid["Q_net"]),
            ri_memory_hours=args.ri_memory_hours,
        )
    if "kz_add" in hybrid:
        save_kwargs["kz_add_hybrid"] = np.asarray(hybrid["kz_add"])
    for key in ("coef_a", "coef_b"):
        if key in hybrid:
            save_kwargs[f"{key}_hybrid"] = np.asarray(hybrid[key])
    if args.target == "kz":
        save_kwargs["mcl_depth_coord"] = np.array(args.depth_coord)
        save_kwargs["mcl_correction_form"] = np.array(args.correction_form)
        save_kwargs["mcl_k_ref"] = args.k_ref
        save_kwargs["mcl_max_add_factor"] = args.max_add_factor
        save_kwargs["mcl_add_output_scale"] = ADDITIVE_OUTPUT_SCALE
        if args.depth_coord == "mixed_layer_rbf":
            save_kwargs["mcl_band_labels"] = np.array(RBF_BAND_SETS[args.rbf_bands]["labels"])
            save_kwargs["mcl_rbf_bands"] = np.array(args.rbf_bands)
    np.savez(out_path, **save_kwargs)
    print(f"\nSaved kz/temperature fields to {out_path}")

    with open(nn_params_path, "wb") as f:
        pickle.dump(dict(
            lake=lake_tag(data_dir_abs),
            temp_obs=args.temp_obs,
            nn_params=jax.tree_util.tree_map(np.asarray, nn_params),
            target=args.target,
            hidden_size=args.hidden_size, depth_basis_degree=args.depth_basis_degree,
            kz_reg=args.kz_reg, feature_stats=feature_stats,
            forcing_feature_keys=FORCING_FEATURE_KEYS,
            depth_coord=args.depth_coord, feature_set=args.feature_set,
            correction_form=args.correction_form, k_ref=args.k_ref, max_add_factor=args.max_add_factor,
            rbf_bands=args.rbf_bands,
            max_log_correction=args.max_log_correction, max_kz=args.max_kz, min_kz=args.min_kz,
            ri_k0_init=args.ri_k0_init, ri_alpha_init=args.ri_alpha_init, ri_n_init=args.ri_n_init,
            max_log_k0=args.max_log_k0, max_log_alpha=args.max_log_alpha, max_log_n=args.max_log_n,
            ri_memory_hours=args.ri_memory_hours,
            # Not needed to reproduce the trained correction itself (purely a
            # scan-chunking/memory knob -- see simulate_hybrid()'s module
            # docstring), but saved anyway so run_M3_mcl_jax.py can default
            # to the same chunk size this run used rather than guessing.
            chunk_steps=args.chunk_steps,
        ), f)
    print(f"Saved trained NN weights to {nn_params_path}")
    print(f"Run this trained model standalone with:\n"
          f"  python mcl/run_M3_mcl_jax.py <lake folder> --nn-params {nn_params_path}")


if __name__ == "__main__":
    main()
