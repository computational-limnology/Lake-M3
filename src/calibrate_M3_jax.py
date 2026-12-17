"""
Gradient-based calibration for the JAX lake model.

Fits selected `model_params.csv` entries so the model's simulated
temperature/oxygen/DOC depth profiles better match the observed profiles
in `Ravn/L0001-HD.csv` (temperature) and `Ravn/L0001-WQ.csv` (dissolved
oxygen "do" and dissolved organic carbon "doc", both in mg/L), using
`jax.grad` through the full differentiable simulation
(`simulate_truncated()` below, built on `full_step` in
`jax_lakeModel_functions.py`).

Usage:
    python src/calibrate_M3_jax.py Ravn [--steps N] [--chunk-steps N] [--iters K]
        [--lr LR] [--topk K] [--params p1,p2,...] [--variables temp,o2,doc,poc,kd] [--sensitivity-only]

    `--params p1,p2,...` skips the sensitivity screen entirely (both the
    combined and per-variable rankings) and calibrates exactly the named
    parameters directly -- use this when you already know which parameters
    you want to tune and don't want to pay for screening. Omit `--params`
    to run the screen and auto-select as described below. `--params` together
    with `--sensitivity-only` is a no-op (nothing left to screen for) and
    exits immediately without calibrating.

Key design choices
-------------------
Unit conversion (mass vs. concentration): the model's internal WQ state
(`o2`, `docr`, `docl`, ...) is a per-layer *mass* (g = concentration *
layer volume), exactly like `wq_initial_profile()` builds it. Losses and
metrics compare *concentrations*: model mass / layer volume (`model_values`)
against the observed mg/L (= g/m^3), so every layer counts equally. (Until
2026-11-02 observations were converted to mass instead, which weighted the
squared residuals by volume^2 -- Ravn's surface layers ~550x more than the
near-bottom ones -- and made O2 RMSE values come out in mass units.) DOC is
compared against `docr + docl` combined, since the model only initializes
that 75/25 refractory/labile split heuristically and there is no separate
refractory/labile observation to calibrate each piece against. Temperature
needs no conversion. POC ("particulate organic carbon") is handled exactly
the same way as DOC: compared against `pocr + pocl` combined, divided by
layer volume. Unlike
temp/O2/DOC, POC observations are optional at the dataset level, not just
possibly absent from a given window -- Ravn's `L0001-WQ.csv` has no "poc"
rows at all, while Mendota's `ME_obs_depths.csv` does. This falls out
for free from the same "`None` if no matching rows produce a usable
profile" handling every other variable already gets in `load_observations()`
below: a dataset without POC observations simply gets `obs["poc"] is None`,
which drops out of the loss, the sensitivity screens, `--variables`
validation, and the final metrics table exactly like an out-of-window
temp/O2/DOC would, with zero dataset-specific branching anywhere in this
script.

Observation matching: temperature/O2/DOC observations (read from
`run_config.csv`'s `u_ini_file`/`wq_ini_file` -- `L0001-HD.csv`/
`L0001-WQ.csv` for Ravn -- via `data_tools.py`, shared with every
other script in this project) are long-format, irregular in both time
(roughly monthly profile dates) and depth. For each profile date, the
observed depths are linearly interpolated onto the model's depth grid
(`processBased_lakeModel_functions.get_hypsography`'s cell-centered
`depth` array); grid points beyond the observed depth range are masked
out rather than extrapolated (matching the spirit of
`initial_profile`/`wq_initial_profile`'s own "extend to lake max depth by
repeating the deepest observation" rule would be an unjustified
assumption for calibration targets, so we simply don't score those
points). Each profile date is mapped to the nearest simulation step via
`round((obs_datetime - start_date).total_seconds() / dt)`.

Note on the shipped data: Ravn/L0001-HD.csv contains the manual profiles
only; Mendota/observedTemp.txt contains the NTL-LTER buoy record plus the
manual profiles, told apart by its `high_frequency` column (use
`--temp-obs profiles|hf|all`). A raw high-frequency buoy record (e.g. JSON
thermistor-chain exports plus a sensor->depth file; not shipped) is not
read directly by this script (or by
`plot_output.py`): run `data_tools.py integrate-buoy` once first to fold
it into `u_ini_file` itself (see that script's module docstring and
`data_tools.load_buoy_temperature()`) -- it is a fixed-depth
thermistor chain (18 sensors) natively sampled roughly every 15 minutes,
averaged down to hourly bins, reshaped to the same long-format schema as
`u_ini_file`, and merged in as one additional "profile" per hourly
timestamp. This can add hundreds to thousands of extra profile dates
within its coverage window, all scored the same way as the sparser
manual profiles, with no buoy-specific code needed in this script at all.

Gradient horizon and truncated backpropagation through time (TBPTT):
`jax_lakeModel_functions.py`'s module docstring documents two genuine,
now-fixed gradient-safety bugs found while building this feature: (1)
`eddy_diffusivity_hendersonSellers` dividing by an exact-float64-zero
under deep, weakly-mixed conditions, and (2) `mixing_step`'s wind-mixing
`KE0` term taking `sqrt(0)` on exactly-calm-wind hours -- both are
`0 * inf = NaN` gradient artifacts at a single, identifiable expression,
not accumulated chaos. (2) is specifically what caused an earlier version
of this script to see NaN gradients somewhere between ~7500 and ~8000
hourly steps (roughly 10-11 months) into a continuous rollout over the
real Ravn forcing -- that was originally (incorrectly) attributed to an
inherent property of `mixing_step`'s chaotic, argmax-based branch
selection accumulating unbounded sensitivity. With both bugs fixed,
isolated ~2000-step windows spot-checked across the entire multi-year
Ravn record all give finite gradients, so there is no longer a known
fixed horizon to stay under.

Chunked/truncated backpropagation is still used here regardless, as a
safety net rather than a workaround for a known limit: this script runs
the *forward* simulation as one continuous multi-year trajectory (via
`simulate_truncated()`), but backpropagates through it in fixed-size
chunks (`--chunk-steps`, default `DEFAULT_CHUNK_STEPS` below), applying
`jax.lax.stop_gradient` to the carried state at each chunk boundary. This
is the standard "truncated BPTT" technique used for long RNN-like
rollouts: the simulated trajectory is identical to one un-chunked run
(chunking is invisible to the forward physics), but the backward pass
only ever has to differentiate through a single chunk's worth of steps
at a time. Two independent benefits fall out of this: (a) memory --
reverse-mode AD through `lax.scan` needs per-step residuals kept live for
the whole differentiated span, and chunking (together with `jax.checkpoint`
on the per-step body) keeps that bounded regardless of the total
simulation length; and (b) robustness -- if some future, still-undiscovered
singularity like (1)/(2) above turns up in one chunk, only that chunk's
gradient is lost, not the whole run's. Each parameter still receives a
gradient contribution from every chunk (summed into the total loss's
backward pass as usual), so the parameters are still fit against the
*entire* selected window, just without any single chunk's backward pass
spanning more than `--chunk-steps` steps. Setting `--chunk-steps` >=
`--steps` recovers the old, un-chunked behavior exactly (a single chunk).
This script still checks every gradient for finiteness each iteration and
stops early (keeping the best result so far) if a chunk ever does produce
a non-finite gradient.

Chunking is implemented as a *nested* `lax.scan` -- an outer scan over
chunks wrapping the existing per-step scan within each chunk (padding the
forcing series up to a whole number of chunks first, then trimming the
padding back off the output) -- rather than a plain Python `for` loop over
chunks. This matters for compile time, not just runtime: a Python loop is
unrolled at trace time, so `jax.jit` would bake one full copy of the
per-chunk computation into the compiled program *for every chunk*, making
compiled-program size (and compile time) grow with the total simulation
length. At a handful of chunks that's unnoticeable; at the default full
multi-year record (~22 chunks of 2000 steps), it made compilation itself
slow to the point of stalling or failing outright -- before ever reaching
the actual simulation. The nested-scan version compiles the chunk-body
computation exactly once and reuses it via the scan's own loop mechanism,
so compile time/size stay roughly constant regardless of how many chunks
the record needs. Numerically and for gradient-truncation purposes it is
identical to the old loop -- only how it gets compiled changed.

Parameter selection ("sensitive" parameters): rather than guessing a fixed
list, this script screens a documented pool of `model_params.csv` entries
that `default_params()` actually uses (CANDIDATE_PARAMS below -- excluding
fixed physical constants like `g`/`sigma`, and the OC-partitioning
fractions `prop_oc_*`, which must stay on a simplex and so aren't safe to
tweak individually) by computing the elasticity `|d(loss)/d(theta) *
theta|` for each one. Two rankings are computed from the same forward
pass: a *combined* one (`|d(combined weighted loss)/d(log theta)|`, one
`jax.grad` call -- this is what "sensitivity screen" printed before this
feature existed), and a *per-variable* one (`|d(loss_temp)/d(log theta)|`,
`|d(loss_o2)/d(log theta)|`, `|d(loss_doc)/d(log theta)|` separately, each
an *unweighted* per-variable MSE so one variable's arbitrary
inverse-variance weight can't hide a parameter that matters a lot to a
different variable -- one `jax.jacrev` call over the 3 per-variable losses,
which is one extra backward pass per present variable, not a separate
model run each). The per-variable ranking exists because a parameter can
be highly influential for one variable (e.g. a light-attenuation
parameter for DOC) while contributing little to the combined loss simply
because that loss is dominated by a differently-scaled variable. Note
that "one extra backward pass per present variable" is still real cost,
not a free byproduct of the one forward pass: with all three of
temp/O2/DOC present, the per-variable screen genuinely takes roughly 3x
as long as the combined screen above, since `jacrev` runs one backward
pass per output component. Both screens print how long they actually
took (blocking on the result first -- `jax.jit` dispatches
asynchronously, so timing the call itself without forcing completion
understates the real cost, sometimes badly).

By default (`--select-mode per-variable`), the parameters actually
calibrated are the *union* of each present variable's top
`--topk-per-variable` (default 5) most sensitive parameters -- so
whichever of temp/O2/DOC have observations in the window, their own most
sensitive parameters are guaranteed to be included, not just whichever
parameters happen to dominate the combined loss. `--select-mode combined`
restores the old behavior (top `--topk`, default 6, from the combined
ranking only). `--params` bypasses both screens *entirely* -- they are not
run at all in that case, not merely ignored -- and calibrates exactly the
named parameters. This is the fast path for "I already know which
parameters I want to tune": it skips the extra forward/backward passes
the screens cost (see above) and goes straight to the Adam loop. Either
way, selected parameters are optimized together with
Adam (`optax`), in log-space (so a single learning rate means "N%
relative step" for every parameter regardless of its raw scale, e.g.
km ~ 1e-6 vs. theta_r ~ 1.2), under a box constraint keeping each
parameter within [0.1x, 10x] of its starting value.

`--iters` is a ceiling, not a target: by default the Adam loop stops early
once the loss has gone `--early-stop-patience` (default 5) consecutive
iterations without improving by more than `--early-stop-tol` (default
1e-4, relative to the best loss seen so far) -- Adam's own step-to-step
noise means "no improvement over the last step" would trigger constantly,
so this tracks stalling against the *best* loss seen, not just the
previous iteration. `--early-stop-patience 0` disables this and always
runs the full `--iters`. Either way the best iterate found (not
necessarily the last one) is what gets reported/saved.

Restricting which variables count towards calibration (`--variables`):
by default every variable with observations in the window (temp/O2/DOC/POC,
whichever are present -- POC only for datasets whose `wq_ini_file` has
"poc" rows, e.g. Mendota but not Ravn) contributes to the loss and to the
sensitivity screens. `--variables temp` or `--variables o2,temp` (etc.)
restricts this to a named subset -- e.g. "only calibrate against
temperature" even though O2/DOC/POC observations also exist in the window. The excluded
variable(s) are dropped entirely from the loss (so their gradient
contributes nothing) and from the per-variable sensitivity screen/
selection, but -- since they cost nothing extra to compute, being read
from the same forward simulation -- they are still reported in the final
evaluation metrics table for reference, marked as "(not targeted)" so
it's clear they didn't influence the fit. Requesting a variable with no
observations in the window is an error (nothing to calibrate against for
it), rather than silently ignored.

Windowed calibration (`--windows years`, requires `--params`): instead of
one continuous run per iteration, the loss is computed on independent yearly
windows (default 1 Feb + 8016 h, first 28 days unscored), each started from
the model state of a continuous reference run on its start date, and run in
parallel over CPU devices (`--devices N [--single-thread]`; see
src/windows.py). Only years with scored observations are used;
`--test-years 2016,2018` or `every:4` holds years out and reports their loss.
The reference run is repeated every `--refresh-every` iterations so the start
states follow the parameters; the best parameters are then re-scored, since
losses with different start states aren't comparable, and the end of the run
reports initial vs best on the same start states. `--windows-per-iter K`
uses a random K-window subset per iteration. `--check-window-gradient`
compares the windowed gradient with the continuous-run gradient first.
Example (14 cores):
    python src/calibrate_M3_jax.py Ravn --variables temp --temp-obs profiles \
        --params sw_factor,wind_factor,k_max,seiche_alpha --windows years \
        --devices 14 --single-thread --test-years every:4 --check-window-gradient

Levenberg-Marquardt (`--optimizer lm`, needs `--windows years` and
`--params`; all training windows every iteration): the windowed loss is
written as a sum of squared residuals r = sqrt(weight_v / N_v) * (model -
obs) (sum r^2 = the Adam loss), the Jacobian dr/d log(p) is computed per
window by forward-mode AD (jax.jacfwd, one tangent per parameter, no memory
cost for long windows; untruncated by default, `--lm-jacobian-chunk N` to
truncate) in parallel over the devices, and damped Gauss-Newton steps are
taken within the same log-space bounds as Adam (src/lm_optimizer.py: Nielsen
damping update, `--lm-max-step` cap, `--lm-max-trials` rejected steps before
stopping). Test windows (`--test-years`) are scored every iteration as
validation only. Start states are refreshed every `--refresh-every` accepted
steps (1-2 recommended: LM steps are large). At the end, start states are
refreshed at the result and the parameter covariance s^2 (J^T J)^-1 is
reported (relative SE, conservative SE counting one value per profile date,
95% range, correlations, condition number) and saved to
calibration_lm_covariance.csv; iterations to calibration_lm_history.csv.
Example (14 cores):
    python src/calibrate_M3_jax.py Ravn --variables temp --temp-obs profiles \
        --params wind_factor,k_max,seiche_alpha,sbl_drho --windows years \
        --devices 14 --single-thread --test-years every:4 --optimizer lm --iters 10 --refresh-every 1

Evaluation: after optimization, the model is run once more at the initial
and at the calibrated parameters, and RMSE, NSE (Nash-Sutcliffe
efficiency), KGE (Kling-Gupta efficiency), and R^2 (squared Pearson
correlation) are reported for each variable that has observations
(temperature/O2/DOC), over exactly the (step, depth) pairs the loss
scores. These are plain numpy diagnostics computed after the fact, not
part of the differentiable loss itself. Printed to the console and saved
to `calibration_metrics.csv` alongside `calibration_result.csv` (the
parameter table).
"""
import argparse
import os
import time
from copy import deepcopy

import sys


def _early_device_flags(argv):
    """--devices N / --single-thread (windowed calibration) have to reach XLA
    before JAX is imported, so they're read from sys.argv here."""
    flags = os.environ.get("XLA_FLAGS", "")
    if "--devices" in argv:
        n = int(argv[argv.index("--devices") + 1])
        if n > 1 and "xla_force_host_platform_device_count" not in flags:
            flags += f" --xla_force_host_platform_device_count={n}"
    if "--single-thread" in argv and "xla_cpu_multi_thread_eigen" not in flags:
        flags += " --xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    os.environ["XLA_FLAGS"] = flags.strip()
    # With several devices XLA logs "This thread has been waiting for 5000ms ...
    # may be stuck" / "Thread is unstuck! ... false-positive" whenever one device
    # finishes a few seconds after the others; these flood the console and hide
    # the script's own output. They are hidden unless --xla-warnings is given.
    if "--devices" in argv and "--xla-warnings" not in argv:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        # newer jaxlib versions log these via absl, which ignores TF_CPP_MIN_LOG_LEVEL:
        # filter them out of stderr directly (see xla_log_filter.py)
        import xla_log_filter
        xla_log_filter.install()


if __name__ == "__main__":
    _early_device_flags(sys.argv)

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax import lax
import optax

from processBased_lakeModel_functions import (
    get_hypsography, provide_meteorology, initial_profile, wq_initial_profile,
    provide_phosphorus, provide_carbon, get_lake_config, get_model_params, get_run_config,
    get_ice_and_snow,
)
from jax_lakeModel_functions import (
    hypsography_layers,
    default_params, default_geometry_wq, make_initial_state_full, full_step,
)
from run_M3_jax import build_forcing_series, add_wq_forcing_series
from data_tools import (
    load_temperature_dataframe, load_water_quality_dataframe, TEMP_OBS_CHOICES, O2_OBS_CHOICES,
    OBS_SUBSET_LABEL,
    load_buoy_temperature,  # noqa: F401 -- re-exported for backward-compat imports of this name
)


# `--steps` defaults to None (the full available record -- safe now thanks
# to chunked/truncated backprop). `--chunk-steps` is what needs to stay
# safely inside the empirically-found ~7500-8000 hourly-step gradient
# horizon documented in jax_lakeModel_functions.py (see module docstring);
# 2000 leaves a healthy margin.
DEFAULT_CHUNK_STEPS = 2000   # ~83 days
DEFAULT_ITERS = 20
DEFAULT_LR = 0.05       # log-space Adam step ~= 5% relative parameter change
DEFAULT_EARLY_STOP_PATIENCE = 5   # 0 disables early stopping (always run --iters)
DEFAULT_EARLY_STOP_TOL = 1e-4     # relative loss improvement below this doesn't reset patience
DEFAULT_TOPK = 6
DEFAULT_TOPK_PER_VARIABLE = 5

# Per-parameter multipliers on the log-space Adam step (--lr) and on the
# allowed search range (default: 0.1x-10x of the initial value). Every
# parameter is already optimized as log(value), but with one shared --lr
# each moves by roughly the same ~5% per iteration, so a 20-iteration run
# can change any parameter by at most ~e^1 = 2.7x. That is fine for factors
# near 1 (sw_factor, wind_factor, ...) but too slow for diffusivity bounds
# that are only known to within orders of magnitude: k_min (molecular,
# ~1e-7) and k_max (fully turbulent, ~1e-4..1e-2 m2/s). A step multiplier
# of 5 gives ~25% per iteration (~1 decade in ~10 iterations), and a bound
# factor of 100 lets them move two decades either way. Adam normalizes the
# gradient magnitude away, so scaling the gradient would do nothing --
# the multiplier is applied to Adam's *update* instead (see main()).
# Override or extend from the command line with --lr-scale / --bound-factor.
DEFAULT_PARAM_LR_SCALE = {"k_min": 5.0, "k_max": 5.0, "seiche_alpha": 5.0,
                          # Arrhenius bases enter as theta**(T - 20): a 1 % change in theta is a
                          # ~15 % change in the rate at 5 degC, so Adam steps are 10x smaller
                          "theta_r": 0.1, "theta_npp": 0.1, "theta_sod": 0.1}
DEFAULT_PARAM_BOUND_FACTOR = {"k_min": 100.0, "k_max": 100.0, "seiche_alpha": 100.0,
                              # fractions: keep <= 1 from their defaults (0.8 -> [0.64, 1.0]; 0.3 -> [0.09, 1.0])
                              "beta_oc": 1.25, "LIGHTUSEBYPHOTOS": 1 / 0.3,
                              # Arrhenius bases: 1.08 -> [1.038, 1.123] (default x10 would allow 0.108-10.8)
                              "theta_r": 1.04, "theta_npp": 1.04, "theta_sod": 1.04}
DEFAULT_BOUND_FACTOR = 10.0


def parse_name_value_list(text, what):
    """Parse 'name=value,name=value' (or name:value) into {name: float(value)}."""
    out = {}
    if not text:
        return out
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        sep = "=" if "=" in item else (":" if ":" in item else None)
        if sep is None:
            raise SystemExit(f"{what}: expected name=value, got {item!r}")
        name, value = item.split(sep, 1)
        try:
            out[name.strip()] = float(value)
        except ValueError:
            raise SystemExit(f"{what}: value for {name.strip()!r} is not a number: {value!r}")
    return out

# model_params.csv entries that default_params() actually threads into the
# simulation, restricted to ones that are safe/sensible to tweak in
# isolation. Excluded: physical constants (g, sigma), the OC-partitioning
# fractions prop_oc_docr/docl/pocr/pocl (must sum sensibly across pools,
# not safe to move independently), and beta (not a model_params.csv column
# at all -- run_wq_model never lets the caller override it either).
# "oc_load_factor" is a JAX-only addition (see default_params()/full_step()
# in jax_lakeModel_functions.py): a multiplier on oc_load_file.csv's "oc"
# concentration column, treating the overall scale of the carbon-loading
# boundary condition as an unknown to calibrate rather than a fixed input.
CANDIDATE_PARAMS = [
    "km", "Cd", "denThresh",
    "kd_light", "light_water", "light_doc", "light_poc",
    "sw_factor", "at_factor", "wind_factor", "Hgeo",
    "theta_r", "theta_npp", "k_half",
    "resp_docr", "resp_docl", "resp_pocr", "resp_pocl",
    "settling_rate_labile", "settling_rate_refractory",
    "f_sod", "d_thick", "meltP", "oc_load_factor", "k_min", "k_max", "alpha", "n", "Cd_bottom",
    "seiche_alpha", "sbl_drho","W_str",
    "npp_pmax", "npp_alpha", "npp_k_tp", "kgas_factor", "beta_oc", "LIGHTUSEBYPHOTOS",
    "theta_sod", "k_sedc", "k_burial",
]


# Observation variables the calibration knows about, in canonical order.
# "kd" is the light extinction coefficient [1/m] (e.g. derived from Secchi
# depth), stored in the water-quality file as variable "kd" with one value
# per date; it is compared against the model's own kd_light (computed each
# step from light_water + light_doc*DOC + light_poc*POC in full_step).
OBS_VARIABLES = ("temp", "o2", "doc", "poc", "kd")

# Model fields compared against each observed variable (summed), and the
# variables whose model state is a per-layer *mass* (g, conc * layer volume)
# while the observations are concentrations (mg/L = g/m3). Losses and metrics
# compare concentrations: model mass / layer volume vs observed mg/L, so every
# layer counts equally (comparing masses weighted the residuals by volume^2,
# i.e. surface layers ~550x more than near-bottom ones in Ravn).
VAR_FIELDS = {"temp": ("u",), "o2": ("o2",), "doc": ("docr", "docl"), "poc": ("pocr", "pocl"),
              "kd": ("kd_light",)}
CONC_VARS = ("o2", "doc", "poc")


def model_values(var, per_step, idx, volume):
    """Model values comparable to the observations of `var` at the steps
    `idx`: the sum of VAR_FIELDS[var], divided by the layer volume for the
    mass variables in CONC_VARS (-> mg/L). Works on numpy and jax arrays."""
    sim = sum(per_step[f][idx] for f in VAR_FIELDS[var])
    return sim / volume if var in CONC_VARS else sim


def load_observations(data_dir, depth, volume, start_date, step_times, dt, run_config=None, temp_obs="all",
                      o2_obs="all"):
    """Load temperature/O2/DOC observations, restrict to the simulation
    window, and build per-variable dicts of (step_idx, values, mask)
    arrays on the model's depth grid. `values` are in observation units:
    degC for temperature, mg/L (= g/m3) for o2/doc/poc -- the model's
    per-layer masses are divided by layer volume before comparing
    (`model_values`), so no conversion happens here.
    Returns a dict with keys "temp", "o2", "doc" (each None if no
    observations fall in the simulation window).

    `temp_obs`: "all" (default) uses every temperature row of u_ini_file;
    "profiles" drops the high-frequency buoy rows (high_frequency == 1, see
    `data_tools.py flag-hf`) and keeps only the sparse manual profiles;
    "hf" keeps only the high-frequency rows.
    `o2_obs`: the same choice for dissolved oxygen in wq_ini_file (flag set
    by `data_tools.py flag-hf-wq`).

    Temperature comes from `run_config`'s `u_ini_file` (falling back to
    `L0001-HD.csv` if `run_config` isn't given) and O2/DOC from
    `wq_ini_file` (falling back to `L0001-WQ.csv`) -- see
    `data_tools.load_temperature_dataframe()`/
    `load_water_quality_dataframe()`. If the high-frequency buoy
    thermistor-chain record should be included, run
    `data_tools.py integrate-buoy` once first to fold the raw buoy files
    (not shipped with this repository) into `u_ini_file` directly -- each of its hourly
    timestamps then becomes its own "profile" (matching `u_ini_file`'s
    per-datetime grouping) automatically, with no buoy-specific code
    needed here any more. This can add hundreds to thousands of extra
    profile dates within the buoy's coverage window, all scored the same
    way as the sparser manual profiles."""
    depth = np.asarray(depth)
    volume = np.asarray(volume)
    n_steps = len(step_times)
    sim_end = start_date + pd.Timedelta(seconds=float(step_times[-1]))

    def profile_to_grid(depth_obs, val_obs):
        order = np.argsort(depth_obs)
        d_sorted, v_sorted = depth_obs[order], val_obs[order]
        # de-duplicate identical depths (irregular source data occasionally
        # repeats a depth for the same date) by averaging
        uniq_d, inv = np.unique(d_sorted, return_inverse=True)
        if len(uniq_d) < len(d_sorted):
            v_avg = np.zeros_like(uniq_d, dtype=float)
            counts = np.zeros_like(uniq_d, dtype=float)
            np.add.at(v_avg, inv, v_sorted)
            np.add.at(counts, inv, 1.0)
            v_sorted = v_avg / counts
            d_sorted = uniq_d
        if len(d_sorted) < 2:
            return None, None
        f = interp1d(d_sorted, v_sorted, kind="linear", bounds_error=False, fill_value=np.nan)
        vals = f(depth)
        mask = ~np.isnan(vals)
        return np.where(mask, vals, 0.0), mask

    def build(df, depth_col, value_col, mass_convert):
        df = df[(df["datetime"] >= start_date) & (df["datetime"] <= sim_end)]
        idxs, vals_list, mask_list = [], [], []
        for dtval, group in df.groupby("datetime"):
            vals, mask = profile_to_grid(group[depth_col].values.astype(float), group[value_col].values.astype(float))
            if vals is None or not mask.any():
                continue
            if mass_convert:
                vals = vals * volume
            step_idx = int(round((dtval - start_date).total_seconds() / dt))
            if step_idx < 0 or step_idx >= n_steps:
                continue
            idxs.append(step_idx)
            vals_list.append(vals)
            mask_list.append(mask)
        if not idxs:
            return None
        return dict(
            step_idx=jnp.asarray(np.asarray(idxs)),
            values=jnp.asarray(np.stack(vals_list)),
            mask=jnp.asarray(np.stack(mask_list)),
        )

    def build_scalar(df, value_col):
        """Like `build`, for a variable with one value per date and no depth
        (e.g. kd): same-date values are averaged; `values`/`mask` are 1-D."""
        df = df[(df["datetime"] >= start_date) & (df["datetime"] <= sim_end)]
        df = df.dropna(subset=[value_col])
        idxs, vals = [], []
        for dtval, group in df.groupby("datetime"):
            step_idx = int(round((dtval - start_date).total_seconds() / dt))
            if step_idx < 0 or step_idx >= n_steps:
                continue
            idxs.append(step_idx)
            vals.append(float(group[value_col].astype(float).mean()))
        if not idxs:
            return None
        return dict(
            step_idx=jnp.asarray(np.asarray(idxs)),
            values=jnp.asarray(np.asarray(vals)),
            mask=jnp.asarray(np.ones(len(idxs), dtype=bool)),
        )

    hd = load_temperature_dataframe(data_dir, run_config, temp_obs=temp_obs)
    temp_obs = build(hd, "Depth_meter", "Water_Temperature_celsius", mass_convert=False) if hd is not None else None

    wq = load_water_quality_dataframe(data_dir, run_config, o2_obs=o2_obs)
    if wq is not None:
        o2_obs = build(wq[wq["variable"] == "do"], "depth", "observation", mass_convert=False)
        doc_obs = build(wq[wq["variable"] == "doc"], "depth", "observation", mass_convert=False)
        # POC ("particulate organic carbon") is only present for some
        # datasets (e.g. Mendota's ME_obs_depths.csv has a "poc" row
        # per sample; Ravn's L0001-WQ.csv has no such rows at all) -- absent
        # entirely is the normal case, not an error, so this falls out to
        # None below exactly like temp/o2/doc do when their own source rows
        # are missing. Compared against pocr+pocl combined (see extract_pairs/
        # make_loss_fn), mirroring how doc is compared against docr+docl.
        poc_obs = build(wq[wq["variable"] == "poc"], "depth", "observation", mass_convert=False)
        # Light extinction kd [1/m], optional like poc: one value per date.
        kd_obs = build_scalar(wq[wq["variable"] == "kd"], "observation")
    else:
        o2_obs = doc_obs = poc_obs = kd_obs = None

    return dict(temp=temp_obs, o2=o2_obs, doc=doc_obs, poc=poc_obs, kd=kd_obs)


def obs_weight(obs):
    """Inverse-variance weight (1 / variance of the observations) so
    temperature (degC) and O2/DOC/POC (mg/L) or kd (1/m) contribute
    comparably to a combined loss."""
    if obs is None:
        return 0.0
    vals = np.asarray(obs["values"])[np.asarray(obs["mask"])]
    var = float(np.var(vals)) if vals.size > 0 else 0.0
    return 1.0 / var if var > 1e-12 else 1.0


def _rmse(sim, obs):
    return float(np.sqrt(np.mean((sim - obs) ** 2)))


def _r2(sim, obs):
    """Squared Pearson correlation coefficient (the "goodness of fit"
    sense of R^2 -- distinct from NSE below, which also penalizes bias
    and scale errors, not just the correlation)."""
    if len(obs) < 2 or np.std(obs) < 1e-12 or np.std(sim) < 1e-12:
        return float("nan")
    r = np.corrcoef(sim, obs)[0, 1]
    return float(r ** 2)


def _nse(sim, obs):
    """Nash-Sutcliffe Efficiency: 1 - SS_res/SS_tot. 1 = perfect,
    0 = no better than predicting the observed mean, <0 = worse."""
    denom = np.sum((obs - np.mean(obs)) ** 2)
    if denom < 1e-12:
        return float("nan")
    return float(1 - np.sum((obs - sim) ** 2) / denom)


def _kge(sim, obs):
    """Kling-Gupta Efficiency: 1 - sqrt((r-1)^2 + (alpha-1)^2 + (beta-1)^2),
    with alpha = std(sim)/std(obs) (variability ratio) and
    beta = mean(sim)/mean(obs) (bias ratio). 1 = perfect."""
    if np.std(obs) < 1e-12 or abs(np.mean(obs)) < 1e-12:
        return float("nan")
    r = np.corrcoef(sim, obs)[0, 1]
    alpha = np.std(sim) / np.std(obs)
    beta = np.mean(sim) / np.mean(obs)
    return float(1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2))


def extract_pairs(per_step, obs, volume):
    """Flatten the masked (sim, obs) pairs actually scored by the loss,
    per variable, as plain numpy arrays -- for RMSE/NSE/KGE/R2 reporting
    (metrics are computed outside of JAX; they're diagnostics, not part
    of the differentiable loss). O2/DOC/POC in mg/L (model mass / volume)."""
    pairs = {}
    vol = np.asarray(volume)
    for var in OBS_VARIABLES:
        o = obs.get(var)
        if o is None:
            continue
        idx = np.asarray(o["step_idx"])
        sim = np.asarray(model_values(var, {f: np.asarray(per_step[f]) for f in VAR_FIELDS[var]}, idx, vol))
        mask = np.asarray(o["mask"])
        pairs[var] = (sim[mask], np.asarray(o["values"])[mask])
    return pairs


def compute_metrics(sim_fn, params, obs, volume, extra_obs=None):
    """Run the model once at `params` via the already-`jax.jit`-compiled
    `sim_fn` (built once in `main()` from `simulate_truncated` and reused
    for both the initial and calibrated parameters -- same compiled
    program either way, since only the parameter *values* differ, not
    their shapes/dtypes/keys, so the second call is a cache hit rather
    than a second compile) and compute RMSE/NSE/KGE/R2 for every variable
    that has observations, over exactly the (step, depth) pairs the loss
    function scores. `extra_obs` ({label: (variable, obs_dict)}) adds rows
    for observation subsets the loss did not use (e.g. the O2 profiles
    after an --o2-obs hf calibration), from the same simulation.
    """
    per_step = sim_fn(params)
    pairs = extract_pairs(per_step, obs, volume)
    for label, (var, o) in (extra_obs or {}).items():
        extra = extract_pairs(per_step, {var: o}, volume)
        if var in extra:
            pairs[label] = extra[var]
    metrics = {}
    for name, (sim, obsv) in pairs.items():
        metrics[name] = dict(
            n=len(obsv), rmse=_rmse(sim, obsv), nse=_nse(sim, obsv),
            kge=_kge(sim, obsv), r2=_r2(sim, obsv),
        )
    return metrics


def print_metrics_table(title, metrics_initial, metrics_final, active_vars=None):
    """`active_vars`, if given, marks variables that did NOT contribute to
    the loss (e.g. excluded via --variables) as "(not targeted)" -- they
    are still reported here since the forward simulation already produces
    them at no extra cost, but they had no gradient influence on the fit."""
    print(f"\n{title}")
    header = f"  {'variable':10s} {'n':>5s} {'RMSE (init->cal)':>24s} {'NSE (init->cal)':>22s} " \
             f"{'KGE (init->cal)':>22s} {'R2 (init->cal)':>22s}"
    print(header)
    for name in metrics_final:
        mi, mf = metrics_initial[name], metrics_final[name]
        flag = "  (not targeted)" if active_vars is not None and name not in active_vars else ""
        print(f"  {name:10s} {mf['n']:5d} "
              f"{mi['rmse']:10.4g} -> {mf['rmse']:<9.4g} "
              f"{mi['nse']:8.3f} -> {mf['nse']:<9.3f} "
              f"{mi['kge']:8.3f} -> {mf['kge']:<9.3f} "
              f"{mi['r2']:8.3f} -> {mf['r2']:<9.3f}{flag}")


def make_chunk_bounds(n_steps, chunk_steps):
    """[(start, end), ...] covering [0, n_steps) in steps of at most
    `chunk_steps` (the last chunk may be shorter)."""
    bounds = []
    start = 0
    while start < n_steps:
        end = min(start + chunk_steps, n_steps)
        bounds.append((start, end))
        start = end
    return bounds


def simulate_truncated(params, geometry, forcing, ice_state, init_state, chunk_steps):
    """Run the same physics as `run_full_model`, but split into fixed-size
    chunks with `lax.stop_gradient` applied to the carried state at each
    chunk boundary -- truncated backpropagation through time (see module
    docstring). The *forward* trajectory is bit-identical to one
    un-chunked `run_full_model` call (chunking only changes which
    state-to-state gradient paths survive backpropagation); only the
    gradient differs from an (unstable, exploding) un-chunked one.

    Implemented as a *nested* `lax.scan` (outer scan over chunks, wrapping
    the inner per-step scan within a chunk) rather than a Python loop over
    chunks, so the compiled program is the same size regardless of how
    many chunks the record needs -- see module docstring. `chunk_steps`
    need not evenly divide the record: the forcing series is padded up to
    a whole number of chunks first (by repeating its last real row, so the
    padded tail is physically boring rather than an artificial spike) and
    the padding is trimmed back off the output before returning, invisibly
    to every caller.

    Returns a `per_step` dict with keys u/o2/docr/docl/pocr/pocl, each
    shape (n_steps, nx) -- same shape/keys `run_full_model` returns. This
    does mean the whole trajectory's output is held in memory at once (a
    few hundred MB at most for this model's nx=64 and multi-year record);
    that's an acceptable trade for keeping the loss/metrics code identical
    regardless of chunking.
    """
    u0, o2_0, docr_0, docl_0, pocr_0, pocl_0 = init_state
    nx = u0.shape[0]
    state = make_initial_state_full(
        u0, o2_0, docr_0, docl_0, pocr_0, pocl_0, nx, **ice_state,
    )
    n_steps = forcing["Uw"].shape[0]
    n_chunks = -(-n_steps // chunk_steps)  # ceil division
    n_padded = n_chunks * chunk_steps
    pad = n_padded - n_steps

    if pad > 0:
        forcing_padded = {
            k: jnp.concatenate([v, jnp.broadcast_to(v[-1], (pad,) + v.shape[1:])], axis=0)
            for k, v in forcing.items()
        }
    else:
        forcing_padded = forcing

    forcing_chunked = jax.tree_util.tree_map(
        lambda v: v.reshape((n_chunks, chunk_steps) + v.shape[1:]), forcing_padded,
    )

    # `jax.checkpoint` (gradient checkpointing / rematerialization) on the
    # per-step body: without it, differentiating through `lax.scan` needs
    # every step's internal residuals (Thomas-solve intermediates, the
    # mixing/convection loops' internals, the per-layer 5x5 MPRK solves,
    # ...) kept live for the whole chunk, which is what actually ran this
    # sandbox out of memory (~4.6 GB) at just 6 chunks of 2000 steps. With
    # `jax.checkpoint`, only the small per-step carry (the physical state)
    # is kept; the backward pass recomputes each step's forward residuals
    # on demand instead of storing them, trading ~2x extra compute for
    # memory that no longer scales with chunk length.
    @jax.checkpoint
    def step_body(s, forcing_t):
        new_s, diag = full_step(s, forcing_t, geometry, params)
        outputs = dict(
            u=new_s.u, o2=new_s.o2, docr=new_s.docr, docl=new_s.docl, pocr=new_s.pocr, pocl=new_s.pocl,
            kd_light=diag["kd_light"],
        )
        return new_s, outputs

    # Checkpointed again at the chunk level, for the same reason: without
    # it, backpropagating through the *outer* scan would keep every
    # chunk's forward residuals live at once (scaling with chunk COUNT,
    # i.e. with total simulation length again, just one level up); with
    # it, only the small state carry is kept between chunks, and each
    # chunk's own (already-checkpointed) inner scan is recomputed on
    # demand during the backward pass.
    @jax.checkpoint
    def chunk_body(s, forcing_chunk):
        s, per_step_c = lax.scan(step_body, s, forcing_chunk)
        # Truncate BPTT here: gradients flow freely *within* the chunk
        # just completed, but not from later chunks back into it.
        s = jax.tree_util.tree_map(lax.stop_gradient, s)
        return s, per_step_c

    _, per_step_chunked = lax.scan(chunk_body, state, forcing_chunked)
    return {
        k: v.reshape((n_padded,) + v.shape[2:])[:n_steps]
        for k, v in per_step_chunked.items()
    }


def make_loss_fn(base_params, geometry, forcing, ice_state, init_state, obs, weights, chunk_steps):
    """Combined loss: sum over variables of weights[var] * mean squared error
    over that variable's scored values (O2/DOC/POC in mg/L, `model_values`)."""
    volume = geometry["volume"]

    def loss_fn(theta_log):
        params = dict(base_params)
        params.update({name: jnp.exp(v) for name, v in theta_log.items()})
        per_step = simulate_truncated(params, geometry, forcing, ice_state, init_state, chunk_steps)
        total = 0.0
        for var in OBS_VARIABLES:
            o = obs.get(var)
            if o is None:
                continue
            sim = model_values(var, per_step, o["step_idx"], volume)
            err2 = (sim - o["values"]) ** 2 * o["mask"]
            total = total + weights[var] * jnp.sum(err2) / jnp.maximum(jnp.sum(o["mask"]), 1.0)
        return total

    return loss_fn


def make_per_variable_loss_fn(base_params, geometry, forcing, ice_state, init_state, obs, chunk_steps, var_names):
    """Like `make_loss_fn`, but returns a length-`len(var_names)` vector of
    *unweighted* per-variable mean squared errors instead of one combined
    weighted scalar -- one run of the model feeds `jax.jacrev` (a handful
    of extra backward passes, not a separate simulation per variable), used
    for the per-variable sensitivity ranking in `main()`."""
    volume = geometry["volume"]

    def fn(theta_log):
        params = dict(base_params)
        params.update({name: jnp.exp(v) for name, v in theta_log.items()})
        per_step = simulate_truncated(params, geometry, forcing, ice_state, init_state, chunk_steps)
        losses = []
        for var in var_names:
            o = obs[var]
            sim = model_values(var, per_step, o["step_idx"], volume)
            err2 = (sim - o["values"]) ** 2 * o["mask"]
            losses.append(jnp.sum(err2) / jnp.maximum(jnp.sum(o["mask"]), 1.0))
        return jnp.stack(losses)

    return fn


# ---------------------------------------------------------------------------
# Windowed calibration (--windows years): see src/windows.py
# ---------------------------------------------------------------------------

def parse_test_years(spec, years):
    """'' -> none; 'every:N' -> every N-th window year (counting from the
    first); otherwise a comma-separated list of years."""
    if not spec:
        return set()
    if spec.startswith("every:"):
        n = int(spec.split(":", 1)[1])
        return {y for i, y in enumerate(sorted(years)) if i % n == n - 1}
    return {int(y) for y in spec.split(",") if y.strip()}


class WindowedLoss:
    """The calibration loss evaluated on independent yearly windows (each
    started from a saved state of a continuous reference run) instead of one
    continuous run. Same loss as make_loss_fn -- weights[var] * sum of squared
    errors / number of scored values, per variable -- pooled over the windows,
    with observations inside each window's spin-up not scored."""

    def __init__(self, W, setup, windows_df, active_vars, obs, weights, chunk_steps, window_steps,
                 n_devices, seed=0):
        self.W, self.S, self.win = W, setup, windows_df.reset_index(drop=True)
        self.vars = list(active_vars)
        self.weights = {v: float(weights[v]) for v in self.vars}
        self.window_steps = window_steps
        self.n_devices = n_devices
        self.rng = np.random.default_rng(seed)
        fields = tuple(dict.fromkeys(f for v in self.vars for f in VAR_FIELDS[v]))
        self.sim = W.make_window_simulator(setup["geom"], setup["params"], chunk_steps=chunk_steps, outputs=fields)
        self.F = W.window_forcing(setup["forcing"], self.win, window_steps)
        self.OBS = {}
        for v in self.vars:
            o = W.window_obs(obs[v], self.win)
            m = o["mask"] & (o["valid"].reshape(o["valid"].shape + (1,) * (o["mask"].ndim - 2)))
            self.OBS[v] = dict(idx=o["step_idx"], val=o["values"], mask=m.astype(float))
        self.counts = {v: self.OBS[v]["mask"].reshape(len(self.win), -1).sum(axis=1) for v in self.vars}
        self.states = None   # daily reference states (dict of arrays)
        self.states_theta = None

        sim, vars_ = self.sim, self.vars
        volume = jnp.asarray(setup["geom"]["volume"])
        self.volume = volume

        def per_window(theta, state0, forcing, obsw, scale):
            out = sim(theta, state0, forcing)
            total = 0.0
            for v in vars_:
                o = obsw[v]
                pred = model_values(v, out, o["idx"], volume)
                total = total + scale[v] * jnp.sum((pred - o["val"]) ** 2 * o["mask"])
            return total

        def loss(theta, st, F, OBS, scale):
            return W.run_batched(per_window, theta, (st, F, OBS, scale), n_devices=n_devices, reduce_sum=True)

        self._vg = jax.jit(jax.value_and_grad(loss))
        self._f = jax.jit(loss)
        self.n_dates = {v: W.window_obs(obs[v], self.win)["valid"].sum(axis=1) for v in self.vars}
        self._ne_cache = {}
        self.chunk_steps = chunk_steps

    def normal_equations(self, theta, idx, names, jac_chunk=0):
        """Levenberg-Marquardt pieces over the windows `idx`: residuals
        r = sqrt(scale_v) * (model - obs) (so sum r^2 = this class's loss),
        Jacobian J = dr/d theta by forward-mode AD (jacfwd: one tangent per
        parameter), computed per window in parallel; returns numpy
        (A = J^T J, g = J^T r, L = r^T r, per-window dict(L, g)).
        jac_chunk = truncation of the Jacobian in steps (0 = whole window, i.e.
        no truncation -- forward mode needs no memory for it)."""
        key = (tuple(names), int(jac_chunk))
        if key not in self._ne_cache:
            W, vars_ = self.W, self.vars
            chunk = self.window_steps if not jac_chunk else jac_chunk
            fields = tuple(dict.fromkeys(f for v in vars_ for f in VAR_FIELDS[v]))
            sim = W.make_window_simulator(self.S["geom"], self.S["params"], chunk_steps=chunk, outputs=fields)
            names_ = list(names)

            def per_window(theta, state0, forcing, obsw, scale):
                def resid(th):
                    out = sim(th, state0, forcing)
                    rs = []
                    for v in vars_:
                        o = obsw[v]
                        pred = model_values(v, out, o["idx"], self.volume)
                        rs.append((jnp.sqrt(scale[v]) * (pred - o["val"]) * o["mask"]).reshape(-1))
                    return jnp.concatenate(rs)
                r = resid(theta)
                Jd = jax.jacfwd(resid)(theta)
                J = jnp.stack([Jd[n] for n in names_], axis=1)   # (R, P)
                return J.T @ J, J.T @ r, r @ r

            def ne(theta, st, F, OBS, scale):
                return W.run_batched(per_window, theta, (st, F, OBS, scale), n_devices=self.n_devices)

            self._ne_cache[key] = jax.jit(ne)
        A, g, L = self._ne_cache[key](theta, *self._batch(idx))
        A, g, L = np.asarray(A), np.asarray(g), np.asarray(L)
        return A.sum(axis=0), g.sum(axis=0), float(L.sum()), dict(L=L, g=g)

    def refresh(self, theta, label=""):
        t0 = time.time()
        self.states = self.W.reference_states(self.S, theta)
        self.states_theta = dict(theta) if theta else None
        print(f"  [windows] start states refreshed from a continuous reference run{label} "
              f"({time.time() - t0:.0f}s)", flush=True)

    def _batch(self, idx):
        sub = self.win.iloc[idx]
        st = self.W.window_start_states(self.states, sub)
        F = {k: v[idx] for k, v in self.F.items()}
        OBS = {v: {k: a[idx] for k, a in self.OBS[v].items()} for v in self.vars}
        # per-window weight weights[v] / (scored values of v in this batch), so
        # the summed loss is the pooled loss over the batch
        scale = {v: jnp.full(len(idx), self.weights[v] / max(float(self.counts[v][idx].sum()), 1.0))
                 for v in self.vars}
        return st, F, OBS, scale

    def subset(self, k):
        n = len(self.win)
        return np.arange(n) if not k or k >= n else np.sort(self.rng.choice(n, size=k, replace=False))

    def value_and_grad(self, theta, idx):
        return self._vg(theta, *self._batch(idx))

    def value(self, theta, idx):
        return self._f(theta, *self._batch(idx))


def run_lm(args, wl, wl_test, all_idx, selected, theta_log0, log_lo, log_hi):
    """Levenberg-Marquardt on the windowed loss (src/lm_optimizer.py), in
    log-parameters within the same bounds as Adam. The held-out test windows
    are scored every iteration for validation (not used for decisions). At the
    end the start states are refreshed at the result and the parameter
    covariance is computed from J^T J there (saved to
    calibration_lm_covariance.csv / calibration_lm_history.csv)."""
    from lm_optimizer import lm_minimize, covariance_report
    names = list(selected)
    to_theta = lambda x: {n: jnp.asarray(float(x[i])) for i, n in enumerate(names)}
    x0 = np.array([float(theta_log0[n]) for n in names])
    lo = np.array([float(log_lo[n]) for n in names]); hi = np.array([float(log_hi[n]) for n in names])
    jc = args.lm_jacobian_chunk

    def normal_eq(x):
        t0 = time.time()
        A, g, L, _ = wl.normal_equations(to_theta(x), all_idx, names, jac_chunk=jc)
        print(f"     (Jacobian over {len(all_idx)} windows: {time.time() - t0:.0f}s)", flush=True)
        return A, g, L

    def loss(x):
        return float(wl.value(to_theta(x), all_idx))

    def refresh(x):
        wl.refresh(to_theta(x), " (LM)")
        if wl_test is not None:
            wl_test.states = wl.states

    def validate(x):
        return float(wl_test.value(to_theta(x), wl_test.subset(0))) if wl_test is not None else None

    print(f"\nRunning Levenberg-Marquardt (up to {args.iters} iterations; Jacobian by forward-mode AD, "
          f"{'whole window' if not jc else f'truncated every {jc} steps'}; lambda0={args.lm_lambda0:g}, "
          f"max step {args.lm_max_step:g} log units; start states refreshed every "
          f"{args.refresh_every or 'never'} accepted step(s); "
          f"{'test windows reported as validation' if wl_test is not None else 'no test windows'})...",
          flush=True)
    out = lm_minimize(normal_eq, loss, x0, lo, hi, names=names, max_iters=args.iters,
                      lam0=args.lm_lambda0, max_trials=args.lm_max_trials, max_step=args.lm_max_step,
                      ftol=args.early_stop_tol, xtol=args.lm_xtol, refresh=refresh,
                      refresh_every=args.refresh_every, validate=validate,
                      stall_step=args.lm_stall_step, stall_iters=args.lm_stall_iters,
                      log=lambda m: print(m, flush=True))
    print(f"  LM stopped: {out['reason']}")
    x = out["x"]
    hist_path = os.path.join(os.getcwd(), "calibration_lm_history.csv")
    out["history"].to_csv(hist_path, index=False)

    # uncertainty at the result, with start states from a run at the result
    refresh(x)
    A, g, L, _ = wl.normal_equations(to_theta(x), all_idx, names, jac_chunk=jc)
    n = int(sum(float(np.asarray(wl.counts[v])[all_idx].sum()) for v in wl.vars))
    n_eff = int(sum(float(np.asarray(wl.n_dates[v])[all_idx].sum()) for v in wl.vars))
    tab, corr, info = covariance_report(x, A, L, n, n_eff, names)
    print(f"\nParameter uncertainty at the result (from J^T J; n = {n} scored values, "
          f"{n_eff} profile dates; condition number {info['cond']:.3g}):")
    print("  rel. SE = standard error of log(p) ~ relative error; 'conservative' counts each profile "
          "date as one independent value (residuals within a profile are correlated)")
    print(f"  {'parameter':16s} {'value':>11s} {'rel.SE':>8s} {'rel.SE cons.':>12s} "
          f"{'95% range (conservative)':>28s}")
    for r in tab.itertuples():
        flag = "" if r.identifiable else "   <-- not identifiable (conservative SE > 100%)"
        print(f"  {r.parameter:16s} {r.value:11.4g} {r.rel_se:8.2%} {r.rel_se_conservative:12.2%} "
              f"   [{r.lo95_conservative:.4g}, {r.hi95_conservative:.4g}]{flag}")
    print("  correlation matrix:")
    print("    " + corr.round(2).to_string().replace("\n", "\n    "))
    print(f"  gradient at the result: " + " ".join(f"{nm}:{2 * gi:+.3g}" for nm, gi in zip(names, g)))
    cov_path = os.path.join(os.getcwd(), "calibration_lm_covariance.csv")
    tab.join(corr.add_prefix("corr_"), on="parameter").assign(
        n=info["n"], n_eff=info["n_eff"], cond=info["cond"]).to_csv(cov_path, index=False)
    print(f"  (saved {cov_path} and {hist_path})")
    return to_theta(x), float(L)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir", nargs="?", default=".")
    parser.add_argument("--steps", type=int, default=None,
                         help="total simulation window in hourly steps (default: the full "
                              "record per run_config.csv's start_time/end_time)")
    parser.add_argument("--chunk-steps", type=int, default=DEFAULT_CHUNK_STEPS,
                         help=f"gradients are truncated every this many steps (default "
                              f"{DEFAULT_CHUNK_STEPS} -- see module docstring on truncated "
                              "BPTT; must stay well inside the ~7500-8000-step gradient horizon "
                              "documented in jax_lakeModel_functions.py)")
    parser.add_argument("--iters", type=int, default=DEFAULT_ITERS,
                         help="maximum Adam iterations (may stop earlier -- see --early-stop-patience)")
    parser.add_argument("--lr", type=float, default=DEFAULT_LR, help="log-space Adam learning rate")
    parser.add_argument("--lr-scale", type=str, default=None,
                         help="per-parameter multipliers on the log-space step, e.g. "
                              "'k_min=5,k_max=5,alpha=2' (merged over the defaults "
                              f"{DEFAULT_PARAM_LR_SCALE}; use name=1 to switch a default off)")
    parser.add_argument("--bound-factor", type=str, default=None,
                         help="per-parameter search range as a factor either side of the initial "
                              "value, e.g. 'k_min=100,k_max=100' (merged over the defaults "
                              f"{DEFAULT_PARAM_BOUND_FACTOR}; all other parameters use "
                              f"{DEFAULT_BOUND_FACTOR:g}x)")
    parser.add_argument("--early-stop-patience", type=int, default=DEFAULT_EARLY_STOP_PATIENCE,
                         help=f"stop the Adam loop once this many consecutive iterations fail to "
                              f"improve the loss by more than --early-stop-tol (default "
                              f"{DEFAULT_EARLY_STOP_PATIENCE}); 0 disables early stopping and always "
                              f"runs the full --iters")
    parser.add_argument("--early-stop-tol", type=float, default=DEFAULT_EARLY_STOP_TOL,
                         help=f"relative loss improvement (over the best loss so far) below which an "
                              f"iteration counts as non-improving for --early-stop-patience (default "
                              f"{DEFAULT_EARLY_STOP_TOL})")
    parser.add_argument("--topk", type=int, default=DEFAULT_TOPK,
                         help="number of parameters to calibrate from the COMBINED ranking "
                              "(only used with --select-mode combined)")
    parser.add_argument("--topk-per-variable", type=int, default=DEFAULT_TOPK_PER_VARIABLE,
                         help="number of parameters to take from EACH variable's own sensitivity "
                              "ranking (temp/o2/doc/poc); the union across present variables is "
                              "calibrated (default select mode -- see --select-mode)")
    parser.add_argument("--select-mode", choices=["per-variable", "combined"], default="per-variable",
                         help="'per-variable' (default): calibrate the union of each present "
                              "variable's top --topk-per-variable most sensitive parameters. "
                              "'combined': calibrate the top --topk parameters from the single "
                              "combined-loss ranking (the original behavior)")
    parser.add_argument("--params", type=str, default=None,
                         help="comma-separated parameter names to calibrate directly, "
                              "bypassing the sensitivity screen")
    win = parser.add_argument_group(
        "windowed calibration (--windows years; needs --params)",
        "Run the loss on independent yearly windows started from saved states of a continuous "
        "reference run, in parallel over CPU devices -- see src/windows.py. Final metrics are still "
        "computed from one continuous run.")
    win.add_argument("--windows", choices=("none", "years"), default="none")
    win.add_argument("--window-start", default="02-01", help="MM-DD start of every window (default 02-01)")
    win.add_argument("--window-steps", type=int, default=8016, help="window length in hours (default 8016 = to 31 Dec)")
    win.add_argument("--spinup-days", type=int, default=28, help="unscored days at each window start (default 28)")
    win.add_argument("--window-years", default=None, help="restrict to these years (comma list)")
    win.add_argument("--test-years", default="",
                     help="years held out of the loss: comma list, or 'every:N' for every N-th window "
                          "year; reported as a test loss at the start and end")
    win.add_argument("--refresh-every", type=int, default=5,
                     help="refresh the window start states (one continuous forward run) every N iterations "
                          "(default 5; 0 = never)")
    win.add_argument("--windows-per-iter", type=int, default=0,
                     help="random subset of training windows per iteration (0 = all; a multiple of "
                          "--devices is most efficient)")
    win.add_argument("--devices", type=int, default=1, help="CPU devices to spread windows over (default 1)")
    win.add_argument("--single-thread", action="store_true", help="one compute thread per device")
    win.add_argument("--xla-warnings", action="store_true",
                     help="show XLA's low-level log messages (with --devices > 1 they are hidden by "
                          "default, since the multi-device 'may be stuck' warnings flood the console)")
    win.add_argument("--check-window-gradient", action="store_true",
                     help="before calibrating, compare the windowed gradient with the continuous-run "
                          "gradient (cosine similarity, signs); costs one continuous gradient")
    parser.add_argument("--temp-obs", choices=TEMP_OBS_CHOICES, default="all",
                         help="temperature observations from u_ini_file to calibrate against: 'all' "
                              "(default; sparse profiles + high-frequency buoy rows), 'profiles' "
                              "(only rows with high_frequency == 0) or 'hf' (only high_frequency == 1); "
                              "the last two need the flag column, see `python src/data_tools.py flag-hf <lake>`")
    parser.add_argument("--o2-obs", choices=O2_OBS_CHOICES, default="all",
                         help="dissolved-oxygen observations from wq_ini_file: 'all' (default), 'profiles' "
                              "(high_frequency == 0) or 'hf' (high_frequency == 1); needs the flag column, see "
                              "`python src/data_tools.py flag-hf-wq <lake>`. With 'profiles'/'hf' the final "
                              "metrics also report O2 on the excluded subset (not targeted)")
    parser.add_argument("--variables", type=str, default=None,
                         help="comma-separated subset of temp,o2,doc,poc,kd to calibrate against "
                              "(default: all of temp/o2/doc/poc/kd that have observations in the "
                              "window -- poc/kd only if the configured wq_ini_file has 'poc'/'kd' "
                              "rows; kd is compared against the model's kd_light). "
                              "Excluded variables are dropped from the loss and "
                              "sensitivity screens entirely, but still reported in the final "
                              "evaluation metrics for reference.")
    parser.add_argument("--sensitivity-only", action="store_true",
                         help="only run and print the sensitivity screen, skip optimization")
    lm = parser.add_argument_group("Levenberg-Marquardt (--optimizer lm; needs --windows years)")
    lm.add_argument("--optimizer", choices=("adam", "lm"), default="adam",
                    help="adam (default) or lm: Levenberg-Marquardt with a forward-mode Jacobian "
                         "(meant for a handful of parameters; reports parameter uncertainty)")
    lm.add_argument("--lm-lambda0", type=float, default=1e-2, help="initial damping (x diag(J^T J))")
    lm.add_argument("--lm-max-trials", type=int, default=4,
                    help="rejected trial steps per iteration before stopping (default 4)")
    lm.add_argument("--lm-max-step", type=float, default=0.5,
                    help="max |step| per iteration in log units (0.5 = x/÷1.65; default 0.5)")
    lm.add_argument("--lm-jacobian-chunk", type=int, default=0,
                    help="truncate the Jacobian every N steps (0 = whole window, no truncation; default)")
    lm.add_argument("--lm-stall-step", type=float, default=0.02,
                    help="stop after --lm-stall-iters consecutive steps with max |dlog p| below this "
                         "(default 0.02 ~ 2%%; works with --refresh-every 1, unlike the loss test)")
    lm.add_argument("--lm-stall-iters", type=int, default=2, help="see --lm-stall-step (default 2; 0 = off)")
    lm.add_argument("--lm-xtol", type=float, default=1e-3,
                    help="stop when the largest log-parameter step is below this (default 1e-3 = 0.1%%)")
    args = parser.parse_args()
    # check name lists now -- they used to be parsed only after the reference
    # run and the baseline loss, so a typo failed ~15 minutes into a run
    for text, what in ((args.lr_scale, "--lr-scale"), (args.bound_factor, "--bound-factor")):
        bad = sorted(set(parse_name_value_list(text, what)) - set(CANDIDATE_PARAMS))
        if bad:
            parser.error(f"{what}: not in CANDIDATE_PARAMS: {bad}")
    if args.params:
        bad = sorted({p.strip() for p in args.params.split(",") if p.strip()} - set(CANDIDATE_PARAMS))
        if bad:
            parser.error(f"--params: not in CANDIDATE_PARAMS: {bad}")
    if args.optimizer == "lm":
        if args.windows != "years":
            parser.error("--optimizer lm needs --windows years")
        if args.windows_per_iter:
            parser.error("--optimizer lm uses all training windows every iteration; drop --windows-per-iter")
        if not args.params:
            parser.error("--optimizer lm needs --params")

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
    base_params = default_params(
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

    n_chunks = len(make_chunk_bounds(n_steps, args.chunk_steps))
    print(f"Loading observations and restricting to the {n_steps}-step "
          f"({n_steps * dt / 86400:.0f}-day) simulation window "
          f"({n_chunks} chunk(s) of up to {args.chunk_steps} steps for gradient truncation)...")
    obs = load_observations("./", depth, volume, desired_start, step_times, dt, run_config=run_config,
                            temp_obs=args.temp_obs, o2_obs=args.o2_obs)
    print(f"Temperature observations: {args.temp_obs} ({OBS_SUBSET_LABEL[args.temp_obs]})")
    print(f"Oxygen observations: {args.o2_obs} ({OBS_SUBSET_LABEL[args.o2_obs]})")
    o2_excluded = None
    if args.o2_obs != "all":
        other = "hf" if args.o2_obs == "profiles" else "profiles"
        o2_excluded = (f"o2[{other}]", ("o2", load_observations(
            "./", depth, volume, desired_start, step_times, dt, run_config=run_config,
            temp_obs=args.temp_obs, o2_obs=other)["o2"]))
        n_ex = 0 if o2_excluded[1][1] is None else int(o2_excluded[1][1]["step_idx"].shape[0])
        print(f"  (O2 {other} rows excluded from the loss: {n_ex} date(s); reported separately at the end)")
    for name in OBS_VARIABLES:
        n = int(obs[name]["step_idx"].shape[0]) if obs[name] is not None else 0
        print(f"  {name}: {n} profile date(s) in window")
    weights = {name: obs_weight(obs[name]) for name in OBS_VARIABLES}

    present_vars = [name for name in OBS_VARIABLES if obs[name] is not None]

    if args.variables:
        requested = [v.strip() for v in args.variables.split(",") if v.strip()]
        unknown = [v for v in requested if v not in OBS_VARIABLES]
        if unknown:
            raise SystemExit(f"--variables entries must be from {','.join(OBS_VARIABLES)}: unknown {unknown}")
        missing = [v for v in requested if v not in present_vars]
        if missing:
            raise SystemExit(
                f"--variables requested {missing}, but there are no observations for "
                f"{missing} in this {n_steps}-step window -- nothing to calibrate against "
                "for them. Try a different --steps window, or drop them from --variables."
            )
        # canonical temp/o2/doc/poc order regardless of how the user typed --variables
        active_vars = [name for name in OBS_VARIABLES if name in requested]
    else:
        active_vars = present_vars

    if not active_vars:
        print("No observations fall inside the simulation window -- nothing to calibrate against. "
              "Try passing --steps explicitly (or a larger value), or check that "
              "run_config.csv's start_time overlaps L0001-HD.csv/L0001-WQ.csv's date range.")
        return

    excluded_vars = [v for v in present_vars if v not in active_vars]
    print(f"  calibrating against: {active_vars}"
          + (f"  (present but excluded by --variables: {excluded_vars})" if excluded_vars else ""))

    # Variables left out of --variables are dropped from the loss entirely
    # (rather than merely down-weighted) by hiding their observations from
    # make_loss_fn/make_per_variable_loss_fn -- the full, unfiltered `obs`
    # is still used for the final evaluation metrics, so an excluded
    # variable is still reported (for reference) even though it never
    # contributed a gradient.
    obs_for_loss = {name: (obs[name] if name in active_vars else None) for name in OBS_VARIABLES}

    loss_fn = make_loss_fn(base_params, geometry, forcing, ice_state, init_state, obs_for_loss, weights, args.chunk_steps)

    candidates = [p for p in CANDIDATE_PARAMS if base_params.get(p) is not None]
    theta_log0 = {name: jnp.log(jnp.asarray(float(base_params[name]))) for name in candidates}
    # Shared across the screen (if run) and the Adam loop below (rather than
    # two separately-constructed jax.jit wrappers around the same loss_fn) --
    # they're called with different-sized parameter dicts (all candidates
    # vs. the selected subset) so each still compiles once regardless, but
    # there's no reason to build two wrapper objects for one function.
    grad_fn = jax.jit(jax.value_and_grad(loss_fn))

    wl = None
    if args.windows == "years":
        if not args.params:
            raise SystemExit("--windows years needs --params (the sensitivity screen runs on the "
                             "continuous record only)")
        import windows as W
        W.STATE_KEYS = None
        s0_full = make_initial_state_full(u0, o2_0, docr_0, docl_0, pocr_0, pocl_0, nx, **ice_state)
        W.STATE_KEYS = list(s0_full.keys())
        setup_w = dict(s0=s0_full, forcing={k: np.asarray(v) for k, v in forcing.items()}, geom=geometry,
                       params=base_params, start=desired_start, n_steps=n_steps, obs=obs)
        years = [int(y) for y in args.window_years.split(",")] if args.window_years else None
        allw = W.select_windows(setup_w, args.window_start, args.window_steps, args.spinup_days,
                                years=years, require_obs=None)
        keep = []
        for r in allw.itertuples():
            keep.append(any(obs_for_loss[v] is not None and np.any(
                (np.asarray(obs_for_loss[v]["step_idx"]) >= r.i_score) &
                (np.asarray(obs_for_loss[v]["step_idx"]) < r.i1)) for v in active_vars))
        allw = allw[keep].reset_index(drop=True)
        test_years = parse_test_years(args.test_years, allw["year"].tolist())
        train_w = allw[~allw["year"].isin(test_years)].reset_index(drop=True)
        test_w = allw[allw["year"].isin(test_years)].reset_index(drop=True)
        if not len(train_w):
            raise SystemExit("--windows years: no training windows with observations")
        D = jax.device_count()
        print(f"\nWindowed calibration: {len(train_w)} training window(s) {train_w['year'].tolist()}"
              + (f", {len(test_w)} test window(s) {test_w['year'].tolist()}" if len(test_w) else "")
              + f"; {args.window_steps} h from {args.window_start}, {args.spinup_days}-day spin-up; "
                f"{D} device(s){' (single-thread)' if args.single_thread else ''}; "
                f"start states refreshed every {args.refresh_every or 'never'} iteration(s)")
        wl = WindowedLoss(W, setup_w, train_w, active_vars, obs_for_loss, weights, args.chunk_steps,
                          args.window_steps, D)
        wl_test = (WindowedLoss(W, setup_w, test_w, active_vars, obs_for_loss, weights, args.chunk_steps,
                                args.window_steps, D) if len(test_w) else None)
        wl.refresh(None, " at the initial parameters")
        if wl_test is not None:
            wl_test.states = wl.states
        cont_grad_fn = grad_fn
        all_idx = wl.subset(0)

        def grad_fn(theta):   # noqa: F811 -- windowed replacement, same call signature
            return wl.value_and_grad(theta, wl.subset(args.windows_per_iter))

        def test_loss(theta):
            return float(wl_test.value(theta, wl_test.subset(0))) if wl_test is not None else None

    if args.params:
        # Bypass the sensitivity screen entirely: its only purpose is to
        # *choose* which parameters to calibrate, which is moot when the
        # caller already knows -- skipping it saves the (up to 1 + len(
        # active_vars)) extra backward passes the screen below runs, at the
        # cost of not seeing the ranking. A single forward+backward pass is
        # still run, just to report a baseline loss for the "before/after"
        # comparison at the end.
        selected = [p.strip() for p in args.params.split(",") if p.strip()]
        missing = [p for p in selected if p not in candidates]
        if missing:
            raise SystemExit(f"--params entries not in CANDIDATE_PARAMS/model_params.csv: {missing}")
        if args.sensitivity_only:
            print("--sensitivity-only has no effect together with --params (there is nothing "
                  "left to screen for once the parameters to calibrate are given explicitly) "
                  "-- exiting without calibrating. Drop --params to run the sensitivity screen.")
            return
        print(f"\n--params given: skipping the sensitivity screen, calibrating {selected} directly.")
        t0 = time.time()
        val0, _ = grad_fn(theta_log0)
        jax.block_until_ready(val0)  # see note below on async dispatch
        print(f"  baseline loss = {float(val0):.6g}  ({time.time() - t0:.1f}s)")
        if wl is not None:
            # a subset per iteration makes the baseline a sample; use all windows for the reference
            if args.windows_per_iter:
                val0 = wl.value(theta_log0, all_idx)
                print(f"  baseline loss over all training windows = {float(val0):.6g}")
            tl0 = test_loss(theta_log0)
            if tl0 is not None:
                print(f"  baseline test-window loss = {tl0:.6g}")
            if args.check_window_gradient:
                th_sel = {n: theta_log0[n] for n in selected}
                t0 = time.time()
                _, gw = wl.value_and_grad(th_sel, all_idx)
                _, gc = cont_grad_fn(th_sel)
                a = np.array([float(gw[n]) for n in selected]); b = np.array([float(gc[n]) for n in selected])
                cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-300))
                print(f"\n  Gradient check (windowed vs continuous run, {time.time() - t0:.0f}s): cosine similarity "
                      f"{cos:.3f}; signs agree for {int(np.sum(np.sign(a) == np.sign(b)))}/{len(a)} parameters")
                # The cosine is dominated by the largest gradient component, so
                # also report each parameter's ratio; Adam's steps depend on each
                # component separately (roughly its sign early on).
                ratio = np.where(np.abs(b) > 0, a / np.where(b == 0, 1.0, b), np.nan)
                for n, x, y, r in zip(selected, a, b, ratio):
                    flag = "" if np.sign(x) == np.sign(y) and 0.5 <= r <= 2.0 else "   <-- differs"
                    print(f"    {n:16s} windowed {x:+.4g}   continuous {y:+.4g}   ratio {r:.2f}{flag}")
                gc_path = os.path.join(os.getcwd(), "calibration_gradient_check.csv")
                pd.DataFrame({"parameter": selected, "grad_windowed": a, "grad_continuous": b,
                              "ratio_windowed_to_continuous": ratio}).assign(
                    cosine_similarity=cos).to_csv(gc_path, index=False)
                print(f"  (saved to {gc_path})")
    else:
        # --- sensitivity screen ---
        print(f"\nRunning sensitivity screen over {len(candidates)} candidate parameters "
              f"({n_steps} steps across {n_chunks} chunk(s) -- this runs the model once, jitted)...")
        t0 = time.time()
        val0, grad0 = grad_fn(theta_log0)
        jax.block_until_ready((val0, grad0))  # jax.jit dispatches asynchronously --
        # without forcing completion here, this timing (and every other one in this
        # script) would only measure dispatch, not the actual compute, making a
        # slow call look deceptively fast right up until something later actually
        # reads a value and blocks for the real duration.
        t1 = time.time()
        print(f"  baseline loss = {float(val0):.6g}  (screen took {t1 - t0:.1f}s)")

        elasticity = {}
        for name in candidates:
            g = float(grad0[name])  # d(loss)/d(log theta) = theta * d(loss)/d(theta) -- already the elasticity
            elasticity[name] = abs(g) if np.isfinite(g) else -1.0  # non-finite -> sort last, flagged below

        ranked = sorted(elasticity.items(), key=lambda kv: kv[1], reverse=True)
        print("\nCombined sensitivity ranking (|d(combined weighted loss)/d(log param)|, i.e. elasticity):")
        for name, e in ranked:
            flag = "  [NaN/Inf gradient -- excluded]" if e < 0 else ""
            print(f"  {name:28s} {e:12.4g}  (value={float(base_params[name]):.4g}){flag}")

        # --- per-variable sensitivity screen ---
        # Same forward pass, but ranks each present variable's *own* unweighted
        # loss separately (jax.jacrev over the stacked per-variable losses --
        # one extra backward pass per present variable, not a separate model
        # run), so a parameter that matters a lot to one variable can't be
        # buried by the combined ranking just because a differently-scaled
        # variable dominates the combined loss. See module docstring.
        per_var_loss_fn = make_per_variable_loss_fn(
            base_params, geometry, forcing, ice_state, init_state, obs_for_loss, args.chunk_steps, active_vars,
        )
        print(f"\nRunning per-variable sensitivity screen over {active_vars} "
              f"({len(active_vars)} extra backward pass(es), same forward pass as above)...")
        t0 = time.time()
        jac_fn = jax.jit(jax.jacrev(per_var_loss_fn))
        jac = jac_fn(theta_log0)
        jax.block_until_ready(jac)  # see note above -- force real completion before timing
        t1 = time.time()
        print(f"  (per-variable screen took {t1 - t0:.1f}s)")

        per_var_ranked = {}
        for i, var in enumerate(active_vars):
            elast_var = {}
            for name in candidates:
                g = float(jac[name][i])
                elast_var[name] = abs(g) if np.isfinite(g) else -1.0
            per_var_ranked[var] = sorted(elast_var.items(), key=lambda kv: kv[1], reverse=True)

        for var in active_vars:
            print(f"\nTop {args.topk_per_variable} sensitivity ranking for '{var}' "
                  f"(|d(loss_{var})/d(log param)|, unweighted, this variable only):")
            for name, e in per_var_ranked[var][: args.topk_per_variable]:
                flag = "  [NaN/Inf gradient -- excluded]" if e < 0 else ""
                print(f"  {name:28s} {e:12.4g}  (value={float(base_params[name]):.4g}){flag}")

        if args.sensitivity_only:
            return

        if args.select_mode == "combined":
            selected = [name for name, e in ranked if e >= 0][: args.topk]
        else:
            # Union of each active variable's own top --topk-per-variable,
            # order preserved by first appearance (temp's picks first, then
            # any new names from o2, then doc), duplicates dropped.
            selected = []
            for var in active_vars:
                for name, e in per_var_ranked[var][: args.topk_per_variable]:
                    if e >= 0 and name not in selected:
                        selected.append(name)
        print(f"\nCalibrating ({args.select_mode} selection): {selected}")

    theta_log = {name: theta_log0[name] for name in selected}
    x0 = {name: float(base_params[name]) for name in selected}
    lr_scale = dict(DEFAULT_PARAM_LR_SCALE)
    lr_scale.update(parse_name_value_list(args.lr_scale, "--lr-scale"))
    bound_factor = dict(DEFAULT_PARAM_BOUND_FACTOR)
    bound_factor.update(parse_name_value_list(args.bound_factor, "--bound-factor"))
    unknown = sorted((set(lr_scale) | set(bound_factor)) - set(CANDIDATE_PARAMS))
    if unknown:
        raise SystemExit(f"--lr-scale/--bound-factor name(s) not in CANDIDATE_PARAMS: {unknown}")
    # Bounds are symmetric in log space: [x0/B, x0*B]. log(x0) +- log(B)
    # (rather than min/max of the two products) also handles the
    # theoretically-possible negative initial value the old code guarded
    # against, since theta_log0 is only defined for x0 > 0 anyway.
    log_lo = {name: theta_log0[name] - jnp.log(bound_factor.get(name, DEFAULT_BOUND_FACTOR)) for name in selected}
    log_hi = {name: theta_log0[name] + jnp.log(bound_factor.get(name, DEFAULT_BOUND_FACTOR)) for name in selected}
    step_scale = {name: lr_scale.get(name, 1.0) for name in selected}
    scaled = {n: (step_scale[n], bound_factor.get(n, DEFAULT_BOUND_FACTOR)) for n in selected
              if step_scale[n] != 1.0 or bound_factor.get(n, DEFAULT_BOUND_FACTOR) != DEFAULT_BOUND_FACTOR}
    if scaled:
        print("  per-parameter log-step multiplier / search range (x either side of initial):")
        for n, (s, b) in scaled.items():
            print(f"    {n:16s} step x{s:g} (~{100 * (np.exp(args.lr * s) - 1):.0f}% per iteration), range {b:g}x")

    if args.optimizer == "lm":
        best_theta_log, best_loss = run_lm(args, wl, wl_test, all_idx, selected, theta_log0, log_lo, log_hi)
    else:
        opt = optax.adam(args.lr)
        opt_state = opt.init(theta_log)

        early_stop_msg = (
            f"early-stopping after {args.early_stop_patience} stalled iteration(s) "
            f"(tol={args.early_stop_tol:.4g})" if args.early_stop_patience > 0 else "early-stopping disabled"
        )
        print(f"\nRunning up to {args.iters} Adam iterations ({n_steps} steps/iteration across {n_chunks} "
              f"gradient-truncated chunk(s), jitted -- first iteration includes compile time; {early_stop_msg})...")
        best_loss, best_theta_log = float(val0), dict(theta_log0)
        history = [float(val0)]
        stall_count = 0  # consecutive iterations with no "significant" improvement -- see --early-stop-patience
        for it in range(args.iters):
            t0 = time.time()
            if wl is not None and args.refresh_every and it > 0 and it % args.refresh_every == 0:
                wl.refresh(theta_log, f" at iteration {it}")
                if wl_test is not None:
                    wl_test.states = wl.states
                # losses before and after a refresh aren't comparable (different start
                # states), so re-score the best parameters with the new states
                best_loss = float(wl.value(best_theta_log, all_idx))
                print(f"  [windows] best parameters re-scored with the new states: loss={best_loss:.6g}")
            loss_val, grads = grad_fn(theta_log)
            jax.block_until_ready((loss_val, grads))  # see note above on async dispatch
            non_finite = any(not bool(jnp.all(jnp.isfinite(v))) for v in grads.values()) or not np.isfinite(float(loss_val))
            if non_finite:
                print(f"  iter {it}: non-finite loss/gradient encountered -- stopping early "
                      "(see jax_lakeModel_functions.py's module docstring on the gradient horizon; "
                      "try a smaller --chunk-steps). Keeping the best result found so far.")
                break
            # `loss_val` was evaluated at the parameters *before* this update --
            # keep a copy so "best" refers to parameters that were actually
            # scored, not the untested ones one step further along.
            theta_evaluated = dict(theta_log)
            updates, opt_state = opt.update(grads, opt_state, theta_log)
            # Per-parameter step multiplier (see DEFAULT_PARAM_LR_SCALE) --
            # applied to Adam's update, since Adam itself is invariant to
            # rescaling the gradient.
            updates = {name: u * step_scale[name] for name, u in updates.items()}
            theta_log = optax.apply_updates(theta_log, updates)
            theta_log = {name: jnp.clip(v, log_lo[name], log_hi[name]) for name, v in theta_log.items()}
            t1 = time.time()
            loss_f = float(loss_val)
            history.append(loss_f)
            # Relative to the best loss seen *before* this iteration -- matches
            # the sense of "has progress stalled", not just "did this exact
            # step improve on the previous one" (which would be noisy with Adam).
            improved_enough = (best_loss - loss_f) > args.early_stop_tol * max(abs(best_loss), 1e-12)
            if loss_f < best_loss:
                best_loss, best_theta_log = loss_f, theta_evaluated
            print(f"  iter {it:3d}: loss={loss_f:.6g}  ({t1 - t0:.1f}s)")
            if args.early_stop_patience > 0:
                if improved_enough:
                    stall_count = 0
                else:
                    stall_count += 1
                    if stall_count >= args.early_stop_patience:
                        print(f"  iter {it}: loss hasn't improved by more than "
                              f"{args.early_stop_tol:.4g} (relative) for "
                              f"{args.early_stop_patience} consecutive iteration(s) -- stopping "
                              "early. Keeping the best result found so far.")
                        break

    print(f"\nBest loss: {best_loss:.6g}  (baseline was {float(val0):.6g}, "
          f"{100 * (1 - best_loss / float(val0)):.1f}% reduction)"
          + ("  -- windowed: compare the same-start-state line below" if wl is not None else ""))
    if wl is not None:
        # Losses from before and after start-state refreshes aren't directly
        # comparable, so score initial and best parameters once more on the same
        # footing: start states from a reference run with the best parameters.
        if args.optimizer != "lm":   # run_lm already refreshed at the best parameters
            wl.refresh({n: best_theta_log[n] for n in selected}, " at the best parameters")
        tr0, tr1 = float(wl.value(theta_log0, all_idx)), float(wl.value(best_theta_log, all_idx))
        print(f"  windowed training loss (same start states): {tr0:.6g} (initial) -> {tr1:.6g} (best), "
              f"{100 * (1 - tr1 / tr0):.1f}% reduction")
        if wl_test is not None:
            wl_test.states = wl.states
            print(f"  windowed test loss     (same start states): {test_loss(theta_log0):.6g} (initial) -> "
                  f"{test_loss(best_theta_log):.6g} (best)")
    print("\nCalibrated parameters:")
    print(f"  {'parameter':28s} {'initial':>14s} {'calibrated':>14s} {'change':>10s}")
    results = {}
    for name in selected:
        v0 = x0[name]
        v1 = float(jnp.exp(best_theta_log[name]))
        results[name] = dict(initial=v0, calibrated=v1)
        pct = 100 * (v1 / v0 - 1) if v0 != 0 else float("nan")
        print(f"  {name:28s} {v0:14.6g} {v1:14.6g} {pct:9.1f}%")

    # --- per-variable RMSE/NSE/KGE/R2, initial vs. calibrated params ---
    params_final = dict(base_params)
    params_final.update({name: float(jnp.exp(v)) for name, v in best_theta_log.items() if name in selected})
    # Built once and reused for both calls below: `params`'s keys/shapes/
    # dtypes are identical for the initial and calibrated parameter sets
    # (only the values differ), so the second call is a compiled-cache
    # hit rather than a second full compile of the whole simulation.
    #
    # `diffusion_method` (a plain Python string, added by default_params()
    # for the hendersonSellers/richardson switch -- see
    # jax_lakeModel_functions.compute_eddy_diffusivity()) is stripped out of
    # the dict actually passed to `jax.jit` below and re-attached inside the
    # wrapped function from a closed-over constant instead. `jax.jit` traces
    # every leaf of its argument pytree as an abstract array; a string leaf
    # makes it raise "Error interpreting argument ... as an abstract array"
    # (every other params entry is a plain float, so this never surfaced
    # before `diffusion_method` existed). The two call sites below already
    # guarantee this is the same fixed string both times (the run's own
    # `diffusion_method` never changes between the initial and calibrated
    # parameter sets), so closing over it is exact, not an approximation.
    diffusion_method = base_params["diffusion_method"]

    def _sim_fn(p):
        p = dict(p)
        p["diffusion_method"] = diffusion_method
        return simulate_truncated(p, geometry, forcing, ice_state, init_state, args.chunk_steps)

    sim_fn = jax.jit(_sim_fn)
    base_params_sim = {k: v for k, v in base_params.items() if k != "diffusion_method"}
    params_final_sim = {k: v for k, v in params_final.items() if k != "diffusion_method"}
    extra_obs = dict([o2_excluded]) if o2_excluded is not None and o2_excluded[1][1] is not None else None
    metrics_initial = compute_metrics(sim_fn, base_params_sim, obs, geometry["volume"], extra_obs)
    metrics_final = compute_metrics(sim_fn, params_final_sim, obs, geometry["volume"], extra_obs)
    print_metrics_table(
        "Evaluation metrics (computed at the same (step, depth) pairs the loss scores; "
        "NSE/KGE/R2: 1.0 = perfect fit):",
        metrics_initial, metrics_final, active_vars,
    )

    out_path = os.path.join(os.getcwd(), "calibration_result.csv")
    pd.DataFrame(results).T.rename_axis("parameter").to_csv(out_path)
    print(f"\nSaved calibrated parameter table to {out_path}")

    metrics_rows = []
    for name in metrics_final:
        row = dict(variable=name, n=metrics_final[name]["n"], targeted=name in active_vars)
        for m in ("rmse", "nse", "kge", "r2"):
            row[f"{m}_initial"] = metrics_initial[name][m]
            row[f"{m}_calibrated"] = metrics_final[name][m]
        metrics_rows.append(row)
    metrics_path = os.path.join(os.getcwd(), "calibration_metrics.csv")
    pd.DataFrame(metrics_rows).set_index("variable").to_csv(metrics_path)
    print(f"Saved evaluation metrics (RMSE/NSE/KGE/R2, initial vs. calibrated) to {metrics_path}")


if __name__ == "__main__":
    main()
