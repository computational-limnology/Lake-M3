"""
Driver for the JAX lake model: runs
`full_step` (or, with `--temp-only`, the lighter `temperature_step`) from
`jax_lakeModel_functions.py` in a `lax.scan` (the numpy reference
implementation is `run_wq_model` in `processBased_lakeModel_functions.py`). This re-implements the same scan `run_full_model()`/
`run_temperature_model()` wrap (same per-step physics, same state), chunked
here instead of a single call -- see `run_with_progress()` below for why.

Data loading (bathymetry, meteorology, lake/model/run config, initial
profiles, phosphorus/carbon boundary data) reuses the *unchanged*
numpy/pandas loader functions from `processBased_lakeModel_functions.py`
-- those only run once before the time loop and are not part of the
differentiable hot path, so there is no benefit to porting them.

This script lives in `src/`, next to `processBased_lakeModel_functions.py`
and `jax_lakeModel_functions.py`, and imports them directly (Python puts a
script's own directory on `sys.path` automatically):

    python src/run_M3_jax.py /path/to/Ravn [--steps N] [--temp-only]

`--steps N` truncates the run to the first N forcing steps (handy for
quick validation runs); omit it to run the full config-specified period.
`--temp-only` runs just the Phase-1 thermal engine (temperature held
`kd_light` constant, no O2/DOC/POC state) instead of the full model.

Progress reporting: before the run starts, this prints the simulated date
range and the number of vertical grid cells (`nx`). While it runs, a tqdm
progress bar tracks completed hourly steps. Getting a live-updating bar out
of a `jax.jit`-compiled `lax.scan` isn't possible directly -- the whole scan
executes as one opaque compiled call, with no way back out to Python until
it's completely done -- so the run is split into fixed-size chunks
(`--chunk-steps`, default `DEFAULT_CHUNK_STEPS` below), each one its own
`lax.scan` wrapped in a single `jax.jit` function that's compiled once (two
compiles at most: one for the common chunk size, one for a shorter final
chunk) and reused across chunks via an ordinary Python `for` loop, blocking
on each chunk's result before advancing the bar -- so the bar reflects
actual completed compute, not just queued-but-not-yet-run dispatch (`jax.jit`
dispatches asynchronously). This is the same chunking idea
`calibrate_M3_jax.py` uses for truncated backprop (see its module
docstring), just without the gradient-truncation machinery, since this
script never differentiates through the simulation.
"""
import argparse
import os
import time
from copy import deepcopy

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from tqdm import tqdm

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax import lax

from processBased_lakeModel_functions import (
    get_hypsography, provide_meteorology, initial_profile, wq_initial_profile,
    provide_phosphorus, provide_carbon, get_lake_config, get_model_params, get_run_config,
    get_ice_and_snow, get_num_data_columns,
)
from jax_lakeModel_functions import (
    hypsography_layers,
    make_initial_state, make_initial_state_full, temperature_step, full_step,
    default_params, default_geometry_wq,
)

DEFAULT_CHUNK_STEPS = 200


def build_forcing_series(daily_meteo, times):
    """Reproduce exactly the `interp1d(..., kind='linear')` calls used in
    `run_wq_model()` (lines ~4259-4279 of processBased_lakeModel_functions.py)
    so the forcing seen by the JAX model matches the numpy model bit-for-bit.

    Wind speed is the unscaled meteo wind: the only wind multiplier is
    model_params.csv's `wind_factor`, applied inside `full_step`
    (`Uw_eff = forcing["Uw"] * params["wind_factor"]`). This function used to
    take lake_config.csv's WindSpeed and multiply by it a second time (on top
    of provide_meteorology()), so the effective wind was WindSpeed^2 *
    wind_factor; lake_config's WindSpeed has been removed (2026-10-29)."""

    def interp(col, factor=1.0):
        vals = daily_meteo[col].values * factor
        fillvals = tuple(vals[[0, -1]])
        f = interp1d(daily_meteo.dt.values, vals, kind="linear", fill_value=fillvals, bounds_error=False)
        return jnp.asarray(f(times))

    return dict(
        Jsw=interp("Shortwave_Radiation_Downwelling_wattPerMeterSquared"),
        Jlw=interp("Longwave_Radiation_Downwelling_wattPerMeterSquared"),
        Tair=interp("Air_Temperature_celsius"),
        ea=interp("ea"),
        Uw=interp("Ten_Meter_Elevation_Wind_Speed_meterPerSecond"),
        CC=interp("Cloud_Cover"),
        Pa=interp("Surface_Level_Barometric_Pressure_pascal"),
        RH=interp("Relative_Humidity_percent"),
        PP=interp("Precipitation_millimeterPerDay"),
        # Wind direction (degrees) for decomposing wind-stress forcing into
        # uvel/vvel components -- see provide_meteorology()'s module-level
        # comment for the fallback used when a lake's meteo file has no
        # direction column. Plain linear interpolation (like every other
        # column here), not circular -- a step that wraps 359->1 deg will
        # briefly interpolate through ~180 deg; acceptable for hourly data
        # and consistent with this feature's overall approximate nature.
        WindDir=interp("WindDir"),
    )


def add_wq_forcing_series(forcing, phosphorus_data, carbon_data, times):
    """TP and carbon-load forcing, matching `run_wq_model`'s own
    `interp1d` calls exactly (line ~4280-4286) -- note `carbon` uses
    `fill_value="extrapolate"`, unlike every other series above."""
    TP_fillvals = tuple(phosphorus_data.tp.values[[0, -1]])
    TP = interp1d(phosphorus_data.dt.values, phosphorus_data.tp.values, kind="linear",
                   fill_value=TP_fillvals, bounds_error=False)
    carbon = interp1d(carbon_data["dt"].values, carbon_data["hourly_carbon"].values, kind="linear",
                       fill_value="extrapolate", bounds_error=False)
    forcing = dict(forcing)
    forcing["TP"] = jnp.asarray(TP(times))
    forcing["carbon"] = jnp.asarray(carbon(times))
    return forcing


def _make_chunk_bounds(n_steps, chunk_steps):
    """[(start, end), ...] covering [0, n_steps) in steps of at most
    `chunk_steps` (the last chunk may be shorter). Same idea as
    `calibrate_M3_jax.py`'s `make_chunk_bounds`, duplicated here rather
    than imported since that module pulls in optax/data_tools for
    calibration-only needs this script has no reason to depend on."""
    bounds = []
    start = 0
    while start < n_steps:
        end = min(start + chunk_steps, n_steps)
        bounds.append((start, end))
        start = end
    return bounds


def run_with_progress(step_fn, state0, forcing_series, geometry, params, output_fields, chunk_steps, desc):
    """Run `state0` forward through every step of `forcing_series` by
    repeatedly calling `step_fn(state, forcing_t, geometry, params) ->
    new_state`, `chunk_steps` steps at a time, with a tqdm bar tracking
    completed steps -- see the module docstring for why chunking is what
    makes a live progress bar possible at all here. Returns
    `(final_state, per_step)` where `per_step` is a dict of numpy arrays
    (one per name in `output_fields`, each shape (n_steps, nx)), matching
    what `run_temperature_model()`/`run_full_model()` used to return
    directly from a single unchunked `lax.scan`."""
    n_steps = next(iter(forcing_series.values())).shape[0]
    bounds = _make_chunk_bounds(n_steps, chunk_steps)

    @jax.jit
    def run_chunk(state, forcing_chunk):
        def body(s, forcing_t):
            # step_fn returns either the new state, or (new_state, diag) where
            # `diag` holds per-step diagnostics that aren't model state (e.g.
            # kd_light); output_fields may name fields from either.
            res = step_fn(s, forcing_t, geometry, params)
            new_s, diag = res if isinstance(res, tuple) else (res, {})
            outputs = {name: (diag[name] if name in diag else new_s[name]) for name in output_fields}
            return new_s, outputs

        return lax.scan(body, state, forcing_chunk)

    state = state0
    collected = {name: [] for name in output_fields}
    with tqdm(total=n_steps, desc=desc, unit="step") as bar:
        for start, end in bounds:
            forcing_chunk = jax.tree_util.tree_map(lambda v: v[start:end], forcing_series)
            state, outputs = run_chunk(state, forcing_chunk)
            jax.block_until_ready(outputs)  # pace the bar on real compute, not just async dispatch
            for name in output_fields:
                collected[name].append(np.asarray(outputs[name]))
            bar.update(end - start)

    per_step = {name: np.concatenate(collected[name], axis=0) for name in output_fields}
    return state, per_step


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir", nargs="?", default=".")
    parser.add_argument("--steps", type=int, default=None, help="truncate to first N forcing steps")
    parser.add_argument("--temp-only", action="store_true", help="run only the Phase-1 thermal engine")
    parser.add_argument("--chunk-steps", type=int, default=DEFAULT_CHUNK_STEPS,
                         help=f"steps per progress-bar update (default {DEFAULT_CHUNK_STEPS}); purely a "
                              "progress-reporting/compile-granularity knob -- the simulated trajectory "
                              "is identical regardless of this value (see module docstring)")
    args = parser.parse_args()

    os.chdir(args.data_dir)

    num_lakes = get_num_data_columns("./lake_config.csv", "Zmax")
    lake_num = 1

    lake_config = get_lake_config("./lake_config.csv", lake_num)
    model_params = get_model_params("./model_params.csv", lake_num)
    run_config = get_run_config("./run_config.csv", lake_num)
    ice_and_snow = get_ice_and_snow("./ice_and_snow.csv", lake_num)

    # wind: only model_params.csv wind_factor scales wind (applied in full_step / run_wq_model);
    # lake_config.csv no longer has a WindSpeed multiplier.
    windfactor = 1.0  # meteo wind used unscaled by provide_meteorology()
    nx = int(run_config["nx"])
    dt = float(run_config["dt"])
    dx = float(run_config["dx"])

    area, depth, volume, hypso_weight, area_face = hypsography_layers(
        hypsofile=run_config["hypso_ini_file"], dx=dx, nx=nx, outflow_depth=float(lake_config["outflow_depth"])
    )

    desired_start = pd.Timestamp(run_config["start_time"])
    desired_end = pd.Timestamp(run_config["end_time"])
    startingDate = desired_start
    n_days = (desired_end - desired_start).days + (desired_end - desired_start).seconds / 86400
    hydrodynamic_timestep = 24 * dt
    total_runtime = n_days * hydrodynamic_timestep / dt
    endTime = 1 + total_runtime
    times_dt = pd.date_range(startingDate, desired_end, freq="h")
    n_steps = len(times_dt)

    meteo_all = provide_meteorology(
        meteofile=run_config["meteo_ini_file"], windfactor=windfactor, lat=lake_config["Latitude"],
        lon=lake_config["Longitude"], elev=lake_config["Elevation"], startDate=startingDate,
    )
    u_ini = initial_profile(initfile=run_config["u_ini_file"], nx=nx, dx=dx, depth=depth, startDate=startingDate)

    step_times = np.arange(1, n_steps * dt, dt)
    if args.steps is not None:
        step_times = step_times[: args.steps]

    simulated_end = startingDate + pd.Timedelta(seconds=float(step_times[-1]))
    lake_name = str(lake_config.name) if lake_config.name is not None else None
    print(
        f"Simulating {lake_name + ' ' if lake_name else ''}"
        f"from {startingDate:%Y-%m-%d %H:%M} to {simulated_end:%Y-%m-%d %H:%M} "
        f"({len(step_times)} hourly steps, nx={nx} vertical grid cells)"
    )

    forcing = build_forcing_series(meteo_all, step_times)

    geometry = dict(
        area=jnp.asarray(area), depth=jnp.asarray(depth), volume=jnp.asarray(volume),
        dx=dx, dt=dt, latitude=float(lake_config["Latitude"]),
    )
    params = default_params(
        model_params, ice_and_snow,
        diffusion_method=str(run_config.get("diffusion_method", "hendersonSellers")),
        sbl_from_mld=float(run_config.get("sbl_from_mld", 1)),
    )

    def _to_bool(x):
        # get_ice_and_snow() leaves non-numeric cells (e.g. "FALSE") as raw
        # strings, so a plain bool(x) would treat "FALSE" as truthy -- parse
        # the intended meaning explicitly instead.
        if isinstance(x, str):
            return x.strip().lower() in ("true", "1", "yes")
        return bool(x)

    ice_state = dict(
        ice=_to_bool(ice_and_snow["ice"]), Hi=ice_and_snow["Hi"], Hs=ice_and_snow["Hs"],
        Hsi=ice_and_snow["Hsi"], iceT=ice_and_snow["iceT"], rho_snow=ice_and_snow["rho_snow"],
    )

    u0 = jnp.asarray(deepcopy(u_ini), dtype=jnp.float64)

    if args.temp_only:
        state0 = make_initial_state(u0, nx, **ice_state)

        t0 = time.time()
        final_state, per_step = run_with_progress(
            temperature_step, state0, forcing, geometry, params, ["u", "uvel", "vvel", "E_seiche"], args.chunk_steps,
            desc="Thermal engine",
        )
        t1 = time.time()
        print(f"Done in {t1 - t0:.2f} s ({(t1 - t0) / len(step_times) * 1000:.3f} ms/step)")

        out_path = os.path.join(os.getcwd(), "res_lake1_jax_temp.npz")
        np.savez(
            out_path, temp=per_step["u"], uvel=per_step["uvel"], vvel=per_step["vvel"], E_seiche=per_step["E_seiche"],
            times=step_times, depth=np.asarray(depth), start_time=np.array(str(desired_start)),
        )
        print(f"Saved temperature output to {out_path}")
        return

    # --- full model: temperature + water quality (O2, DOCr/DOCl, POCr/POCl) ---
    wq_ini = wq_initial_profile(
        initfile=run_config["wq_ini_file"], nx=nx, dx=dx, depth=depth, volume=volume, startDate=startingDate,
    )
    tp_boundary = provide_phosphorus(
        tpfile=run_config["tp_ini_file"], startingDate=startingDate, startTime=1,
    )
    carbon_data = provide_carbon(
        ocloadfile=run_config["oc_load_file"], startingDate=startingDate, startTime=1,
    )
    carbon_data = carbon_data.dropna(subset=["oc"])

    forcing = add_wq_forcing_series(forcing, tp_boundary, carbon_data, step_times)

    mean_depth = float(np.sum(volume) / area_face[0])
    hydro_res_time_hr = float(model_params["hydro_res_time"]) * 8760
    geometry = default_geometry_wq(
        area=area, area_face=area_face, depth=depth, volume=volume, dx=dx, dt=dt, latitude=float(lake_config["Latitude"]),
        altitude=float(lake_config["Elevation"]), hypso_weight=hypso_weight, mean_depth=mean_depth,
        hydro_res_time_hr=hydro_res_time_hr,
    )

    o2_0 = jnp.asarray(deepcopy(wq_ini[0]), dtype=jnp.float64)
    docr_0 = jnp.asarray(deepcopy(wq_ini[1]) * 0.75, dtype=jnp.float64)
    docl_0 = jnp.asarray(deepcopy(wq_ini[1]) * 0.25, dtype=jnp.float64)
    pocr_0 = jnp.asarray(0.5 * volume, dtype=jnp.float64)
    pocl_0 = jnp.asarray(0.5 * volume, dtype=jnp.float64)

    state0 = make_initial_state_full(u0, o2_0, docr_0, docl_0, pocr_0, pocl_0, nx, **ice_state)

    # full_step() returns (new_state, diagnostics); run_with_progress()'s
    # step_fn contract (shared with temperature_step(), which returns just
    # new_state) only wants the state.
    def full_step_fn(state, forcing_t, geometry, params):
        new_state, diag = full_step(state, forcing_t, geometry, params)
        # kd_light: the model's light extinction coefficient [1/m] this step,
        # saved so plot_output.py can compare it against measured kd.
        return new_state, {"kd_light": diag["kd_light"]}

    t0 = time.time()
    final_state, per_step = run_with_progress(
        full_step_fn, state0, forcing, geometry, params,
        ["u", "o2", "docr", "docl", "pocr", "pocl", "sedc", "uvel", "vvel", "E_seiche", "kd_light"], args.chunk_steps,
        desc="Lake model",
    )
    t1 = time.time()
    print(f"Done in {t1 - t0:.2f} s ({(t1 - t0) / len(step_times) * 1000:.3f} ms/step)")

    out_path = os.path.join(os.getcwd(), "res_lake1_jax_full.npz")
    np.savez(
        out_path,
        temp=per_step["u"], o2=per_step["o2"], docr=per_step["docr"],
        docl=per_step["docl"], pocr=per_step["pocr"], pocl=per_step["pocl"], sedc=per_step["sedc"],
        uvel=per_step["uvel"], vvel=per_step["vvel"], E_seiche=per_step["E_seiche"],
        kd_light=per_step["kd_light"], start_time=np.array(str(desired_start)),
        times=step_times, depth=np.asarray(depth), volume=np.asarray(volume),
    )
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()
