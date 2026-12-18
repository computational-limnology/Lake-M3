# Lake-M<sup>3</sup> (Minimalistic Metabolism Model)

```
 __       ________   ___   ___   ______             ___ __ __   ______      
/_/\     /_______/\ /___/\/__/\ /_____/\           /__//_//_/\ /_____/\     
\:\ \    \::: _  \ \\::.\ \\ \ \\::::_\/_   _______\::\| \| \ \\:::_:\ \    
 \:\ \    \::(_)  \ \\:: \/_) \ \\:\/___/\ /______/\\:.      \ \  /_\:\ \   
  \:\ \____\:: __  \ \\:. __  ( ( \::___\/_\__::::\/ \:.\-/\  \ \ \::_:\ \  
   \:\/___/\\:.\ \  \ \\: \ )  \ \ \:\____/\          \. \  \  \ \/___\:\ ' 
    \_____\/ \__\/\__\/ \__\/\__\/  \_____\/           \__\/ \__\/\______/  
                                                                  
```
-----

:busts_in_silhouette: Robert Ladwig, Emma Marchisin, Bennett McAfee, Ahmed Elhabashy, Azadeh Yousefi, Cal Buelo, Paul C Hanson

:email: [contact](mailto:rladwig@ecos.au.dk)
:computer: [more info](https://www.robert-ladwig.com/software)

-----
## Overview
Lake-M<sup>3</sup> is based on [LakeModelR](https://github.com/robertladwig/LakeModelR), [LakePIAB](https://github.com/robertladwig/LakePIAB), and [1D-AEMpy](https://github.com/robertladwig/1D-AEMpy), which were all for the most part developed at the University of Wisconsin-Madison to support lake modeling projects with focus on [Ecological Knowledge-Guided Machine Learning](https://eco-kgml.github.io/). The current Lake-M<sup>3</sup> is an on-going collaboration between Aarhus University and the University of Wisconsin-Madison. The model is heavily inspired by [MyLake](https://github.com/biogeochemistry/MyLake_public) and we acknowledge that many process descriptions are based on its source code.

## Modeling philosophy
Lake-M<sup>3</sup> is based on the philosophy to develop a modularized, easy-to-modify (that's why it's completely in Python), vertical 1D aquatic ecosystem with focus on freshwater metabolism. The model simulates water temperature, dissolved oxygen and organic carbon (dissolved and particulate as well as labile and refractory) dynamics using the general equations in the forms of:

$A\frac{\partial T}{\partial t} = \frac{\partial}{\partial z}(AK_z \frac{\partial T}{\partial z}) - \frac{A}{\rho_w c_p}\frac{\partial H(z)}{\partial z} + \frac{\partial A}{\partial z}\frac{H_{geo}}{\rho_w c_p}$

$A\frac{\partial C}{\partial t} + A w\frac{\partial C}{\partial z}- \frac{\partial}{\partial z}(AK_z \frac{\partial C}{\partial z})=  P(C) - D(C)$

$A \frac{\partial u}{\partial t} = \frac{\partial}{\partial z}(A \nu \frac{\partial u}{\partial z}) + A f_v - A \ C_{Db} \ |U| \ \gamma_z \ u $

$A \frac{\partial v}{\partial t} = \frac{\partial}{\partial z}(A \nu \frac{\partial v}{\partial z}) - A f_u - A \ C_{Db} \ |U| \  \gamma_z \ v $

where $T$ is water temperature, $C$ represents a water quality state variable, and $u$ and $v$ are the mean horizontal velocity components. Water temperature and heat transport are simulated using an eddy-diffusion approach in which the turbulent eddy diffusivity coefficients are parameterized based on the gradient Richardson number. To ensure stability, we apply the implicit Crank-Nicolson scheme for the diffusive transport. Production and consumption terms of the water quality dynamics (dissolved oxygen, phytoplankton biomass, nutrients and organic carbon) are simulated using a modified Patankar Runge-Kutta scheme to ensure mass conservation and to prevent unrealistic negative values. Convective wind mixing is parameterized based on an integral energy approach. Further, the model projects growth and decay of ice and snow, as well as coupled feedback loops between organic matter and water clarity.

<a href="url"><img src="lakemodel_all.png" width=60% height=60% ></a>

## Modules
Lake-M<sup>3</sup> features a modularized structure consisting of eleven modularized process descriptions that account for carbon loadings, heat fluxes, ice and snow formation, wind-induced mixing, turbulent diffusion, settling of particulate matter, convection, atmospheric exchange of oxygen, oxygen consumption at the sediment, biogeochemical production and consumption, and momentum, respectively. All modules are run in a fixed order every time step. These can be easily modified to test alternative hypotheses and mechanisms.


## Differentiable version (JAX)
The model is implemented twice:

- (legacy version) `src/processBased_lakeModel_functions.py`: the original numpy/pandas model (`run_wq_model`), kept as the reference. Its file loaders are also used by the JAX version.
- `src/jax_lakeModel_functions.py`: the same model in [JAX](https://docs.jax.dev). Every hourly step is differentiable, which enables gradient-based calibration and a machine-learned correction of the eddy diffusivity (MCL, see below).

## Installation
Python 3.10–3.12. Create a virtual environment with the pinned dependencies:

```
./setup_env.sh                 # creates .venv and installs requirements.txt
source .venv/bin/activate
```

or manually: `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`. For GPU, install the matching `jax[cuda12]` build instead of the plain `jaxlib` (see the JAX installation guide). A `Dockerfile` is included as well.

Run the tests with `pytest tests` (some tests compile the full model and take a few minutes each on a laptop).

## Repository layout
```
src/                     model and workflows
  jax_lakeModel_functions.py          JAX model
  processBased_lakeModel_functions.py numpy reference model + input loaders
  run_M3_jax.py                       forward run
  calibrate_M3_jax.py                 gradient-based calibration (Adam or Levenberg-Marquardt)
  apply_calibration.py                write calibrated values into model_params.csv
  windows.py, lm_optimizer.py, xla_log_filter.py   windowed (yearly, parallel) calibration
  plot_output.py                      standard plots and fit metrics
  data_tools.py                       observation loading and data-preparation commands
mcl/                     neural closure for the eddy diffusivity (LSTM kz correction)
Ravn/, Mendota/          example lakes (inputs, calibrated parameters)
tests/                   unit and regression tests
```

## Example lakes
Each lake folder holds `run_config.csv` (period, grid, mixing scheme, input file names), `lake_config.csv`, `model_params.csv` (calibrated values), `calibration_result.csv` (the calibration that produced them), `ice_and_snow.csv`, and the forcing and observation files named in `run_config.csv`.

| Lake | Period | Temperature observations | Water-quality observations |
|---|---|---|---|
| Ravn (Denmark, 1.7 km², 32 m) | 1989–2024 | `L0001-HD.csv`: manual profiles | `L0001-WQ.csv`: DO, TP, DOC, kd |
| Mendota (Wisconsin, 39.9 km², 25 m) | 2016–2024 | `observedTemp.txt`: NTL-LTER buoy (hourly) + manual profiles | `ME_obs_depths.csv`: DO, DOC, POC, kd |

Observation files have a `high_frequency` column (1 = buoy, 0 = manual profile). `--temp-obs profiles|hf|all` (temperature) and `--o2-obs profiles|hf|all` (oxygen) select the rows used for calibration and training. Ravn ships with profiles only, so `all` and `profiles` are identical there.

Data sources: Ravn meteorology is ERA5 reanalysis via open-meteo.com (see `Ravn/README.txt`); Mendota temperature and oxygen observations are from the North Temperate Lakes LTER (data package 130 and related packages), meteorology from NLDAS.

## Running the model
All scripts take the lake folder as first argument and are run from the repository root.

```
python src/run_M3_jax.py Ravn                 # full period -> Ravn/res_lake1_jax_full.npz
python src/run_M3_jax.py Ravn --steps 2000    # first 2000 hours only (quick test)
python src/run_M3_jax.py Ravn --temp-only     # temperature only
```

## Calibration
`calibrate_M3_jax.py` fits parameters from `model_params.csv` by gradient descent through the model (log-space Adam with truncated backpropagation, or Levenberg-Marquardt). It writes `calibration_result.csv` and `calibration_metrics.csv` (RMSE, NSE, KGE, R² before and after) into the lake folder.

```
# which parameters matter? (gradient sensitivity only, no optimisation)
python src/calibrate_M3_jax.py Ravn --sensitivity-only

# temperature calibration on yearly windows in parallel, every 4th year held out
python src/calibrate_M3_jax.py Ravn --variables temp --temp-obs profiles \
    --params sw_factor,wind_factor,k_max,seiche_alpha --windows years \
    --devices 8 --single-thread --test-years every:4

# same with Levenberg-Marquardt (also reports parameter uncertainty)
python src/calibrate_M3_jax.py Ravn --variables temp --temp-obs profiles \
    --params wind_factor,k_max,seiche_alpha,sbl_drho --windows years \
    --devices 8 --single-thread --test-years every:4 --optimizer lm --iters 10 --refresh-every 1

# copy the calibrated values into model_params.csv (a backup is written first)
python src/apply_calibration.py Ravn
```

`--variables` accepts `temp`, `o2`, `doc`, `poc`, `kd` (comma-separated). See the module docstring of `calibrate_M3_jax.py` for all options.

## Plotting
```
python src/plot_output.py Ravn                         # reads Ravn/res_lake1_jax_full.npz
python src/plot_output.py Ravn/res_lake1_jax_full.npz
```
Plots modelled temperature, oxygen and carbon against the observations and prints fit metrics.

## Neural closure for the eddy diffusivity (MCL)
`mcl/` trains a small LSTM that corrects the process-based eddy diffusivity kz inside the differentiable model (hybrid model). The network is trained end-to-end through the hourly simulation against temperature observations; see [`mcl/README.md`](mcl/README.md).

```
# train (weights -> mcl/mcl_nn_params_Ravn.pkl, result -> mcl/mcl_result_Ravn.npz)
python mcl/train_M3_mcl_jax.py Ravn --temp-obs profiles \
    --train-start 2020-01-01 --train-end 2022-12-31 --test-start 2024-01-01 --test-end 2024-12-31

# run the hybrid model with trained weights -> Ravn/res_lake1_mcl_hybrid.npz
python mcl/run_M3_mcl_jax.py Ravn --nn-params mcl_nn_params.pkl

# plot process-based vs corrected kz and the temperature fit
python mcl/plot_mcl_kz.py mcl/mcl_result_Ravn.npz
python mcl/plot_mcl_kz.py Ravn/res_lake1_mcl_hybrid.npz
```

## Documentation
- Module docstrings explain the options of every script in detail.

## Using the numpy reference model
```
import sys
sys.path.append('/.../Lake-M3/src')
from processBased_lakeModel_functions import run_wq_model, get_run_config, get_model_params, get_lake_config

res = run_wq_model(...)
```
