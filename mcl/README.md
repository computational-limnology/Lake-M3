# mcl/: neural closure for the eddy diffusivity

MCL (machine-learning closure) corrects the process-based eddy diffusivity kz of
Lake-M3 with a small LSTM. The network runs inside the differentiable JAX model
(`full_step_mcl()` in `src/jax_lakeModel_functions.py`, a copy of `full_step()`
with a kz hook), and is trained end-to-end through the hourly simulation against
temperature observations. The result is a hybrid model: process-based physics
plus a learned, bounded kz correction.

The scripts add `../src` to the import path themselves and can be run from the
repository root.

## Scripts

| Script | Purpose | Main output |
|---|---|---|
| `train_M3_mcl_jax.py` | train the LSTM kz correction | `mcl/mcl_nn_params_<lake>.pkl` (weights), `mcl/mcl_result_<lake>.npz` (baseline vs hybrid fields) |
| `run_M3_mcl_jax.py` | run the hybrid model with trained weights (no observations needed) | `<lake>/res_lake1_mcl_hybrid.npz` |
| `plot_mcl_kz.py` | process vs corrected kz, temperature fit per depth, correction coefficients | PNG figures + `*_depth_metrics.csv` |

## Workflow

```
# 1. train: the simulation starts at run_config.csv's start_time; only the loss is
#    restricted to the training window, the test window is scored for early stopping
python mcl/train_M3_mcl_jax.py Ravn --temp-obs profiles \
    --train-start 2020-01-01 --train-end 2022-12-31 \
    --test-start 2024-01-01 --test-end 2024-12-31

# 2. run the trained hybrid model
python mcl/run_M3_mcl_jax.py Ravn --nn-params mcl_nn_params.pkl

# 3. plot
python mcl/plot_mcl_kz.py mcl/mcl_result_Ravn.npz          # training result
python mcl/plot_mcl_kz.py Ravn/res_lake1_mcl_hybrid.npz    # hybrid run
```

For a quick test, add `--steps N` (first N hours only) and `--iters 2`, with
train/test dates inside that period.

Choosing the train/test years: the default windows are 2023 (train) and 2024
(test). Ravn's shipped observations are manual profiles only, which exist every
year until 2014 and in even years from 2016, so for Ravn pick years with profiles
(as above). Mendota has buoy data in every year of its run (2016-2024).

Important options of `train_M3_mcl_jax.py` (see its module docstring for all):

- `--temp-obs profiles|hf|all`: which temperature rows to train against.
- `--hidden-size`, `--depth-basis-degree`: network size and depth resolution of the correction.
- `--max-log-correction`, `--max-kz`, `--min-kz`, `--kz-reg`: bounds and regularisation of the correction.
- `--iters`, `--lr`, `--early-stop-patience`, `--test-worsen-patience`: optimisation and stopping.
- `--steps`, `--chunk-steps`: simulated period and truncation length of backpropagation.

## File naming

Trained artefacts live here with the lake folder's name as suffix. A bare file
name given to `--nn-params-out`, `--out` or `--nn-params` resolves to this
folder (`--nn-params mcl_nn_params.pkl` on Ravn means
`mcl/mcl_nn_params_Ravn.pkl`). A path with a folder is used as given, e.g. to
run Ravn-trained weights on Mendota:

```
python mcl/run_M3_mcl_jax.py Mendota --nn-params mcl/mcl_nn_params_Ravn.pkl
```

`mcl_nn_params_Ravn.pkl` is included as example weights for Ravn.

Tests: `pytest tests/test_full_step_mcl.py tests/test_mixing_hook.py`.
