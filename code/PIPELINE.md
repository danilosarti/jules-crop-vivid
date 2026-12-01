# Reproducible pipeline (Python)

Run the scripts from inside `code/`, in order. Step 01 writes `model_data_big.csv`;
the later steps read it (and `weights/`) from the working directory and write figures to `figs/`.

| Step | Script | Output |
|---|---|---|
| 1 | `01_prep_data.py <path to JULES_simulacoes_diarias.xlsx>` | `model_data_big.csv` (196 cycles, thermal time + drivers + soil water + responses) |
| 2 | `02_train.py` | `weights/` (net weights + scalers), `pred_insample.npz`, `pred_loco.npz`, `final_metrics.json` |
| 3a | `03a_validate_random_year.py` | `validate2.json` (random 75/25 split + leave-one-year-out) |
| 3b | `03b_validate_cycle.py` | `cycle_cv.json` (leave-one-cycle-out, whole cycles held out) |
| 4 | `04_vivid.py` | `vivi_*.csv`, `vivid_out.json` (permutation importance + partial-dependence interactions, original-variable level) |
| 5 | `05_bootstrap_importance.py` | `imp_ci.json` (cycle-block bootstrap 95% CIs on importance) |
| 6 | `06_figures.py` | `figs/Fig2_obs_pred_LOCO.png`, heatmaps, networks (300 dpi, common scales) |
| 7 | `07_vsup_figure.py` | `figs/Fig9_VSUP_importance.png` (value-suppressing uncertainty palette) |

## Model and predictors

- Architecture: 256-128-64 ReLU, linear multi-output head, dropout, Adam, standardized I/O. Seeds fixed (train 123, VIVID 7).
- Predictors: accumulated thermal time (∑GDD, base 8 °C), Tmean, Tmax, Tmin, solar radiation, precipitation, soil water content, soil moisture stress factor, and the production site (categorical, grouped feature in VIVID).
- Cultivar and water regime are constant in this ensemble (single calibrated hybrid, rainfed) and are not predictors.

## Validation

- **Random 75/25 split** — in-distribution accuracy.
- **Leave-one-city-out** — each municipality held out entirely (site not used as predictor); transfer to a new location.
- **Leave-one-year-out** — each season held out entirely.
- **Leave-one-cycle-out** — grouped cross-validation over the 196 site–season cycles; no day of a tested cycle appears in training.

## Uncertainty

Variable-importance uncertainty is estimated by a cycle-block bootstrap (resampling the 196 cycles
with replacement, 150 replicates), reported as 95% confidence intervals and rendered with a VSUP.

## Note on VIVID

`04_vivid.py` reimplements the VIVID measures (permutation importance + partial-dependence
interactions) in Python. They agree with the R `vivid` package (v0.3.0) to r = 0.97–0.998 on the
same network; the paper's figures use this Python implementation.
