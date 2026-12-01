# Integration of Interpretable Machine Learning and JULES-crop

Companion repository for the paper (Prudente Junior, Fray da Silva, Marin, Sarti).
A multi-output neural-network emulator of JULES-crop combined with interpretability
through the VIVID framework, validated for out-of-sample generalization.

## Study in brief

Daily JULES-crop simulations of off-season (safrinha) rainfed maize for
**14 producing municipalities × 14 growing seasons (2003–2016) = 196 site–season cycles
(23,734 daily records)**. A multi-output neural network (256-128-64) emulates shoot (SDM),
leaf (LDM) and grain (GDM) dry matter from the developmental axis (accumulated thermal time),
daily agroclimatic drivers and soil-water state, plus the production site.

## Structure

- `manuscript/` — revised manuscript (.docx) with figures embedded at 300 dpi and line numbers
- `code/` — reproducible Python pipeline (see `code/PIPELINE.md`)
- `data/` — `JULES_simulacoes_diarias.xlsx` (raw daily JULES-crop output) and `model_data_big.csv` (modelling table)
- `figures/` — final figures (300 dpi)

## Performance

| Validation | SDM R² / RMSE | LDM R² / RMSE | GDM R² / RMSE |
|---|---|---|---|
| Random 75/25 split | 0.91 / 0.48 | 0.86 / 0.34 | 0.85 / 0.66 |
| Leave-one-city-out | 0.76 / 0.77 | 0.61 / 0.58 | 0.66 / 0.99 |
| Leave-one-year-out | 0.77 / 0.74 | 0.66 / 0.55 | 0.66 / 0.98 |
| Leave-one-cycle-out | 0.78 / 0.73 | 0.65 / 0.55 | 0.65 / 0.99 |

(RMSE in t ha⁻¹.) Under blocked cross-validation the emulator generalizes to unseen cities,
years and whole cycles.

## Variable importance (VIVID)

Importance ranking (all outputs): accumulated thermal time ≫ production site > soil-water
availability (soil water content, soil moisture stress factor) > temperature and radiation.
Importance is reported with 95% bootstrap confidence intervals (cycle-block bootstrap) and
visualized with a value-suppressing uncertainty palette (VSUP).

## Reproduce

```bash
cd code
pip install -r requirements.txt
python 01_prep_data.py ../data/JULES_simulacoes_diarias.xlsx   # -> model_data_big.csv
python 02_train.py            # -> weights/, pred_insample.npz, pred_loco.npz, final_metrics.json
python 03a_validate_random_year.py && python 03b_validate_cycle.py
python 04_vivid.py            # -> vivi_*.csv, vivid_out.json
python 05_bootstrap_importance.py   # -> imp_ci.json
python 06_figures.py && python 07_vsup_figure.py   # -> figs/*.png
```
