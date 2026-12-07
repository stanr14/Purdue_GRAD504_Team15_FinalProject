# Forecasting Hourly Electricity Demand in Grid Regions Experiencing AI Data-Center Growth

CS 50400 (Fall 2026), Group 15 final project.

**Team:** Justin Blankinship, Madhuri Arunachalam, Mudassir Hashmi, Stanley Rajan

## Overview

The project looks at two questions for three PJM transmission zones:

1. **Forecasting:** How accurately can weather and calendar information forecast hourly electricity demand (MW)?
2. **Attribution:** How much of the recent demand growth in data-center-heavy zones is *not* explained by weather, calendar, and normal trends? The data-center zones are **Dominion (DOM)**, which covers Northern Virginia, and **AEP (AEP)**, which covers Ohio and northern Indiana. They are compared with a control zone that has little data-center growth, **PECO (PE)**, which covers Philadelphia.

The models are:
- **Gradient-boosted trees** (`HistGradientBoostingRegressor`), with a Ridge and seasonal-naive baseline
- **MLP** (attribution, Variant A)
- **Temporal Fusion Transformer (TFT)** in TensorFlow/Keras, tuned with Optuna (forecasting, Variant B)

Two model variants are used:
- **Variant A** uses only weather and calendar inputs. It serves as a counterfactual for attribution.
- **Variant B** also uses demand lags and a time trend. It is used for forecasting.

Evaluation uses rolling-origin folds that test on 2021 through 2025. The attribution part uses difference-in-differences against PE, a week-block bootstrap, an overnight-vs-daytime comparison, and placebo checks.

## Repository contents

| File | Description |
|---|---|
| `fall_2026_grad_50400_group_15_final.py` | The full report (in the opening docstring) and the code (Appendix B). It was exported from the Colab notebook and adapted to run as a plain Python script. |

## Data sources

All data is downloaded automatically on the first run and cached in `data/raw/` as Parquet files.

| Source | Used for | Access |
|---|---|---|
| [EIA-930 Grid Monitor](https://www.eia.gov/electricity/gridmonitor/) six-month subregion files, 2019–2025 | Hourly demand by PJM zone | Public, no key |
| [Open-Meteo Historical Weather API](https://open-meteo.com/) | Hourly weather for each zone | Public, no key |
| [U.S. Census County Business Patterns](https://www.census.gov/programs-surveys/cbp.html), NAICS 518210 | Data-center establishment counts (validation only) | Free API key |

## Setup

Use Python 3.10 or later. TensorFlow may not support the newest Python versions yet. If installing it fails, use Python 3.10–3.12.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows (Git Bash): source .venv/Scripts/activate
pip install numpy pandas requests matplotlib scikit-learn pyarrow tensorflow optuna
```

The script installs `optuna` automatically if it is missing.

### Census API key (optional)

Request a free key at https://api.census.gov/data/key_signup.html, then set it as an environment variable:

```bash
export CENSUS_API_KEY=your_key_here          # bash
# PowerShell: $env:CENSUS_API_KEY="your_key_here"
```

In Colab, add the key as a secret named `CENSUS_API_KEY` instead.

## Running

### As a script

```bash
python fall_2026_grad_50400_group_15_final.py
```

Notes:
- Run the script from the repository root. It creates `data/raw/` and `results/` relative to the current directory.
- Each figure opens in a window, and the script pauses until you close it.
- The first run downloads several years of hourly data. Training the TFT is much faster with a GPU. Expect the full run to take a long time on a CPU.

### In Google Colab

Upload the `.py` file, or open the original notebook linked in the file header. Then run the cells in order.

## Outputs

These files are written to `results/`:

| File | Contents |
|---|---|
| `gbm_variantA_predictions.parquet` | Gradient boosting predictions, Variant A (attribution) |
| `gbm_variantB_predictions.parquet` | Gradient boosting predictions, Variant B (forecasting) |
| `gbm_tuning_log.csv`, `gbm_forecast_scores.csv` | Gradient boosting tuning log and accuracy by zone and year |
| `mlp_variantA_predictions.parquet` | MLP counterfactual predictions |
| `tft_variantB_predictions.parquet` | TFT forecasts |
| `tft_tuning_log.csv`, `tft_forecast_scores.csv` | TFT run log and accuracy by zone and year |

Summary tables are printed to the console. They include MAPE by zone and year, residuals, DiD estimates, success-criteria gates, and placebo checks.

## Report

The opening docstring of the `.py` file holds the full written report. It covers the problem statement, data evaluation, evaluation and modeling proposals, peer-review integration, results (Section 11), a codebook (Appendix A), and the AI usage statement (Appendix C).
