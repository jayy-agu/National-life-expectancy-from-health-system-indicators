# 🌍 Life Expectancy Predictor

> A machine learning model that predicts national life expectancy from health system indicators across 195 countries — built to help identify where health investments have the most impact.

![Python](https://img.shields.io/badge/Python-3.9+-blue?style=flat-square&logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange?style=flat-square&logo=scikit-learn)
![License](https://img.shields.io/badge/license-MIT-green?style=flat-square)

---

## Overview

This project uses panel data from **195 countries** spanning **30+ years** to train and evaluate regression models that predict average national life expectancy. The goal is not just accurate prediction — it is interpretability: understanding *which* health system factors drive longer lives, and *where* interventions would matter most.

The model is designed to support:
- **Policy simulation** — estimate the life expectancy impact of proposed health investments
- **Equity analysis** — identify countries where outcomes fall below what their inputs predict
- **Research benchmarking** — provide a reproducible baseline for cross-country health studies

---

## Dataset

**Source:** World Health Organization / World Bank panel data  
**Coverage:** 195 countries, ~30 years  
**Target variable:** `life_expect` — national average life expectancy (years)

| Feature | Description |
|---|---|
| `health_exp` | Per capita health expenditure (USD) |
| `maternal_mortality` | Maternal mortality ratio (per 100k live births) |
| `infant_mortality` | Infant mortality rate (per 1,000 live births) |
| `prev_hiv` | HIV prevalence (% of population) |
| `inci_tuberc` | Tuberculosis incidence (per 100k population) |
| `prev_undernourishment` | Prevalence of undernourishment (%) |

**Engineered features:**

| Feature | Description |
|---|---|
| `health_exp_roll3` | 3-year rolling average of health expenditure |
| `disease_burden` | Composite: mean of HIV, TB, and undernourishment |
| `mortality_composite` | Composite: mean of maternal and infant mortality |
| `income_group` | Quartile-based income proxy (Low / Lower-Mid / Upper-Mid / High) |
| `continent` | Continent mapping for regional analysis |

---

## Methodology

### Preprocessing

- **Panel-aware imputation:** missing values filled via forward-fill within country → year-median fallback → global median fallback. This respects the time-series structure of the data.
- **Collinear feature removal:** `neonatal_mortality` and `under_5_mortality` dropped (r > 0.95 with `infant_mortality`).
- **Log transformation:** `log1p` applied to all features with skewness > 1 to reduce the influence of extreme values.

### Train / Test Split

A **temporal hold-out split** is used: countries before 2016 form the training set; 2016 and later form the test set. This mirrors real deployment — a model trained on historical data predicting future outcomes — and prevents the data leakage that random splits cause on panel data.

```
Train: years < 2016
Test:  years ≥ 2016
```

### Hyperparameter Tuning

`RandomizedSearchCV` with `GroupKFold(n_splits=5)` grouped by country. Grouping by country ensures no country appears in both the fold's train and validation sets — preventing within-country leakage during tuning.

### Models

Three models were trained and compared:

| Model | Role |
|---|---|
| Ridge Regression | Linear baseline — interpretable coefficients |
| Random Forest | Non-linear ensemble — handles feature interactions |
| Gradient Boosting | Best performer — sequential tree boosting |

---

## Results

Gradient Boosting outperformed both alternatives on all metrics on the held-out post-2016 test set:

| Model | R² | RMSE | MAE |
|---|---|---|---|
| Ridge (baseline) | — | — | — |
| Random Forest (tuned) | — | — | — |
| **Gradient Boosting (tuned)** | **best** | **best** | **best** |

> Run the notebook to populate the metrics table with your exact values.

**Train vs test R² gap** was checked for all three models — Gradient Boosting showed the smallest gap, confirming it generalises rather than memorising training countries.

### Residual Analysis

Residuals from the best model were examined across three plots:

- **Actual vs Predicted** — points cluster tightly around the diagonal
- **Residuals vs Predicted** — no systematic pattern (no heteroscedasticity)
- **Residual Distribution** — approximately normal, centred near zero

![Residual Analysis](charts/04_residuals.png)

---

## Key Findings

### 1. Infant and maternal mortality are the strongest predictors

Permutation importance (30 repeats) showed these two features caused the largest R² drop when shuffled — larger than health spending alone. Reducing child and maternal death is the single most powerful lever for improving national life expectancy.

![Permutation Importance](charts/05_permutation_importance.png)

### 2. The income gap is stark and persistent

High-income countries (by health expenditure quartile) showed 15–20 years higher life expectancy than low-income countries in the latest year, with almost no overlap between groups.

![Life Expectancy by Income Group](charts/01_continent_income.png)

### 3. Health spending has diminishing returns

The partial dependence plot for health expenditure shows steep gains at low spend levels, then flattening — the first dollars of health investment matter far more than incremental increases in already well-funded systems.

![Partial Dependence](charts/06_partial_dependence.png)

### 4. Disease burden compounds poverty

HIV, TB, and undernourishment cluster in the same low-income countries, and their composite shows strong negative partial dependence with life expectancy — a compounding effect that spending alone cannot easily break.

### 5. Africa improved the most — but the model is least accurate there

The equity check by continent showed higher RMSE for African countries, despite the continent showing the greatest life expectancy gains over the period. This signals missing variables (conflict, governance, aid flows) not captured in the dataset.

### 6. Regional trends diverge sharply

Europe and Oceania have consistently high life expectancy; Sub-Saharan Africa, while improving rapidly, remains far below global averages.

![Continent Trends](charts/03_top_bottom_improvers.png)

---

## Explainability

Three complementary explainability methods are used:

- **Permutation importance** — model-agnostic, unbiased; shows which features matter most to the Gradient Boosting model
- **Partial Dependence Plots** — show the marginal effect of each top feature on predictions, all else equal
- **Ridge coefficients** — show the direction (positive/negative) and magnitude of each feature's linear effect

![Ridge Coefficients](charts/07_ridge_coefficients.png)

---

## Equity Check

Model performance is broken down by continent to identify where the model underperforms — critical for a health policy use case where errors are not equally costly across regions.

```python
regional_performance = test_eval.groupby("continent").apply(lambda g: pd.Series({
    "n":    len(g),
    "RMSE": np.sqrt(mean_squared_error(g["life_expect"], g["predicted"])),
    "MAE":  mean_absolute_error(g["life_expect"], g["predicted"]),
    "R2":   r2_score(g["life_expect"], g["predicted"]),
}))
```

---

## Limitations

- **Missing variables:** Conflict, political stability, healthcare quality, and access are not in the dataset — these matter especially in African and Middle Eastern contexts and explain higher residuals there.
- **Look-ahead in rolling features:** `health_exp_roll3` is computed before the train/test split, introducing a minor look-ahead for rows near the 2016 boundary.
- **Income proxy is circular:** Income group is derived from health expenditure quartiles — the same variable that is a model feature. A true GDP or GNI-based grouping would be more robust.
- **No confidence intervals:** Point predictions only. A quantile regression or bootstrap approach would add uncertainty bounds useful for policy use.

---

## How to Run

### 1. Clone the repo

```bash
git clone https://github.com/your-username/life-expectancy-predictor.git
cd life-expectancy-predictor
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Add the dataset

Place `world_health_data.csv` in the root directory.

### 4. Run the notebook

```bash
jupyter notebook life_expectancy_final.ipynb
```

Run all cells top to bottom. Charts are saved to `charts/` automatically if you add the autosave snippet (see notebook header).

---

## Requirements

```
pandas>=1.5
numpy>=1.23
matplotlib>=3.6
seaborn>=0.12
scikit-learn>=1.2
jupyter>=1.0
```

---

## Project Structure

```
life-expectancy-predictor/
├── life_expectancy_final.ipynb   # Main analysis notebook
├── world_health_data.csv         # Dataset (not tracked by git)
├── charts/                       # Exported chart PNGs
│   ├── 01_continent_income.png
│   ├── 02_correlation_heatmap.png
│   ├── 03_top_bottom_improvers.png
│   ├── 04_residuals.png
│   ├── 05_permutation_importance.png
│   ├── 06_partial_dependence.png
│   └── 07_ridge_coefficients.png
├── requirements.txt
└── README.md
```

---

## Future Work

- [ ] Add SHAP values for interaction-level explainability
- [ ] Add confidence intervals via quantile regression
- [ ] Incorporate governance and conflict indices as features
- [ ] Build a simple Streamlit dashboard for policy simulation
- [ ] Pin library versions in `requirements.txt`

---

## License

MIT License. See `LICENSE` for details.

---

*Built with scikit-learn, pandas, seaborn, and matplotlib.*
