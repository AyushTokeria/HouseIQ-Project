# HouseIQ — Housing Price Prediction with scikit-learn

A Python project comparing three regression models across three housing datasets. Built to get hands-on intuition for how model choice and dataset shape interact — not just to hit a good R² score.

---

## What this is

Three sub-projects, each training Linear Regression, Ridge, and Random Forest on a different dataset:

| Sub-project | Dataset | Rows | Features | Best model | Best R² |
|---|---|---|---|---|---|
| HouseIQ_Ames | Ames Housing (Iowa) | 1,460 | 80 (≈290 after one-hot) | Linear Regression | 0.9063 |
| HouseIQ_Cali | California Housing | 20,640 | 8 numeric | Random Forest | 0.8325 |
| Expanded_HouseIQ_Ames_x_Cali | Combined Ames + California | 22,100 | 4 aligned features | Random Forest | 0.2565 |

The California and combined sub-projects came later, once Ames was working. Each one changes something on purpose — more rows, fewer features, a different feature type mix — so it's easier to see what actually moved the needle.

---

## Stack

- Python 3.14
- NumPy, pandas, scikit-learn, matplotlib

No deep learning, no gradient boosting. The goal was to push classical regression as far as it goes first.

---

## Repo layout

```
HouseIQ-Project/
├── README.md
├── saleprice_distribution.png
├── feature_correlation.png
│
├── HouseIQ_Ames/
│   ├── comparison.py
│   ├── lin_reg_model/lin_reg_model.py
│   ├── ridge_model/ridge_model.py
│   ├── random_forest_model/random_forest_model.py
│   └── data/
│       ├── eda.py
│       ├── real_data/save_raw_data.py
│       └── data_scope/
│           ├── plot_generation.py
│           └── combined_visualisation.py
│
├── HouseIQ_Cali/
│   ├── comparison.py
│   ├── lin_reg_model/lin_reg_model.py
│   ├── ridge_model/ridge_model.py
│   └── random_forest_model/random_forest_model.py
│
└── Expanded_HouseIQ_Ames_x_Cali/
    ├── data_prep.py
    ├── comparison.py
    ├── lin_reg_model/lin_reg_model.py
    ├── ridge_model/ridge_model.py
    └── random_forest_model/random_forest_model.py
```

Every model script is self-contained — it loads, cleans, trains, and evaluates without importing from the others. That's intentional; each one is readable top-to-bottom as a standalone example.

---

## Setup

```bash
git clone https://github.com/AyushTokeria/HouseIQ-Project.git
cd HouseIQ-Project
pip install numpy pandas scikit-learn matplotlib

python HouseIQ_Ames/comparison.py
python HouseIQ_Cali/comparison.py
python Expanded_HouseIQ_Ames_x_Cali/comparison.py
```

scikit-learn downloads the datasets automatically on first run.

---

## The datasets

**Ames Housing** (fetch_openml, 1,460 rows, 80 features) is wide and shallow — lots of features, not many rows. It has a mix of numeric and categorical columns, 19 of which have missing values. Most of those aren't truly missing; they mean "no pool" or "no garage." The cleaning step fills categoricals with `"None"` and numerics with `0`, with `LotFrontage` filled per-neighborhood rather than with the global median.

Note: Ames replaced Boston Housing in modern scikit-learn because Boston contained a feature explicitly tied to racial neighborhood demographics, which is both ethically wrong and statistically a bad proxy variable.

**California Housing** (fetch_california_housing, 20,640 rows, 8 features) is the opposite — lots of rows, all numeric, nothing missing. `Latitude` and `Longitude` carry a strong nonlinear signal, which ends up being the main story for why models behave differently here.

**Combined dataset** was built by aligning the four features that exist in both: `rooms`, `bedrooms`, `house_age`, and a binary `location` flag (0 = Ames, 1 = California). California has no square footage column, so `AveRooms` is used as a rough proxy. This compromise is a known weakness and a big reason the combined results are so poor.

---

## One thing that mattered more than any model: log-transforming the target

`SalePrice` in the Ames data has a skewness of 1.883 — a long right tail of expensive houses. Predicting raw prices with linear regression means residuals are skewed too, which makes the fit worse and the error metrics misleading.

Switching to `log1p(SalePrice)` brought skewness down to 0.121. Every model across all three sub-projects predicts the log-transformed price. Dollar RMSE is computed by inverse-transforming predictions and actuals first, then calculating RMSE:

```python
rmse_dollars = root_mean_squared_error(np.expm1(y_test), np.expm1(y_pred))
```

Worth flagging because there's a tempting wrong version: `np.expm1(rmse_log)` gives something in the ballpark of 0.14 when rmse_log is 0.13 — not dollars. Easy to ship without noticing.

---

## Results

### Ames — Linear Regression wins

| Model | RMSE (log) | RMSE ($) | R² |
|---|---|---|---|
| Linear Regression | **0.1322** | **$22,932** | **0.9063** |
| Ridge (α=17.07) | 0.1377 | $25,391 | 0.8984 |
| Random Forest (tuned) | 0.1451 | $29,707 | 0.8872 |

Plain linear regression beat both regularized and ensemble models. The short version of why: Ames is small (1,168 training rows) and wide (~290 features after one-hot encoding). The dominant signal — `OverallQual` (0.82 correlation with log price) and `GrLivArea` (0.70) — is roughly linear. A linear model picks that up directly; a tree ensemble has to approximate it through many small splits on 1,168 rows, which isn't enough.

Ridge scoring worse than plain linear regression is also worth noting. The L2 penalty shrinks coefficients toward zero, which hurts when the model wasn't overfitting badly in the first place. Regularization helps when variance is the problem; here, it wasn't.

Random Forest hyperparameters after `RandomizedSearchCV(n_iter=30, cv=5)`: `n_estimators=500, max_depth=None, min_samples_split=2, min_samples_leaf=1, max_features=0.5`. Still lost.

Top RF feature importances: `OverallQual` (0.33), `GrLivArea` (0.16), `TotalBsmtSF` (0.05). About half the signal sits in two features, which is exactly the situation where linear models do well.

### California — Random Forest wins by a lot

| Model | RMSE (log) | RMSE ($) | R² |
|---|---|---|---|
| Linear Regression | 0.3630 | $153,103 | 0.5939 |
| Ridge (α≈8.50) | 0.3629 | $147,970 | 0.5942 |
| Random Forest (tuned) | **0.2332** | **$50,279** | **0.8325** |

Complete reversal. Random Forest wins by a large margin, and the linear models essentially tie each other — which means the problem isn't overfitting, it's that a linear model can't capture what's actually happening.

The key is `Latitude` and `Longitude`, which together account for about 32% of the forest's prediction signal. Housing prices in California have real spatial structure — coastal is expensive, central valley is not, and the boundary isn't a straight line. A linear model fits one slope per feature; the forest can carve out regions of the map through axis-aligned splits. It also handles interactions between income (`MedInc`, 38% of importance) and location naturally, without needing explicit cross-terms.

### Combined — everything collapses

| Model | RMSE (log) | R² |
|---|---|---|
| Linear Regression | 0.5329 | 0.098 |
| Ridge | 0.5330 | 0.098 |
| Random Forest | **0.4838** | **0.2565** |

Every model went from useful to barely-better-than-predicting-the-mean. Two reasons:

First, aligning the datasets dropped almost everything predictive. Ames lost `OverallQual`, `GrLivArea`, `Neighborhood`, and every basement and garage quality column. California lost `MedInc`, `Latitude`, and `Longitude`. The four surviving features are roughly the least useful ones from each dataset.

Second, a single binary `location` flag isn't enough to separate two completely different housing markets. A 3-bedroom house in San Francisco and a 3-bedroom house in Ames have nothing in common pricewise, and `location=1` vs `location=0` doesn't give the model nearly enough to work with.

More data didn't help here. The combined dataset has 15× the rows of Ames alone and performs 4× worse, because the features no longer carry the signal.

---

## Running everything

```bash
# Ames
python HouseIQ_Ames/comparison.py

# California
python HouseIQ_Cali/comparison.py

# Combined
python Expanded_HouseIQ_Ames_x_Cali/comparison.py

# EDA
python HouseIQ_Ames/data/eda.py
python HouseIQ_Ames/data/data_scope/plot_generation.py
python HouseIQ_Ames/data/data_scope/combined_visualisation.py
```

Everything uses `random_state=42` throughout, so results should reproduce exactly. Linear/Ridge/EDA scripts run in a few seconds. Random Forest tuning takes 30 seconds to a few minutes depending on machine and dataset.

---

## What's next

A few things left to try:

- **Gradient boosting (XGBoost / LightGBM).** The hypothesis is it would close the gap on Ames that Random Forest couldn't, and push California results even higher.
- **Richer market encoding for the combined dataset.** Replacing the binary location flag with something like per-region median price offsets or coordinates would test whether the combined model's problem is feature loss specifically or market disambiguation.
- **Feature engineering on Ames.** Total square footage, age-adjusted quality, and ratio features might surface signal the linear model is currently missing.
- **Model stacking.** Combining predictions from all three models with a meta-learner sometimes gives consistent small improvements when the base models have complementary weaknesses.
