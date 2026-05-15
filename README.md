# HouseIQ — A Comparative Study of Housing Price Prediction Models

A project that walks through the full lifecycle of building, tuning, comparing, and learning from regression models for residential real-estate pricing. It is built from scratch in Python using scikit-learn, and it explores **three datasets** and **three model families** in parallel — each in its own self-contained sub-project — to build an empirical, hands-on feel for how data shape and model choice interact in practice.

The repository contains three sibling sub-projects:

| Sub-project | Dataset | Rows | Features | Best model | Best R² |
|---|---|---|---|---|---|
| **HouseIQ_Ames** | Ames Housing (Iowa) | 1,460 | 80 (≈290 after one-hot) | Linear Regression | **0.9063** |
| **HouseIQ_Cali** | California Housing | 20,640 | 8 numeric | Random Forest | **0.8325** |
| **Expanded_HouseIQ_Ames_x_Cali** | Combined Ames + California | 22,100 | 4 aligned features | Random Forest | **0.2565** |

Each sub-project independently trains Linear Regression, Ridge Regression, and a tuned Random Forest, and prints a side-by-side comparison. The combined results form the empirical backbone of this README — and the story behind those numbers is what the rest of this document is about.

---

## Table of Contents

1. [Goals & Philosophy](#goals--philosophy)
2. [Tech Stack](#tech-stack)
3. [Repository Layout](#repository-layout)
4. [Setup](#setup)
5. [The Datasets](#the-datasets)
6. [The Journey](#the-journey)
7. [Exploratory Data Analysis (Ames)](#exploratory-data-analysis-ames)
8. [Modeling Choices — and Why](#modeling-choices--and-why)
9. [Project 1 — HouseIQ_Ames (Detailed Results)](#project-1--houseiq_ames)
10. [Project 2 — HouseIQ_Cali (Detailed Results)](#project-2--houseiq_cali)
11. [Project 3 — Expanded_HouseIQ_Ames_x_Cali (Detailed Results)](#project-3--expanded_houseiq_ames_x_cali)
12. [Cross-Project Comparison & Lessons](#cross-project-comparison--lessons)
13. [Reproducing the Results](#reproducing-the-results)
14. [Future Work](#future-work)

---

## Goals & Philosophy

The point of this project was not just to "build a house price predictor." Plenty of those exist. The point was to **build the intuition** behind why one model wins and another loses on a given dataset, and to do it by running real experiments instead of reading abstract explanations.

Three concrete goals drove the work:

1. **Get a working baseline first.** Build the simplest model that runs end-to-end before tuning anything. Linear regression on cleaned Ames data was that baseline.
2. **Make every comparison fair.** Use the same train/test split (`random_state=42`), the same target transform (`log1p`), and the same evaluation metrics across every model. If a model wins, it wins because of the model — not because it got lucky with the split.
3. **Expand the scope, deliberately.** After Ames, move to California (a structurally different dataset — more rows, fewer features), then attempt to combine them. Each step deliberately changes one dimension of the problem so the effect of that change is isolated.

The whole thing is written at an **EECS 280-level** style: no exotic libraries, no magic config files, no notebooks. Every script is plain `.py` that you can run top-to-bottom and read like an essay.

---

## Tech Stack

- **Python 3.14**
- **NumPy** — array math, `log1p` / `expm1` target transforms
- **pandas** — dataframes, one-hot encoding via `get_dummies`, missing-value cleaning, per-group medians
- **scikit-learn** — datasets, train/test split, all three model families, RidgeCV, RandomizedSearchCV, RMSE / R² metrics
- **matplotlib** — distribution plots, correlation bar charts, scatter / box plots per feature, combined grid visualizations

No deep learning frameworks. No gradient boosting libraries (yet — see [Future Work](#future-work)). The point was to push the *classical* toolset as far as it goes before reaching for anything heavier.

---

## Repository Layout

```
HouseIQ-Project/
├── README.md                                # this file
├── saleprice_distribution.png               # EDA artifact (top-level for visibility)
├── feature_correlation.png                  # EDA artifact (top-level for visibility)
│
├── HouseIQ_Ames/                            # Sub-project 1: 1,460 rows × 80 features
│   ├── comparison.py                        # trains LR + Ridge + RF, prints side-by-side
│   ├── lin_reg_model/lin_reg_model.py       # standalone Linear Regression
│   ├── ridge_model/ridge_model.py           # standalone Ridge (with RidgeCV)
│   ├── random_forest_model/random_forest_model.py   # standalone tuned RF
│   └── data/
│       ├── eda.py                           # missing-data, log transform, correlation
│       ├── real_data/save_raw_data.py       # saves ames_housing.csv for offline viewing
│       └── data_scope/
│           ├── plot_generation.py           # one scatter/box plot per feature → scope_figs/
│           └── combined_visualisation.py    # grid of all features + selected features
│
├── HouseIQ_Cali/                            # Sub-project 2: 20,640 rows × 8 features
│   ├── comparison.py
│   ├── lin_reg_model/lin_reg_model.py
│   ├── ridge_model/ridge_model.py
│   └── random_forest_model/random_forest_model.py
│
└── Expanded_HouseIQ_Ames_x_Cali/            # Sub-project 3: 22,100 combined rows × 4 features
    ├── data_prep.py                         # shared load_combined_data() — aligns both datasets
    ├── comparison.py                        # trains all three + prints vs-Ames-only diff
    ├── lin_reg_model/lin_reg_model.py
    ├── ridge_model/ridge_model.py
    └── random_forest_model/random_forest_model.py
```

Every model script is **self-contained**: it loads the data, cleans it, splits it, trains, and evaluates without needing to import any of the other model files. That redundancy is deliberate — it makes each script readable on its own as a complete example.

---

## Setup

```bash
# Clone
git clone https://github.com/AyushTokeria/HouseIQ-Project.git
cd HouseIQ-Project

# Install dependencies
pip install numpy pandas scikit-learn matplotlib

# Run any model
python HouseIQ_Ames/comparison.py
python HouseIQ_Cali/comparison.py
python Expanded_HouseIQ_Ames_x_Cali/comparison.py
```

All datasets are fetched automatically by scikit-learn on first run — no manual downloads required. The first run will take a moment to cache; subsequent runs are fast.

---

## The Datasets

### Ames Housing (Iowa, 2006–2010)

- **Source:** `sklearn.datasets.fetch_openml(name="house_prices", version=1)`
- **Rows:** 1,460
- **Features:** 80 (a mix of numeric like `LotArea`, `GrLivArea`, `YearBuilt`, and categorical like `Neighborhood`, `BsmtQual`, `Electrical`)
- **Target:** `SalePrice` (raw dollars)

Ames replaced the classic Boston Housing dataset in modern scikit-learn (v1.2+), because Boston was removed for ethical concerns: it contained a feature explicitly tied to racial demographics of neighborhoods, which is both ethically inappropriate to model on and statistically a problematic proxy variable. Ames is the modern community standard.

It is a **wide, shallow** dataset — lots of features, few rows. That shape is the most important fact about it. It means:
- Models with high "feature reach" (linear models that can use all 290 one-hot columns simultaneously) can shine.
- Models with high variance need to be carefully regularized (Random Forest can easily overfit on 1,460 rows).

### California Housing (1990 Census)

- **Source:** `sklearn.datasets.fetch_california_housing()`
- **Rows:** 20,640
- **Features:** 8 numeric — `MedInc`, `HouseAge`, `AveRooms`, `AveBedrms`, `Population`, `AveOccup`, `Latitude`, `Longitude`
- **Target:** `MedHouseVal` (in units of $100k, multiplied back to dollars in the project)

California is the **opposite shape** — narrow and deep. Lots of rows, very few features. Every feature is numeric (no categoricals to encode), nothing is missing, and the spatial features (`Latitude`, `Longitude`) carry a strong nonlinear signal.

That shape favors models that can exploit feature **interactions and nonlinearities**. Random Forest's ability to split on `Latitude` and `Longitude` thresholds — essentially carving California into a quilt of micro-markets — is exactly the kind of structure linear models can't capture.

### Combined Ames + California

The combined dataset for sub-project 3 was built by aligning the **four features that exist in both datasets**:

| Combined feature | From Ames | From California |
|---|---|---|
| `rooms` | `TotRmsAbvGrd` | `AveRooms` |
| `bedrooms` | `BedroomAbvGr` | `AveBedrms` |
| `house_age` | `2010 - YearBuilt` | `HouseAge` |
| `location` | `0` (constant) | `1` (constant) |

The `location` flag is a binary indicator — Ames rows get `0`, California rows get `1`. It is the only thing telling the model "this house is in Iowa" or "this house is in California."

Importantly, **California has no square footage column**, which is the single most predictive feature in Ames. The compromise was to use `AveRooms` (rooms per household) as a rough size proxy. This is a known weakness baked into the combined dataset, and one of the major reasons the combined model performs as poorly as it does — see [Project 3](#project-3--expanded_houseiq_ames_x_cali).

---

## The Journey

The project was built in a deliberate sequence — not all at once. Each stage built on the previous one, and each stage was designed to teach one specific lesson.

### Stage 1 — Get *something* running

Step one was the dumbest, simplest pipeline that could possibly work: `fetch_openml` → `LinearRegression().fit()` → print RMSE. This baseline gave the first concrete number: ~$22,932 RMSE in dollars. Without that number, every subsequent optimization would be guesswork.

### Stage 2 — Clean the data properly

The initial baseline silently dropped many rows because of NaN values in features like `PoolQC`, `Alley`, `GarageType`, etc. But many of those NaNs aren't really missing — they mean *"this house has no pool"* or *"this house has no garage."* They needed to be filled with `"None"` (for categoricals) or `0` (for numerics).

Two trickier cases:
- **`LotFrontage`** has real missing values, but it varies by neighborhood. Filling with the global median would be lazy. Instead, fill with the *median for that neighborhood* — `df.groupby("Neighborhood")["LotFrontage"].transform(lambda x: x.fillna(x.median()))`.
- **`Electrical`** had exactly one missing row. Filled with the column mode.

Result: 0 missing values after cleaning. This is the cleaning logic that all three Ames model scripts share.

### Stage 3 — EDA: understand the target before predicting it

Before fitting another model, plot the target. `SalePrice` is heavily right-skewed (skewness **1.883**), meaning a long tail of expensive houses pulls the mean above the median. Linear regression assumes residuals are roughly normal — a skewed target violates that.

The fix is to predict `log(SalePrice)` instead of `SalePrice`. After applying `np.log1p`, skewness drops to **0.121** — essentially symmetric. From that point on, every model in every sub-project predicts `log1p(price)`, and metric reporting converts back to dollars via `np.expm1` *before* computing dollar RMSE.

A subtle bug caught early: the dollar RMSE was initially computed as `np.expm1(rmse_log)`, which is wrong — `expm1` of a small log-error like 0.13 gives ≈0.14 (in dollars!), not a dollar amount. The correct computation is to inverse-transform the predictions and actuals *first*, then compute RMSE on dollar values:

```python
rmse_dollars = root_mean_squared_error(np.expm1(y_test), np.expm1(y_pred))
```

This is a tiny mistake that produces nonsense numbers if you get it wrong. It is now correct in every script.

### Stage 4 — Feature visualization

A `data_scope/` sub-directory was added that generates one plot per feature (scatter for numeric, box for categorical) of that feature against `SalePrice`. A second script combines them into:
- `all_features_combined.png` — every feature in one 8-column grid (a visual "contact sheet" of the dataset)
- `selected_features_combined.png` — four features of interest (`LotArea`, `MSSubClass`, `LotFrontage`, `PoolArea`) in a 2×2 grid

Useful for sanity-checking before model fitting: which features look linearly related to price? Which have obvious outliers? Which have strong categorical effects?

### Stage 5 — First model: Linear Regression

Once data was clean and the target was log-transformed, the linear regression baseline jumped from "kind of works" to **R² = 0.9063, RMSE = $22,932**. This was the surprise result of the entire project: a plain, no-regularization, no-tuning linear regression on 80 cleaned features gave the **best score on the Ames dataset**. Better than tuned Ridge. Better than tuned Random Forest.

That result is so counterintuitive that the rest of the project is partly a search for why.

### Stage 6 — Ridge: trying to do better, doing worse

Linear regression has no regularization — it can chase every feature to fit the training data perfectly, and on 290 one-hot columns × 1,168 training rows that's a real overfitting risk. Ridge adds an L2 penalty (`alpha`) that shrinks coefficients toward zero. Higher alpha = more shrinkage.

The first attempt used a coarse alpha grid `[0.1, 1.0, 10.0, 100.0]`. RidgeCV picked `alpha=10`. Was that actually good, or was it pinned to the nearest grid point? To find out, the grid was refined to **100 candidates spaced logarithmically from 0.01 to 1000** (`np.logspace(-2, 3, 100)`). RidgeCV settled on **alpha = 17.07** — close to 10, but not exactly. Worth refining.

But here is the twist: **Ridge scored worse than Linear Regression** (RMSE log 0.1377 vs 0.1322). On Ames, the L2 penalty was net harmful — the model was already not overfitting badly, and shrinking the coefficients pulled it away from the true optimum.

### Stage 7 — Random Forest, untuned

The first Random Forest run used defaults. It scored R² = 0.886, worse than both linear models. That was unexpected — Random Forest is supposed to be the "almost always works" workhorse. Why is it losing here?

### Stage 8 — Tune Random Forest with RandomizedSearchCV

The intuition was: maybe defaults aren't enough for a wide-but-shallow dataset like Ames. So a randomized search was added over five hyperparameters:

```python
param_grid = {
    "n_estimators":      [100, 200, 300, 500],
    "max_depth":         [None, 10, 20, 30],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf":  [1, 2, 4],
    "max_features":      ["sqrt", "log2", 0.5],
}
```

`RandomizedSearchCV(n_iter=30, cv=5)` was chosen over `GridSearchCV` because the full grid has 4 × 4 × 3 × 3 × 3 = **432 combinations**, each trained with 5-fold CV — that's 2,160 model fits. RandomizedSearch samples 30 random combinations × 5 folds = **150 fits**, roughly 14× faster, and in practice finds parameters very close to the grid optimum because the loss surface tends to be smooth.

Best parameters found: `n_estimators=500, min_samples_split=2, min_samples_leaf=1, max_features=0.5, max_depth=None`. RMSE log improved from ~0.149 (untuned) to **0.1451** — but still worse than Linear Regression.

This was the lesson: **on a small, feature-rich dataset, even well-tuned Random Forest cannot beat linear regression**. The dataset isn't big enough for the tree ensemble to find structure that a linear model can't already capture from the dense one-hot encoded features. This becomes a recurring theme.

### Stage 9 — Expand to California

If Random Forest underperformed on Ames because the dataset was too small, would a bigger dataset change the verdict? California has 14× more rows. The same three-model pipeline was rebuilt for California — no cleaning needed, no categoricals to encode, just 8 numeric features straight into each model.

The verdict flipped completely. Random Forest **won decisively** (R² = 0.8325 vs 0.594 for Linear Regression). Hypothesis confirmed: on a row-rich, numeric, spatially structured dataset, the ensemble's ability to model nonlinear feature interactions (especially `Latitude` × `Longitude`) overwhelmingly beats the linear baseline.

### Stage 10 — Combine the two datasets

The final and most ambitious experiment was to combine Ames + California into a single 22,100-row dataset and ask whether a model trained on both can predict prices in either market. Because the two datasets have different feature sets, alignment required compromise — only four features survived (rooms, bedrooms, house_age, location).

The result: every model collapsed to R² ≤ 0.26. The combined model is **worse** than either standalone model, on either dataset. This is the most instructive failure in the project. It illustrates two truths:

1. **Volume of data does not compensate for loss of feature richness.** Dropping from 80 Ames features (with `OverallQual`, `GrLivArea`, `TotalBsmtSF`, `Neighborhood` etc.) to 4 generic features destroyed almost all predictive signal.
2. **Mixing markets without a meaningful market-level encoding hurts.** The single `location` flag is too crude — Ames and California houses at the same "rooms / bedrooms / age" point have wildly different prices, and a single binary doesn't give the model enough to disambiguate.

---

## Exploratory Data Analysis (Ames)

The full EDA pipeline lives in [`HouseIQ_Ames/data/eda.py`](HouseIQ_Ames/data/eda.py). Highlights below.

### Missing data, before cleaning

The Ames dataset has 19 columns with missing values, ranging from 1 missing (`Electrical`) to 1,453 missing out of 1,460 (`PoolQC`). The high-missing-rate columns are not really missing — they encode the absence of a feature (no pool, no alley, no fence, no fireplace). The cleaning rule was simple: categorical NaN → `"None"`, numeric NaN → `0`, with two special cases for `LotFrontage` (per-neighborhood median) and `Electrical` (mode).

After cleaning: **0 missing values remain**.

### Target distribution

| Statistic | SalePrice (raw) | log1p(SalePrice) |
|---|---|---|
| Mean | $180,921 | 12.024 |
| Median | $163,000 | 12.001 |
| **Skewness** | **1.883** (heavy right tail) | **0.121** (nearly symmetric) |

The log transform reduces skewness by an order of magnitude. Every model in this project trains on `log1p(price)`.

See `saleprice_distribution.png` for a side-by-side histogram of raw vs log-transformed price.

### Feature correlation with log(SalePrice)

Top correlations between numeric features and the log-transformed target:

| Feature | Abs. correlation |
|---|---|
| OverallQual | 0.817 |
| GrLivArea | 0.700 |
| GarageCars | 0.681 |
| GarageArea | 0.651 |
| TotalBsmtSF | 0.612 |
| 1stFlrSF | 0.596 |
| FullBath | 0.594 |
| YearBuilt | 0.587 |
| YearRemodAdd | 0.566 |
| TotRmsAbvGrd | 0.534 |
| Fireplaces | 0.490 |
| MasVnrArea | 0.430 |
| BsmtFinSF1 | 0.380 |
| LotFrontage | 0.342 |
| WoodDeckSF | 0.338 |

`OverallQual` (the human-rated quality score from 1–10) is by far the most predictive single feature. This matches intuition: it is a holistic, expert-assigned summary of every aspect of the house, so it implicitly captures information that no single physical measurement would.

See `feature_correlation.png` for the bar chart.

---

## Modeling Choices — and Why

### Why `log1p(price)` everywhere?

Two reasons:

1. **Normalize residuals.** Linear regression's least-squares loss assumes residuals are roughly Gaussian. A right-skewed target produces right-skewed residuals, which makes the linear fit suboptimal and the metrics misleading.
2. **Equalize relative error.** A $20k miss on a $100k house is a different problem from a $20k miss on a $1M house. Working in log space turns absolute errors into relative errors — a 0.1 log-error means roughly ±10% in either direction, regardless of house value.

`log1p(x) = log(1 + x)` is used instead of plain `log(x)` to handle the edge case of zero (though no Ames house has SalePrice = 0, the habit is good practice). The inverse is `expm1`.

### Why a fixed `random_state=42` everywhere?

Reproducibility, and **fair comparison**. Every model in every sub-project uses `train_test_split(..., random_state=42)`. That means all three models see the *exact same* train and test rows. If Ridge wins by 0.001, that's a real model-quality difference, not a lucky split.

### Why one-hot encoding (and not label encoding)?

`pd.get_dummies(X)` was chosen because most Ames categoricals are nominal (`Neighborhood`, `RoofStyle`, `Foundation`) — there is no meaningful "ordering" of neighborhoods that should be encoded as integers. Label-encoding nominal variables would inject a false ordinal relationship that the linear models would happily try to fit.

The downside: 80 features balloon to ~290 columns after dummies. That is part of why Ames is "wide and shallow."

### Why RidgeCV instead of plain Ridge?

Ridge has one important hyperparameter: `alpha` (the L2 penalty weight). Picking it by hand is guessing. `RidgeCV` cross-validates a list of candidate alphas and picks the one with the lowest CV error. This is essentially free — there is no reason to use plain `Ridge` instead.

### Why the finer alpha grid?

The first version used `[0.1, 1.0, 10.0, 100.0]` — RidgeCV picked 10. But that grid only has 4 points, so "the best alpha" is really "the best of these 4." Maybe alpha=15 would be better? Maybe alpha=8?

Replacing the grid with `np.logspace(-2, 3, 100)` gives 100 candidates spaced evenly on a log scale from 0.01 to 1000. RidgeCV picked **alpha = 17.07** — close to 10 but meaningfully different. The finer grid added almost no compute (Ridge is fast) and removed any concern about grid coarseness.

### Why RandomizedSearchCV instead of GridSearchCV for Random Forest?

The Random Forest grid has 4 × 4 × 3 × 3 × 3 = **432 combinations**. With 5-fold CV, GridSearch trains 2,160 forests. RandomizedSearchCV with `n_iter=30` trains 150 — roughly 14× faster — and in practice finds parameters within a fraction of a percent of the grid optimum, because the loss surface as a function of hyperparameters is smooth (small changes in `max_depth` don't cause cliff-falls in performance).

For models this expensive to train, random search is the standard tool.

### Why `n_jobs=-1`?

Uses all CPU cores for both Random Forest training (each tree trains independently) and cross-validation (each fold trains independently). Essential for keeping the tuning step to a minute or two instead of ten.

### Evaluation metrics

Every model reports three numbers:

| Metric | What it tells you |
|---|---|
| **RMSE (log)** | The model's typical prediction error, in log dollars. Lower is better. This is the metric used for *comparing* models because it lives on the same scale the model actually optimized. |
| **RMSE (dollars)** | Same idea but in real dollars. Computed as `RMSE(expm1(y_test), expm1(y_pred))` — *not* `expm1(RMSE_log)`. This is the interpretable, human-readable error. |
| **R²** | Fraction of variance explained, from 0 (no better than predicting the mean) to 1 (perfect). Useful for cross-dataset comparison because it's scale-free. |

---

## Project 1 — HouseIQ_Ames

**Dataset:** 1,460 rows × 80 features → ~290 features after one-hot encoding. Wide and shallow.

### Final Results

| Metric | Linear Regression | Ridge (α=17.07) | Random Forest (tuned) |
|---|---|---|---|
| **RMSE (log)** | **0.1322** | 0.1377 | 0.1451 |
| **RMSE (dollars)** | **$22,932** | $25,391 | $29,707 |
| **R²** | **0.9063** | 0.8984 | 0.8872 |

**Winner: Linear Regression.**

### Random Forest — Best Hyperparameters

After 30 iterations of `RandomizedSearchCV` over the grid:

| Hyperparameter | Value | Why |
|---|---|---|
| `n_estimators` | 500 | More trees = lower variance from averaging. 500 is the max value tried. |
| `max_depth` | None | No depth cap — each tree grew until pure or until `min_samples` limit hit. |
| `min_samples_split` | 2 | The default. Trees are allowed to keep splitting until very small leaves. |
| `min_samples_leaf` | 1 | Same — minimal pruning. |
| `max_features` | 0.5 | Each split considers 50% of features at random. More than `sqrt`, less than all. |

### Random Forest — Top 10 Feature Importances

| Feature | Importance |
|---|---|
| OverallQual | 0.3295 |
| GrLivArea | 0.1628 |
| TotalBsmtSF | 0.0530 |
| 2ndFlrSF | 0.0381 |
| 1stFlrSF | 0.0370 |
| GarageCars | 0.0299 |
| GarageArea | 0.0290 |
| BsmtFinSF1 | 0.0237 |
| LotArea | 0.0214 |
| YearBuilt | 0.0203 |

Around **50% of the prediction power comes from just two features** (`OverallQual` and `GrLivArea`). The long tail of remaining features each contribute a few percent. This is exactly the kind of "concentrated signal" that linear regression handles well — once it picks up the coefficients on these two dominant features, there is not much left for a tree ensemble to discover.

### Why Linear Regression Won on Ames

Several factors combined:

1. **Small training set (1,168 rows after split).** Random Forest's strength is fitting complex nonlinear structure — but that structure has to be *learnable* from the data, and 1,168 rows is not a lot of evidence per leaf.
2. **One-hot encoding produced ~290 features.** This is a regime where linear models are naturally well-suited (lots of features, each with a clear linear contribution), and where tree ensembles waste capacity (splitting on binary indicator columns is less informative than splitting on continuous variables).
3. **The dominant signal is roughly linear.** `OverallQual` is a 1–10 rating that moves nearly linearly with `log(SalePrice)`. `GrLivArea` similarly has a near-linear relationship with `log(SalePrice)`. Linear regression captures this directly; trees have to approximate it through many small splits.
4. **No outlier handling in the linear model.** Ames has a few extreme outliers, but the log transform handles them gracefully. Without the log transform, this story would likely be different.

The Ridge result is a small but interesting data point too: regularizing a model that wasn't overfitting (much) **hurt** performance. The L2 penalty shrinks coefficients toward zero, and on this dataset many of the coefficients *should* be nonzero. Ridge would matter more on a noisier dataset or with even more features per row.

---

## Project 2 — HouseIQ_Cali

**Dataset:** 20,640 rows × 8 numeric features. Narrow and deep. All numeric, no missing values, no encoding needed.

### Final Results

| Metric | Linear Regression | Ridge (α≈8.50) | Random Forest (tuned) |
|---|---|---|---|
| **RMSE (log)** | 0.3630 | 0.3629 | **0.2332** |
| **RMSE (dollars)** | $153,103 | $147,970 | **$50,279** |
| **R²** | 0.5939 | 0.5942 | **0.8325** |

**Winner: Random Forest (by a large margin).**

### Random Forest — Best Hyperparameters

| Hyperparameter | Value |
|---|---|
| `n_estimators` | 500 |
| `max_depth` | None |
| `max_features` | "log2" |
| `min_samples_split` | 2 |
| `min_samples_leaf` | 1 |

### Random Forest — Top Feature Importances

| Feature | Importance |
|---|---|
| MedInc | 0.3789 |
| Latitude | 0.1574 |
| Longitude | 0.1496 |
| AveOccup | 0.1395 |
| HouseAge | 0.0552 |
| AveRooms | 0.0524 |
| Population | 0.0339 |
| AveBedrms | 0.0330 |

### Why Random Forest Won on California

The reasons are the mirror image of why it lost on Ames:

1. **Large training set (16,512 rows).** Plenty of evidence per leaf. The forest can carve the feature space into thousands of fine-grained regions without running out of data.
2. **Strong spatial structure via Latitude + Longitude.** Together they account for **31.7%** of the model's prediction signal. Latitude/longitude are inherently nonlinear in their relationship to price — coastal California is expensive, central California is not, and the boundary isn't a straight line. Linear regression can only fit a single slope per feature; Random Forest can carve out "this rectangle of the map is expensive" automatically through axis-aligned splits.
3. **Interaction between income and location.** Median income (`MedInc`) is the strongest single feature (37.9%), but its effect depends on location. A high-income block in coastal California is much pricier than a high-income block in the Central Valley. Forests handle this naturally through interaction splits; linear models would need explicit `MedInc × Latitude × Longitude` cross-terms.
4. **No categorical sparsity.** All 8 features are dense continuous variables — exactly the case where decision trees produce informative splits.

The linear models hit a ceiling around R² ≈ 0.59 because they fundamentally cannot represent the spatial nonlinearity. Ridge tying with plain linear regression (essentially no difference) confirms that overfitting is not the problem here — the linear models are *underfitting*, and regularization can't help with underfitting.

---

## Project 3 — Expanded_HouseIQ_Ames_x_Cali

**Dataset:** 22,100 combined rows × 4 aligned features (`rooms`, `bedrooms`, `house_age`, `location`). Maximum row count, minimum feature richness.

### Final Results

| Metric | Linear Regression | Ridge | Random Forest (tuned) |
|---|---|---|---|
| **RMSE (log)** | 0.5329 | 0.5330 | **0.4838** |
| **R²** | 0.098 | 0.098 | **0.2565** |

**Winner: Random Forest (but all models are poor).**

### Comparison to Ames-Only Baseline

| Model | Ames only | Ames + California (combined) |
|---|---|---|
| Linear Regression | 0.1322 | 0.5329 |
| Ridge | 0.1377 | 0.5330 |
| Random Forest | 0.1451 | 0.4838 |

Every model lost roughly **4× worse RMSE** when the datasets were combined. R² on the combined dataset is in the range of **0.10–0.26** — barely better than predicting the mean.

### Why Everything Collapsed

This is the most instructive failure in the project. Two compounding causes:

1. **Massive feature loss.** Going from 80 Ames features (or 8 California features) down to 4 generic features destroyed almost all predictive signal. Ames lost `OverallQual` (33% of RF importance), `GrLivArea` (16%), `TotalBsmtSF`, `Neighborhood`, every basement and garage quality column — essentially every signal that made Ames predictable. California lost `MedInc` (38% of RF importance), `Latitude`, and `Longitude`. The four surviving features are exactly the ones that were *least* informative in each standalone model.

2. **The single `location` flag isn't enough.** A binary "Iowa vs California" flag tells the model that there is a market-level price difference, but doesn't tell it *what* — and inside each market there is enormous within-market variance (a 3-bedroom in San Francisco ≠ a 3-bedroom in Bakersfield ≠ a 3-bedroom in Ames). With only `rooms`, `bedrooms`, `house_age`, and `location`, two houses with identical features can have prices that differ by 5–10×.

The result is that even Random Forest — which has every nonlinear modeling advantage — can only explain about a quarter of the variance. The dataset has lost too much of its informative structure.

### What This Teaches

There are two lessons buried in this failure:

1. **"More data" is not free.** Stacking datasets only helps if the features carry over meaningfully. Stacking via lowest-common-denominator feature alignment usually loses more than it gains.
2. **A market-effects encoding would help a lot.** If `location` were replaced with a richer regional feature (state, ZIP code, lat/long, or even just a per-dataset mean price as an offset), the model would have a fighting chance. As a pure binary, it can shift the global intercept but not separate the within-market dynamics.

This is documented honestly because the failure is more interesting than another success would have been. The two standalone projects already showed what *works*. This one shows what doesn't, and why.

---

## Cross-Project Comparison & Lessons

Side-by-side, the three sub-projects tell a coherent story about how dataset shape interacts with model choice:

| Sub-project | Rows | Effective features | Best model | Best R² | Why |
|---|---|---|---|---|---|
| HouseIQ_Ames | 1,460 | ~290 (after one-hot) | **Linear Regression** | 0.9063 | Wide-shallow + strong linear signal — favors linear models. |
| HouseIQ_Cali | 20,640 | 8 dense numeric | **Random Forest** | 0.8325 | Deep + nonlinear spatial structure — favors tree ensembles. |
| Expanded | 22,100 | 4 aligned | Random Forest (still poor) | 0.2565 | Information loss from alignment overwhelms data volume. |

### The Five Big Lessons

1. **There is no universal best model.** Random Forest is often called the "default" — but it lost on Ames, by a non-trivial margin, even after tuning. The right model depends on dataset shape (rows vs features), feature type (numeric vs categorical), and the geometry of the signal (linear vs nonlinear).

2. **Tuning matters, but not as much as fundamentals.** Tuning Random Forest on Ames improved RMSE log from ~0.149 to 0.145 — a small gain, not enough to change the verdict. The choice of *which model* matters more than *how well it's tuned*.

3. **Regularization can hurt.** Ridge lost to plain Linear Regression on Ames because the model wasn't overfitting in the first place. Adding a penalty pulls coefficients away from the true optimum if the bias-variance tradeoff is already favorable. Always benchmark unregularized first.

4. **Feature richness > data volume.** The combined dataset has 15× more rows than Ames alone, but performs 4× *worse* because it lost the rich feature set. Volume only helps when the features are stable across the additional rows.

5. **Always log-transform skewed targets.** The log transform was the single most impactful change in the whole project — it took the dollar RMSE from "wild" to "stable" and brought R² from underwhelming to strong, before any model tuning was done. EDA matters.

---

## Reproducing the Results

```bash
# Project 1: Ames
python HouseIQ_Ames/lin_reg_model/lin_reg_model.py
python HouseIQ_Ames/ridge_model/ridge_model.py
python HouseIQ_Ames/random_forest_model/random_forest_model.py
python HouseIQ_Ames/comparison.py             # all three, side-by-side

# Project 2: California
python HouseIQ_Cali/lin_reg_model/lin_reg_model.py
python HouseIQ_Cali/ridge_model/ridge_model.py
python HouseIQ_Cali/random_forest_model/random_forest_model.py
python HouseIQ_Cali/comparison.py

# Project 3: Combined
python Expanded_HouseIQ_Ames_x_Cali/lin_reg_model/lin_reg_model.py
python Expanded_HouseIQ_Ames_x_Cali/ridge_model/ridge_model.py
python Expanded_HouseIQ_Ames_x_Cali/random_forest_model/random_forest_model.py
python Expanded_HouseIQ_Ames_x_Cali/comparison.py

# EDA artifacts (Ames)
python HouseIQ_Ames/data/eda.py                                       # missing + log transform + correlation
python HouseIQ_Ames/data/data_scope/plot_generation.py                # one plot per feature
python HouseIQ_Ames/data/data_scope/combined_visualisation.py         # grid of all features

# Save raw Ames CSV for offline inspection
python HouseIQ_Ames/data/real_data/save_raw_data.py
```

Every script is deterministic — `random_state=42` is set throughout. Results should reproduce exactly on any modern scikit-learn version.

Expected runtimes on a modern laptop:
- Linear / Ridge / EDA / plotting scripts: a few seconds each.
- Random Forest tuning scripts (`RandomizedSearchCV` × 5-fold CV): 30 seconds to ~3 minutes depending on dataset and core count.
- `comparison.py` scripts: dominated by the Random Forest tuning step.

---

## Future Work

Things explicitly out of scope for this iteration but natural next steps:

1. **Gradient boosting.** XGBoost or LightGBM would be the natural next benchmark — they typically outperform Random Forest by a meaningful margin and are similarly easy to tune. The hypothesis is that gradient boosting would beat Linear Regression on Ames (closing the gap that Random Forest couldn't) and further widen the gap over linear models on California.
2. **A richer market encoding for the combined dataset.** Replace the binary `location` flag with state, ZIP code (where available), or per-region price offsets. This would test whether the combined dataset's problem is fundamentally about feature loss or specifically about market disambiguation.
3. **Feature engineering on Ames.** Total square footage (`GrLivArea + TotalBsmtSF + GarageArea`), age-adjusted quality (`OverallQual / HouseAge`), and ratio features could provide signal that the linear model is currently missing.
4. **Stacking / blending.** Combine predictions from Linear, Ridge, and Random Forest using a meta-model. This often produces small but consistent improvements over any single model — especially when the base models have complementary strengths.
5. **A deployable UI.** A Streamlit or Gradio front-end exposing the California predictor (8 clean numeric features) would let non-technical users get predictions interactively. The model would be serialized with `joblib` rather than retrained on each request.

---

*Built as a hands-on study of classical regression on real housing data — predictably, the most valuable lessons came from the experiments that failed.*
