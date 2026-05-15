import pandas as pd
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import root_mean_squared_error, r2_score

# --- Load data ---
print("Loading dataset...")
housing = fetch_openml(name="house_prices", version=1, as_frame=True, parser="auto")
df = housing.frame

# --- Clean missing values ---
none_cols = [
    "PoolQC", "MiscFeature", "Alley", "Fence", "FireplaceQu",
    "GarageType", "GarageFinish", "GarageQual", "GarageCond",
    "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2",
    "MasVnrType",
]
for col in none_cols:
    df[col] = df[col].fillna("None")

zero_cols = ["MasVnrArea", "BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF",
             "TotalBsmtSF", "BsmtFullBath", "BsmtHalfBath", "GarageYrBlt",
             "GarageCars", "GarageArea"]
for col in zero_cols:
    if col in df.columns:
        df[col] = df[col].fillna(0)

df["LotFrontage"] = df.groupby("Neighborhood")["LotFrontage"].transform(
    lambda x: x.fillna(x.median())
)
df["Electrical"] = df["Electrical"].fillna(df["Electrical"].mode()[0])

# --- Prepare features and target ---
df = df.drop(columns=["Id"])
y = np.log1p(df["SalePrice"].astype(float))
X = df.drop(columns=["SalePrice"])
X = pd.get_dummies(X)

# --- Train/test split (same seed for fair comparison) ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Train size: {len(X_train)}  |  Test size: {len(X_test)}")

# --- Tune Random Forest with RandomizedSearchCV ---
# Tests 30 random combinations from the param grid using 5-fold CV
# Much faster than trying every combination (GridSearchCV)
param_grid = {
    "n_estimators":      [100, 200, 300, 500],
    "max_depth":         [None, 10, 20, 30],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf":  [1, 2, 4],
    "max_features":      ["sqrt", "log2", 0.5],
}

print("Tuning Random Forest (this may take a minute)...")
search = RandomizedSearchCV(
    RandomForestRegressor(random_state=42, n_jobs=-1),
    param_distributions=param_grid,
    n_iter=30,
    cv=5,
    scoring="neg_root_mean_squared_error",
    random_state=42,
    n_jobs=-1,
)
search.fit(X_train, y_train)

print(f"Best parameters: {search.best_params_}")
model = search.best_estimator_

# --- Evaluate ---
y_pred = model.predict(X_test)
rmse_log = root_mean_squared_error(y_test, y_pred)
rmse_dollars = root_mean_squared_error(np.expm1(y_test), np.expm1(y_pred))
r2 = r2_score(y_test, y_pred)

print(f"\n--- Random Forest Results ---")
print(f"RMSE (log scale):  {rmse_log:.4f}")
print(f"RMSE (dollars):    ${rmse_dollars:,.0f}")
print(f"R²:                {r2:.4f}")

# --- Top 10 most important features ---
importances = pd.Series(model.feature_importances_, index=X.columns)
print(f"\nTop 10 most important features:")
print(importances.sort_values(ascending=False).head(10).round(4).to_string())
