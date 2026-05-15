import pandas as pd
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error, r2_score

# --- Load and clean data ---
print("Loading dataset...")
housing = fetch_openml(name="house_prices", version=1, as_frame=True, parser="auto")
df = housing.frame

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

df = df.drop(columns=["Id"])
y = np.log1p(df["SalePrice"].astype(float))
X = pd.get_dummies(df.drop(columns=["SalePrice"]))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --- Train all three models ---
print("Training Linear Regression...")
lr = LinearRegression()
lr.fit(X_train, y_train)

print("Training Ridge...")
ridge = RidgeCV(alphas=np.logspace(-2, 3, 100), cv=5)
ridge.fit(X_train, y_train)

print("Tuning and training Random Forest (this may take a minute)...")
param_grid = {
    "n_estimators":      [100, 200, 300, 500],
    "max_depth":         [None, 10, 20, 30],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf":  [1, 2, 4],
    "max_features":      ["sqrt", "log2", 0.5],
}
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
rf = search.best_estimator_

# --- Evaluate all three ---
def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)
    return {
        "RMSE (log)":     round(root_mean_squared_error(y_test, y_pred), 4),
        "RMSE (dollars)": round(root_mean_squared_error(np.expm1(y_test), np.expm1(y_pred))),
        "R²":             round(r2_score(y_test, y_pred), 4),
    }

lr_results    = evaluate(lr, X_test, y_test)
ridge_results = evaluate(ridge, X_test, y_test)
rf_results    = evaluate(rf, X_test, y_test)

# --- Print comparison table ---
ridge_label = f"Ridge (a={ridge.alpha_:.2f})"
rf_label    = f"Random Forest"

print(f"\n{'Metric':<20} {'Linear Regression':>20} {ridge_label:>20} {rf_label:>20}")
print("-" * 82)
for metric in lr_results:
    def fmt(val):
        return f"${val:,}" if metric == "RMSE (dollars)" else str(val)
    print(f"{metric:<20} {fmt(lr_results[metric]):>20} {fmt(ridge_results[metric]):>20} {fmt(rf_results[metric]):>20}")

scores = {
    "Linear Regression": lr_results["RMSE (log)"],
    ridge_label:         ridge_results["RMSE (log)"],
    rf_label:            rf_results["RMSE (log)"],
}
winner = min(scores, key=scores.get)
print(f"\nWinner: {winner}")
