import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error, r2_score

print("Loading California Housing dataset...")
cali = fetch_california_housing(as_frame=True)
df = cali.frame.copy()

df["price"] = df["MedHouseVal"] * 100_000
y = np.log1p(df["price"])
X = df.drop(columns=["MedHouseVal", "price"])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Train size: {len(X_train)}  |  Test size: {len(X_test)}")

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

y_pred       = model.predict(X_test)
rmse_log     = root_mean_squared_error(y_test, y_pred)
rmse_dollars = root_mean_squared_error(np.expm1(y_test), np.expm1(y_pred))
r2           = r2_score(y_test, y_pred)

print(f"\n--- Random Forest Results (California) ---")
print(f"RMSE (log scale):  {rmse_log:.4f}")
print(f"RMSE (dollars):    ${rmse_dollars:,.0f}")
print(f"R²:                {r2:.4f}")

importances = pd.Series(model.feature_importances_, index=X.columns)
print(f"\nTop 10 most important features:")
print(importances.sort_values(ascending=False).head(10).round(4).to_string())
