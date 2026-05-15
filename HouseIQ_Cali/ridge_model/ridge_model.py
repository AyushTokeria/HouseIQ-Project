import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import RidgeCV
from sklearn.metrics import root_mean_squared_error, r2_score

print("Loading California Housing dataset...")
cali = fetch_california_housing(as_frame=True)
df = cali.frame.copy()

df["price"] = df["MedHouseVal"] * 100_000
y = np.log1p(df["price"])
X = df.drop(columns=["MedHouseVal", "price"])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Train size: {len(X_train)}  |  Test size: {len(X_test)}")

model = RidgeCV(alphas=np.logspace(-2, 3, 100), cv=5)
model.fit(X_train, y_train)
print(f"Best alpha: {model.alpha_:.4f}")

y_pred       = model.predict(X_test)
rmse_log     = root_mean_squared_error(y_test, y_pred)
rmse_dollars = root_mean_squared_error(np.expm1(y_test), np.expm1(y_pred))
r2           = r2_score(y_test, y_pred)

print(f"\n--- Ridge Regression Results (California) ---")
print(f"RMSE (log scale):  {rmse_log:.4f}")
print(f"RMSE (dollars):    ${rmse_dollars:,.0f}")
print(f"R²:                {r2:.4f}")
