import pandas as pd
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.linear_model import RidgeCV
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

# --- Train/test split (80/20, same seed as lin_reg for fair comparison) ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Train size: {len(X_train)}  |  Test size: {len(X_test)}")

# --- Train Ridge with cross-validation to find best alpha ---
# RidgeCV tests each alpha value and picks the one with lowest CV error
# 100 candidates evenly spaced on a log scale from 0.01 to 1000
alphas = np.logspace(-2, 3, 100)
model = RidgeCV(alphas=alphas, cv=5)
model.fit(X_train, y_train)
print(f"Best alpha: {model.alpha_}")

# --- Evaluate ---
y_pred = model.predict(X_test)
rmse_log = root_mean_squared_error(y_test, y_pred)
rmse_dollars = root_mean_squared_error(np.expm1(y_test), np.expm1(y_pred))
r2 = r2_score(y_test, y_pred)

print(f"\n--- Ridge Regression Results ---")
print(f"RMSE (log scale):  {rmse_log:.4f}")
print(f"RMSE (dollars):    ${rmse_dollars:,.0f}")
print(f"R²:                {r2:.4f}")
