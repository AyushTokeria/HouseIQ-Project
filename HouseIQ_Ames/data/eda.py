import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml

print("Loading dataset...")
housing = fetch_openml(name="house_prices", version=1, as_frame=True, parser="auto")
df = housing.frame

# --- Step 1: Missing Data ---
missing = df.isnull().sum()
missing = missing[missing > 0].sort_values(ascending=False)
missing_pct = (missing / len(df) * 100).round(1)

print("\n--- Missing Data ---")
print(pd.DataFrame({"missing_count": missing, "missing_%": missing_pct}).to_string())

# Bar chart of missing values
fig, ax = plt.subplots(figsize=(10, 6))
ax.bar(missing.index, missing_pct.values)
ax.set_xlabel("Feature")
ax.set_ylabel("% Missing")
ax.set_title("Percentage of Missing Values per Feature")
plt.xticks(rotation=45, ha="right")
fig.tight_layout()
# plt.show()  # commented out: blocks script execution until window is manually closed

# --- Step 1b: Clean Missing Data ---

# NaN means "no such feature" for these categorical columns
none_cols = [
    "PoolQC", "MiscFeature", "Alley", "Fence", "FireplaceQu",
    "GarageType", "GarageFinish", "GarageQual", "GarageCond",
    "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2",
    "MasVnrType",
]
for col in none_cols:
    df[col] = df[col].fillna("None")

# NaN means 0 for these numeric columns (no garage/basement/veneer)
zero_cols = ["MasVnrArea", "BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF",
             "TotalBsmtSF", "BsmtFullBath", "BsmtHalfBath", "GarageYrBlt",
             "GarageCars", "GarageArea"]
for col in zero_cols:
    if col in df.columns:
        df[col] = df[col].fillna(0)

# LotFrontage: fill with the median for that neighborhood
df["LotFrontage"] = df.groupby("Neighborhood")["LotFrontage"].transform(
    lambda x: x.fillna(x.median())
)

# Electrical: one missing value, fill with the most common
df["Electrical"] = df["Electrical"].fillna(df["Electrical"].mode()[0])

# Verify no missing values remain
remaining = df.isnull().sum().sum()
print(f"\nMissing values after cleaning: {remaining}")  # should be 0

# --- Step 2: SalePrice Distribution ---
import matplotlib.pyplot as plt
import numpy as np

y = df["SalePrice"].astype(float)

print("\n--- SalePrice Distribution ---")
print(f"Mean:     ${y.mean():,.0f}")
print(f"Median:   ${y.median():,.0f}")
print(f"Skewness: {y.skew():.3f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Raw distribution
axes[0].hist(y, bins=50, edgecolor="black")
axes[0].set_title("SalePrice (raw)")
axes[0].set_xlabel("SalePrice")
axes[0].set_ylabel("Count")

# Log-transformed distribution
axes[1].hist(np.log1p(y), bins=50, edgecolor="black")
axes[1].set_title("SalePrice (log-transformed)")
axes[1].set_xlabel("log(SalePrice)")
axes[1].set_ylabel("Count")

fig.tight_layout()
fig.savefig("saleprice_distribution.png", dpi=100)
print("Distribution plot saved to saleprice_distribution.png")
print(f"\nSkewness after log transform: {np.log1p(y).skew():.3f}")

# --- Step 3: Feature Correlation ---
log_y = np.log1p(y)

numeric_df = df.select_dtypes(include="number").drop(columns=["Id", "SalePrice"])
correlations = numeric_df.corrwith(log_y).abs().sort_values(ascending=False)

print("\n--- Top 15 Numeric Features Correlated with log(SalePrice) ---")
print(correlations.head(15).round(3).to_string())

fig, ax = plt.subplots(figsize=(10, 6))
correlations.head(15).plot(kind="bar", ax=ax)
ax.set_title("Top 15 Features Correlated with log(SalePrice)")
ax.set_xlabel("Feature")
ax.set_ylabel("Absolute Correlation")
plt.xticks(rotation=45, ha="right")
fig.tight_layout()
fig.savefig("feature_correlation.png", dpi=100)
print("Correlation plot saved to feature_correlation.png")
