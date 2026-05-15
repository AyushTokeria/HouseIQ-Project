import pandas as pd
import numpy as np
from sklearn.datasets import fetch_openml

# Load the Ames Housing dataset (modern replacement for the deprecated Boston dataset)
# fetch_openml downloads it once and caches it locally
print("Downloading Ames Housing dataset...")
housing = fetch_openml(name="house_prices", version=1, as_frame=True, parser="auto")

df = housing.frame          # full DataFrame including target
X = housing.data            # features only (80 columns)
y = housing.target          # target: SalePrice

print(f"Dataset shape: {df.shape}")   # (rows, columns)
print(f"\nFirst 5 rows:")
print(df.head())

print(f"\nColumn names:")
print(list(X.columns))

print(f"\nBasic stats for SalePrice:")
print(y.describe())
