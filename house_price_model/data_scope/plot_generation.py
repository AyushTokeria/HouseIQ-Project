import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.datasets import fetch_openml

print("Loading Ames Housing dataset...")
housing = fetch_openml(name="house_prices", version=1, as_frame=True, parser="auto")

df = housing.frame
X = housing.data
y = housing.target.astype(float)

output_dir = os.path.join(os.path.dirname(__file__), "scope_figs")
os.makedirs(output_dir, exist_ok=True)

features = [col for col in df.columns if col not in ("SalePrice", "Id")]
numeric_features = X[features].select_dtypes(include="number").columns.tolist()
categorical_features = X[features].select_dtypes(exclude="number").columns.tolist()

print(f"Saving {len(features)} plots to data_scope_figs/ ...")

for col in numeric_features:
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(df[col], y, alpha=0.4, s=10)
    ax.set_xlabel(col)
    ax.set_ylabel("SalePrice")
    ax.set_title(f"SalePrice vs {col}")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f"{col}.png"), dpi=100)
    plt.close(fig)

for col in categorical_features:
    categories = df[col].dropna().unique()
    data_by_cat = [y[df[col] == cat].values for cat in categories]
    fig, ax = plt.subplots(figsize=(max(7, len(categories) * 0.8), 5))
    ax.boxplot(data_by_cat, labels=categories)
    ax.set_xlabel(col)
    ax.set_ylabel("SalePrice")
    ax.set_title(f"SalePrice vs {col}")
    plt.xticks(rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f"{col}.png"), dpi=100)
    plt.close(fig)

print(f"Done. {len(features)} plots saved to data_scope_figs/")
