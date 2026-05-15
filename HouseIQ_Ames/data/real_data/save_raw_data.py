import os
from sklearn.datasets import fetch_openml

housing = fetch_openml(name="house_prices", version=1, as_frame=True, parser="auto")
df = housing.frame

output_path = os.path.join(os.path.dirname(__file__), "ames_housing.csv")
df.to_csv(output_path, index=False)
print(f"Saved {df.shape[0]} rows x {df.shape[1]} columns to {output_path}")
