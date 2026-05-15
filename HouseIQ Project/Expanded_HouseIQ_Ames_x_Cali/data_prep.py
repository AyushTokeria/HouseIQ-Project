import pandas as pd
import numpy as np
from sklearn.datasets import fetch_openml, fetch_california_housing

# NOTE: California Housing has no square footage column.
# We use AveRooms / TotRmsAbvGrd as the size proxy instead.
# Common aligned features: rooms, bedrooms, house_age, location -> price

def load_combined_data():
    # --- Ames Housing ---
    ames_raw = fetch_openml(name="house_prices", version=1, as_frame=True, parser="auto").frame

    # Clean missing values
    none_cols = [
        "PoolQC", "MiscFeature", "Alley", "Fence", "FireplaceQu",
        "GarageType", "GarageFinish", "GarageQual", "GarageCond",
        "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2",
        "MasVnrType",
    ]
    for col in none_cols:
        ames_raw[col] = ames_raw[col].fillna("None")
    zero_cols = ["MasVnrArea", "BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF",
                 "TotalBsmtSF", "BsmtFullBath", "BsmtHalfBath", "GarageYrBlt",
                 "GarageCars", "GarageArea"]
    for col in zero_cols:
        if col in ames_raw.columns:
            ames_raw[col] = ames_raw[col].fillna(0)
    ames_raw["LotFrontage"] = ames_raw.groupby("Neighborhood")["LotFrontage"].transform(
        lambda x: x.fillna(x.median())
    )
    ames_raw["Electrical"] = ames_raw["Electrical"].fillna(ames_raw["Electrical"].mode()[0])

    ames = pd.DataFrame({
        "rooms":     ames_raw["TotRmsAbvGrd"].astype(float),
        "bedrooms":  ames_raw["BedroomAbvGr"].astype(float),
        "house_age": (2010 - ames_raw["YearBuilt"].astype(float)),
        "price":     ames_raw["SalePrice"].astype(float),
        "location":  0,
    })

    # --- California Housing ---
    cali_raw = fetch_california_housing(as_frame=True).frame

    cali = pd.DataFrame({
        "rooms":     cali_raw["AveRooms"],
        "bedrooms":  cali_raw["AveBedrms"],
        "house_age": cali_raw["HouseAge"],
        "price":     cali_raw["MedHouseVal"] * 100_000,  # convert from $100k units to dollars
        "location":  1,
    })

    # --- Combine ---
    combined = pd.concat([ames, cali], ignore_index=True)

    print(f"Ames rows:       {len(ames)}")
    print(f"California rows: {len(cali)}")
    print(f"Combined rows:   {len(combined)}")
    print(f"Features:        {[c for c in combined.columns if c != 'price']}")

    y = np.log1p(combined["price"])
    X = combined.drop(columns=["price"])

    return X, y


if __name__ == "__main__":
    X, y = load_combined_data()
    print(f"\nPrice stats (dollars):")
    print(np.expm1(y).describe().apply(lambda x: f"${x:,.0f}"))
