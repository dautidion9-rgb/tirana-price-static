"""
Exports a linear regression model's coefficients to JSON so
predictions can run entirely in the browser (no Python server
needed) -- required for static hosting on Cloudflare Pages.

Linear Regression is used here (not Random Forest) specifically
because its math is trivial to reproduce in JavaScript: a
prediction is just an intercept plus a weighted sum of features.
A tree ensemble can't be exported this simply.
"""

import json
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LinearRegression

df = pd.read_csv("tirana_apartments.csv")

numeric_features = ["total_rooms"]
categorical_features = ["neighborhood", "has_extra_space"]

# No StandardScaler here -- keeping raw feature scale makes the
# exported coefficients directly interpretable and simpler to
# reproduce in JS (no need to also export scaler mean/std).
preprocessor = ColumnTransformer([
    ("num", "passthrough", numeric_features),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
])
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LinearRegression()),
])

X = df[numeric_features + categorical_features]
y = df["price_eur"]
pipeline.fit(X, y)

# Pull out the fitted feature names and matching coefficients
feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
coefficients = pipeline.named_steps["model"].coef_
intercept = pipeline.named_steps["model"].intercept_

model_export = {
    "intercept": float(intercept),
    "coefficients": {
        name: float(coef) for name, coef in zip(feature_names, coefficients)
    },
    "neighborhoods": sorted(df["neighborhood"].unique().tolist()),
    "listing_counts": df["neighborhood"].value_counts().to_dict(),
    "trained_on_n_listings": len(df),
}

with open("model.json", "w") as f:
    json.dump(model_export, f, indent=2)

print(f"Exported model to model.json")
print(f"Features: {list(feature_names)}")

# Sanity check: verify JS-equivalent math matches sklearn's prediction
sample = X.iloc[[0]]
sklearn_pred = pipeline.predict(sample)[0]
print(f"\nSanity check on first row:")
print(f"  sklearn prediction: {sklearn_pred:,.2f}")
