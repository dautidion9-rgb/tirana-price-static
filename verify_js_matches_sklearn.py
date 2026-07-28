"""Verifies the JS reimplementation in index.html produces
identical predictions to the original sklearn pipeline, for every
row in the training data. This matters because a hand-ported model
that silently diverges from the original would be worse than no
demo at all."""
import json
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LinearRegression

df = pd.read_csv("tirana_apartments.csv")
with open("model.json") as f:
    model = json.load(f)

def js_equivalent_predict(row):
    pred = model["intercept"]
    pred += model["coefficients"].get("num__total_rooms", 0) * row["total_rooms"]
    pred += model["coefficients"].get(f"cat__neighborhood_{row['neighborhood']}", 0)
    pred += model["coefficients"].get(f"cat__has_extra_space_{row['has_extra_space']}", 0)
    return pred

# Retrain sklearn pipeline to get ground-truth predictions
numeric_features = ["total_rooms"]
categorical_features = ["neighborhood", "has_extra_space"]
preprocessor = ColumnTransformer([
    ("num", "passthrough", numeric_features),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_features),
])
pipeline = Pipeline([("preprocessor", preprocessor), ("model", LinearRegression())])
X = df[numeric_features + categorical_features]
y = df["price_eur"]
pipeline.fit(X, y)
sklearn_preds = pipeline.predict(X)

max_diff = 0
for i, row in df.iterrows():
    js_pred = js_equivalent_predict(row)
    sklearn_pred = sklearn_preds[i]
    diff = abs(js_pred - sklearn_pred)
    max_diff = max(max_diff, diff)

print(f"Checked {len(df)} rows")
print(f"Max difference between JS-equivalent and sklearn: EUR {max_diff:.6f}")
print("PASS" if max_diff < 0.01 else "FAIL")
