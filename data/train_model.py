# Run: python train_model.py
import os, json
import pandas as pd
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
import joblib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
DATA_PATH = os.path.join(HERE, "synthetic_maintenance_data_1000.csv")
MODEL_DIR = os.path.join(ROOT, "model")
os.makedirs(MODEL_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)
target = "days_to_next_service"
X = df.drop(columns=[target, "appliance_name"])
y = df[target]

cat_cols = ['appliance_type', 'brand_tier', 'usage_level', 'city_tier']
num_cols = [c for c in X.columns if c not in cat_cols]

preprocess = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ("num", "passthrough", num_cols),
])

model = RandomForestRegressor(n_estimators=320, random_state=42, min_samples_leaf=2, n_jobs=-1)
pipe = Pipeline([("preprocess", preprocess), ("model", model)])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
pipe.fit(X_train, y_train)

pred = pipe.predict(X_test)
mae = float(mean_absolute_error(y_test, pred))
r2 = float(r2_score(y_test, pred))

joblib.dump(pipe, os.path.join(MODEL_DIR, "predictive_maintenance_model.joblib"))

meta = {
  "created_at": datetime.utcnow().isoformat() + "Z",
  "model": "RandomForestRegressor",
  "rows_train": int(X_train.shape[0]),
  "rows_test": int(X_test.shape[0]),
  "mae_days": round(mae, 2),
  "r2": round(r2, 3),
  "categorical_features": cat_cols,
  "numerical_features": num_cols,
  "target": target,
  "notes": "Synthetic India-context dataset. Star rating included (1-5). No dust parameter."
}

with open(os.path.join(MODEL_DIR, "model_metadata.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)

print("Saved model to", MODEL_DIR, "| MAE(days):", meta["mae_days"], "| R2:", meta["r2"])
