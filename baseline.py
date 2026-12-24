import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data_prep import load_splits

train, val, test, features = load_splits()

for name, part in [("Train", train), ("Validation", val), ("Test", test)]:
    print(f"{name}: {len(part)} days, {part['date'].min().date()} to {part['date'].max().date()}")

y_val = val["target"]


def report(name, prediction):
    mae = mean_absolute_error(y_val, prediction)
    rmse = np.sqrt(mean_squared_error(y_val, prediction))
    print(f"{name:<40} MAE = {mae:6.1f}   RMSE = {rmse:6.1f}")


print("\nValidation results (lower is better):")

# Baseline 1: tomorrow will be the same as today
report("Baseline 1: tomorrow = today", val["us_aqi"])

# Baseline 2: tomorrow will be the average of the last 7 days
report("Baseline 2: tomorrow = 7-day average", val["aqi_mean7"])

# Baseline 3: a simple Ridge (linear) regression
ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
ridge.fit(train[features], train["target"])
report("Baseline 3: Ridge regression", ridge.predict(val[features]))